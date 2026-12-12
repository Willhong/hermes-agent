"""Generation-bound projection/control of the existing blocking approval queue.

Ordinary approvals and clarify prompts share the existing native waiters.
Secret/sudo prompts remain native; no response is published or journaled here.

A background child's approval (``gateway/session_child_approval.py``) is the one prompt not bound to a
running generation: it carries its dispatching generation only as wire identity and stays valid while
its *validator* holds (the session and its ownership are unchanged and ``revoke_children`` has not run).
"""
from copy import deepcopy

from gateway.session_prompt_hooks import PromptTable
from persistence.core.errors import AuthorityRefusal
from approval.gate import list_gateway_approvals, resolve_gateway_approval


class PendingControls:
    def __init__(self, events):
        self.events = events
        self.pending = PromptTable()  # a prompt leaving it is settled for observers
        self.remote_responders = {}
        self._child_validators = {}  # prompt_id -> validator() of a background child's prompt
        self.child_epoch = 0  # bumped by revoke_children: every child transport captured before is dead

    def register(self, session_id, route, generation, data, *, timeout_s=None, validator=None):
        from gateway.run import _redact_approval_command
        with self.events.lock:
            prompt_id = data['request_id']
            choices = ['once', 'deny']
            if data.get('allow_session', True) and not data.get('smart_denied', False):
                choices.append('session')
            if data.get('allow_permanent', True) and not data.get('smart_denied', False):
                choices.append('always')
            prompt = {'kind': 'approval', 'prompt_id': prompt_id,
                      'execution_generation': generation,
                      'command': _redact_approval_command(data.get('command', '')),
                      'description': _redact_approval_command(data.get('description', '')),
                      'choices': choices}
            if 'edit' in data:
                prompt['edit'] = deepcopy(data['edit'])
                prompt['choices'] = ['once', 'deny']
            if timeout_s is not None:
                prompt['timeout_s'] = timeout_s
            self.pending[prompt_id] = (route, prompt)
            if validator is None:
                self.events.publish(session_id, prompt, event_type='approval.request')
            else:
                self._child_validators[prompt_id] = validator
                # Never stamped with whichever turn runs now: the child's prompt is not that turn's.
                self.events.publish(session_id, prompt, event_type='approval.request', execution={})

    def register_clarify(self, session_id, generation, entry, *, timeout_s=None):
        from gateway.run import _redact_approval_command
        with self.events.lock:
            prompt = {"kind": "clarify", "prompt_id": entry.clarify_id,
                      "execution_generation": generation,
                      "question": _redact_approval_command(entry.question),
                      "choices": [_redact_approval_command(c) for c in entry.choices or []],
                      "multi_select": entry.multi_select}
            if timeout_s is not None:
                prompt["timeout_s"] = timeout_s
            self.pending[entry.clarify_id] = (entry, prompt)
            self.events.publish(session_id, prompt, event_type="clarify.request")

    def waiting_kinds(self):
        """Kinds of the prompts still parked on the user, without pruning or publishing (the
        teammate-wait strip polls this from another bot's chat; ``snapshot`` stays the viewer's)."""
        with self.events.lock:
            return sorted({prompt['kind'] for prompt_id, (route, prompt) in self.pending.items()
                           if prompt_id in self.remote_responders or (
                               not route.event.is_set() if prompt['kind'] == 'clarify' else
                               any(p['request_id'] == prompt_id for p in list_gateway_approvals(route)))})

    def snapshot(self, session_id, generation, *, only_children=False):
        with self.events.lock:
            for prompt_id, (route, prompt) in list(self.pending.items()):
                validator = self._child_validators.get(prompt_id)
                if only_children and validator is None:
                    continue
                active = (prompt_id in self.remote_responders or
                          (not route.event.is_set() if prompt['kind'] == 'clarify' else
                           any(p['request_id'] == prompt_id for p in list_gateway_approvals(route))))
                valid = validator() if validator is not None else prompt['execution_generation'] == generation
                if not valid or not active:
                    if validator is not None and active:
                        # Its owner ended (explicit stop, close, retirement): wake the child's wait as a
                        # withdrawal, which the editor guard reports as unavailable, never a denial.
                        from approval.gate import withdraw_gateway_approval
                        withdraw_gateway_approval(route, prompt_id, 'the session that dispatched this task was stopped or closed')
                    del self.pending[prompt_id]
                    self.remote_responders.pop(prompt_id, None)
                    self._child_validators.pop(prompt_id, None)
                    self.events.publish(session_id, {'prompt_id': prompt_id,
                        'execution_generation': prompt['execution_generation']}, event_type=prompt['kind'] + '.settled',
                        **({'execution': {}} if validator is not None else {}))
            return tuple(deepcopy(prompt) for _, prompt in self.pending.values())

    def settle_children(self, session_id):
        """Retire the background child prompts that are no longer pending or no longer owned."""
        self.snapshot(session_id, None, only_children=True)

    def revoke_children(self, session_id):
        """End every background child transport of this session: explicit /stop, viewer close,
        retirement. Waiting prompts are withdrawn now; later ones fail to deliver. A turn Stop
        never calls this (background children outlive it, upstream 3ae67dc3d6)."""
        with self.events.lock:
            self.child_epoch += 1
            self.settle_children(session_id)

    def child_prompt_valid(self, prompt_id, generation):
        """A still-owned background child prompt published under *generation*: answerable although
        that generation is no longer running."""
        with self.events.lock:
            entry = self.pending.get(prompt_id)
            validator = self._child_validators.get(prompt_id)
            return (entry is not None and validator is not None
                    and entry[1]['execution_generation'] == generation and validator())

    def respond(self, session_id, generation, prompt_id, response, *, kind="approval"):
        with self.events.lock:
            # Answering a child's prompt under its own (settled) generation must not retire the prompts
            # of the turn running now, so it prunes child prompts only.
            child = prompt_id in self._child_validators
            self.snapshot(session_id, generation, only_children=child)
            entry = self.pending.get(prompt_id)
            if entry is None:
                return {'status': 'already_resolved', 'prompt_id': prompt_id}
            route, prompt = entry
            if prompt['execution_generation'] != generation:
                # Only a child prompt survives the snapshot above under another generation; its wire
                # identity is the generation it was published with.
                raise AuthorityRefusal('stale_generation')
            if prompt['kind'] != kind:
                raise AuthorityRefusal('invalid_params')
            if prompt_id in self.remote_responders:
                field = 'answer' if kind == 'clarify' else 'choice'
                if (not isinstance(response, dict) or set(response) != {field}
                        or not isinstance(response[field], str) or len(response[field]) > 16384
                        or (kind == 'approval' and response[field] not in prompt['choices'])):
                    raise AuthorityRefusal('invalid_params')
                self.remote_responders[prompt_id](kind, prompt_id, response[field])
                del self.remote_responders[prompt_id]
                del self.pending[prompt_id]
                self.events.publish(session_id, {'prompt_id': prompt_id, 'execution_generation': generation},
                                    event_type=kind + '.settled')
                return {'status': 'resolved', 'prompt_id': prompt_id}
            if kind == 'clarify':
                from approval.clarify_gateway import SKIPPED, resolve_gateway_clarify
                if (not isinstance(response, dict) or set(response) != {'answer'}
                        or not isinstance(response['answer'], str)):
                    raise AuthorityRefusal('invalid_params')
                # An empty answer is the documented skip; the waiter reads a bare "" as a timeout.
                resolved = resolve_gateway_clarify(prompt_id, response['answer'] if response['answer'].strip() else SKIPPED)
                self.snapshot(session_id, generation)
                return {'status': 'resolved' if resolved else 'already_resolved', 'prompt_id': prompt_id}
            if not isinstance(response, dict) or set(response) != {'choice'} or response['choice'] not in prompt['choices']:
                raise AuthorityRefusal('invalid_params')
            # The tools lock arbitrates native taps versus attached responders;
            # an exact request ID can never consume the next FIFO approval.
            resolved = resolve_gateway_approval(route, response['choice'], request_id=prompt_id)
            self.snapshot(session_id, generation, only_children=child)
            return {'status': 'resolved' if resolved else 'already_resolved', 'prompt_id': prompt_id}
