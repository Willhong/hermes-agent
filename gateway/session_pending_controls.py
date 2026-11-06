"""Generation-bound projection/control of the existing blocking approval queue.

Ordinary approvals and clarify prompts share the existing native waiters.
Secret/sudo prompts remain native; no response is published or journaled here.
"""
from copy import deepcopy

from hermes_state_runtime import RuntimeStoreError
from tools.approval import list_gateway_approvals, resolve_gateway_approval


class PendingControls:
    def __init__(self, events):
        self.events = events
        self.pending = {}
        self.remote_responders = {}
        self._child_validators = {}
        self._child_epoch = 0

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
            if validator is not None:
                self._child_validators[prompt_id] = validator
            if validator is None:
                self.events.publish(session_id, prompt, event_type='approval.request')
            else:
                # A later parent admission must never stamp this child's prompt as its own.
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

    def snapshot(self, session_id, generation, *, only_route=None):
        with self.events.lock:
            for prompt_id, (route, prompt) in list(self.pending.items()):
                if only_route is not None and route != only_route:
                    continue
                active = (prompt_id in self.remote_responders or
                          (not route.event.is_set() if prompt['kind'] == 'clarify' else
                           any(p['request_id'] == prompt_id for p in list_gateway_approvals(route))))
                validator = self._child_validators.get(prompt_id)
                valid = validator() if validator is not None else prompt['execution_generation'] == generation
                if not valid or not active:
                    if validator is not None and not valid and active:
                        from tools.approval import withdraw_gateway_approval
                        withdraw_gateway_approval(route, prompt_id, 'delegated approval owner ended')
                    del self.pending[prompt_id]
                    self.remote_responders.pop(prompt_id, None)
                    self._child_validators.pop(prompt_id, None)
                    self.events.publish(session_id, {'prompt_id': prompt_id,
                        'execution_generation': prompt['execution_generation']}, event_type=prompt['kind'] + '.settled',
                        **({'execution': {}} if validator is not None else {}))
            return tuple(deepcopy(prompt) for _, prompt in self.pending.values())

    def revoke_children(self, session_id):
        """Revoke even queued child factories before waiting for cooperative worker exit."""
        with self.events.lock:
            self._child_epoch += 1
            routes = {self.pending[pid][0] for pid in self._child_validators if pid in self.pending}
            for route in routes:
                self.snapshot(session_id, None, only_route=route)

    def child_prompt_valid(self, prompt_id, generation):
        entry = self.pending.get(prompt_id)
        validator = self._child_validators.get(prompt_id)
        return (entry is not None and entry[1]['execution_generation'] == generation
                and validator is not None and validator())

    def respond(self, session_id, generation, prompt_id, response, *, kind="approval"):
        with self.events.lock:
            child_entry = self.pending.get(prompt_id) if prompt_id in self._child_validators else None
            only_route = child_entry[0] if child_entry is not None else None
            self.snapshot(session_id, generation, only_route=only_route)
            entry = self.pending.get(prompt_id)
            if entry is None:
                return {'status': 'already_resolved', 'prompt_id': prompt_id}
            route, prompt = entry
            if prompt['execution_generation'] != generation:
                raise RuntimeStoreError('stale_generation')
            if prompt['kind'] != kind:
                raise RuntimeStoreError('invalid_params')
            if prompt_id in self.remote_responders:
                field = 'answer' if kind == 'clarify' else 'choice'
                if (not isinstance(response, dict) or set(response) != {field}
                        or not isinstance(response[field], str) or len(response[field]) > 16384
                        or (kind == 'approval' and response[field] not in prompt['choices'])):
                    raise RuntimeStoreError('invalid_params')
                self.remote_responders[prompt_id](kind, prompt_id, response[field])
                del self.remote_responders[prompt_id]
                del self.pending[prompt_id]
                self.events.publish(session_id, {'prompt_id': prompt_id, 'execution_generation': generation},
                                    event_type=kind + '.settled')
                return {'status': 'resolved', 'prompt_id': prompt_id}
            if kind == 'clarify':
                from tools.clarify_gateway import resolve_gateway_clarify
                if (not isinstance(response, dict) or set(response) != {'answer'}
                        or not isinstance(response['answer'], str)):
                    raise RuntimeStoreError('invalid_params')
                resolved = resolve_gateway_clarify(prompt_id, response['answer'])
                self.snapshot(session_id, generation)
                return {'status': 'resolved' if resolved else 'already_resolved', 'prompt_id': prompt_id}
            if not isinstance(response, dict) or set(response) != {'choice'} or response['choice'] not in prompt['choices']:
                raise RuntimeStoreError('invalid_params')
            # The tools lock arbitrates native taps versus attached responders;
            # an exact request ID can never consume the next FIFO approval.
            resolved = resolve_gateway_approval(route, response['choice'], request_id=prompt_id)
            self.snapshot(session_id, generation, only_route=only_route)
            return {'status': 'resolved' if resolved else 'already_resolved', 'prompt_id': prompt_id}
