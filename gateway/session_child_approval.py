"""Child-owned ACP approval routes, independent of the commissioning turn's lease.

Only an in-process factory can install the validator; no wire field is authority.
"""
from contextlib import contextmanager
import uuid

from hermes_state_runtime import RuntimeStoreError
from tools.approval_child import bind_child_approval_factory


def bind_owned_child_approvals(owner, root):
    from gateway.session_policy import active_policy
    policy = active_policy()
    factory = (child_approval_factory(owner, root)
               if owner is not None and policy is not None and policy.source == 'acp' else None)
    return bind_child_approval_factory(factory)


def child_approval_factory(owner, root):
    authority, session_id, generation = owner
    live = authority.sessions[session_id]
    epoch = authority.epoch
    child_epoch = live.controls._child_epoch

    @contextmanager
    def scope(child, parent, subagent_id):
        from tools import approval
        from tools.approval_context import set_current_approval_route, reset_current_approval_route
        from tools.delegate_tool_registry import _active_subagents, _active_subagents_lock, _is_descendant_of
        with _active_subagents_lock:
            record = _active_subagents.get(subagent_id)
        closed = False

        def valid():
            if (closed or live.controls._child_epoch != child_epoch
                    or authority.epoch != epoch or authority.retiring or authority.retired
                    or authority.sessions.get(session_id) is not live
                    or getattr(child, '_interrupt_requested', False) is True):
                return False
            with _active_subagents_lock:
                return (record is not None and _active_subagents.get(subagent_id) is record
                        and record.get('agent') is child and record.get('status') == 'running'
                        and record.get('owner_session_id') in (None, session_id)
                        and (record.get('owner_session_record') is None or record.get('owner_session_record') is live)
                        and _is_descendant_of(child, root)
                        and (parent is root or _is_descendant_of(parent, root)))

        route = 'child-approval:' + uuid.uuid4().hex

        def notify(data):
            with live.event_stream.lock:
                if not valid():
                    raise RuntimeStoreError('stale_generation')
                live.controls.register(session_id, route, generation, data, validator=valid)

        token = set_current_approval_route(route)
        approval.register_gateway_notify(route, notify)
        try:
            yield
        finally:
            with live.event_stream.lock:
                closed = True
                approval.unregister_gateway_notify(route)
                live.controls.snapshot(session_id, generation, only_route=route)
            reset_current_approval_route(token)

    return scope
