"""A delegated edit belongs to its live child, not the parent's completed turn."""
import asyncio
import contextvars
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from acp_adapter.edit_approval import maybe_require_edit_approval
from gateway import run
from gateway.session_authority import LiveSession, SessionAuthority
from gateway.session_contract import SessionRef
from gateway.session_local_editor import editor_scope
from hermes_state_runtime import RuntimeStoreError
from tools import approval
from tools.delegate_tool_child_run import _register_child
from tools.delegate_tool_registry import _unregister_subagent


@pytest.fixture
def owner(monkeypatch):
    authority = SessionAuthority.__new__(SessionAuthority)
    authority.profile_id = 'profile'
    authority.epoch = 'epoch'
    authority.retiring = authority.retired = False
    live = LiveSession(None, 'parent-route')
    actor = object()
    live.subscribers['viewer'] = actor
    authority.sessions = {'s': live}
    state = SimpleNamespace(execution_generation=1, execution_state='running')
    monkeypatch.setattr(authority, '_handle', lambda ref: state)
    monkeypatch.setattr(authority, 'authorize', lambda actor_arg, ref, capability: (
        None if ref.session_id == 's' and actor_arg is actor else
        (_ for _ in ()).throw(RuntimeStoreError('permission_denied'))))
    root = SimpleNamespace(session_id='root')
    return authority, live, state, actor, root


def test_missing_editor_route_is_not_a_human_denial(tmp_path):
    with editor_scope(SimpleNamespace(source='acp', edit_approval_policy='ask', cwd=None)):
        error = maybe_require_edit_approval('write_file', {'path': str(tmp_path / 'new'), 'content': 'x'})
    assert 'unavailable' in error.lower()
    assert 'denied by ACP client' not in error


@pytest.mark.parametrize('decision', [
    {'resolved': False, 'choice': None},
    {'resolved': False, 'choice': None, 'notify_failed': True},
    {'resolved': True, 'choice': 'deny', 'cancelled': 'owner stopped'},
])
def test_undelivered_editor_decision_is_not_a_human_denial(tmp_path, monkeypatch, decision):
    from tools.approval_context import set_current_session_key, reset_current_session_key
    monkeypatch.setattr('tools.approval_gateway_wait._await_gateway_decision', lambda *a, **k: decision)
    route = 'test-undelivered'
    token = set_current_session_key(route)
    approval.register_gateway_notify(route, lambda data: None)
    try:
        with editor_scope(SimpleNamespace(source='acp', edit_approval_policy='ask', cwd=None)):
            error = maybe_require_edit_approval('write_file', {'path': str(tmp_path / 'new'), 'content': 'x'})
        assert 'unavailable' in error.lower()
        assert 'denied by ACP client' not in error
        assert not (tmp_path / 'new').exists()
    finally:
        approval.unregister_gateway_notify(route)
        reset_current_session_key(token)


@pytest.mark.parametrize('choice', ['once', 'deny'])
@pytest.mark.parametrize('next_generation', [1, 2])
def test_child_round_trip_after_parent_returns(owner, tmp_path, choice, next_generation):
    from gateway.session_child_approval import child_approval_factory
    authority, live, state, actor, root = owner
    child = SimpleNamespace(_subagent_id='child', session_id='child-session', _delegate_depth=1,
                            _interrupt_requested=False, _delegate_parent_ref=lambda: root)
    sid = _register_child(child, root, 'edit', owner_session_id='s', owner_transport=object(), owner_session_record=live)
    factory = child_approval_factory((authority, 's', 1), root)
    ready, go = threading.Event(), threading.Event()
    observed = []
    live.event_stream.observers.add(lambda frame: observed.append(frame))

    def work():
        with factory(child, root, sid), editor_scope(SimpleNamespace(source='acp', edit_approval_policy='ask', cwd=None)):
            ready.set()
            assert go.wait(5)
            from model_tools import handle_function_call
            return handle_function_call('write_file', {'path': str(tmp_path / 'new'), 'content': 'x'})

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(contextvars.copy_context().run, work)
            assert ready.wait(5)
            approval.unregister_gateway_notify('parent-route')
            state.execution_generation = next_generation
            state.execution_state = 'idle' if next_generation == 1 else 'running'
            go.set()
            from tests.waiting import wait_until
            assert wait_until(lambda: live.controls.snapshot('s', next_generation), timeout=5)
            prompt, = live.controls.snapshot('s', next_generation)
            assert prompt['choices'] == ['once', 'deny']
            with pytest.raises(RuntimeStoreError):
                asyncio.run(authority.respond(actor, SessionRef('profile', 's'), 1, prompt['prompt_id'], {'choice': 'always'}))
            ref = SessionRef('profile', 's')
            live.subscribers.clear()
            with pytest.raises(RuntimeStoreError):
                asyncio.run(authority.respond(actor, ref, 1, prompt['prompt_id'], {'choice': 'once'}))
            live.subscribers['viewer'] = actor
            with pytest.raises(RuntimeStoreError):
                asyncio.run(authority.respond(object(), ref, 1, prompt['prompt_id'], {'choice': 'once'}))
            with pytest.raises(RuntimeStoreError):
                asyncio.run(authority.respond(actor, SessionRef('profile', 'other'), 1, prompt['prompt_id'], {'choice': 'once'}))
            result = asyncio.run(authority.respond(actor, ref, 1, prompt['prompt_id'], {'choice': choice}))
            assert result['status'] == 'resolved'
            error = future.result(timeout=5)
            assert ('denied by ACP client' not in error) if choice == 'once' else ('denied by ACP client' in error)
            assert (tmp_path / 'new').exists() == (choice == 'once')
        assert not live.controls.snapshot('s', next_generation)
        assert not any('child-approval:' in route for route in approval._gateway_notify_cbs)
        assert not any('child-approval:' in route for route in approval._gateway_queues)
    finally:
        go.set()
        _unregister_subagent(sid, agent=child)


@pytest.mark.parametrize('invalid', ['stop', 'session', 'record', 'wrong_owner', 'old_live', 'epoch', 'retired', 'revoke'])
def test_invalid_child_owner_never_accepts_consent(owner, invalid):
    from gateway.session_child_approval import child_approval_factory
    from tools.approval_context import get_current_approval_route
    from tools.approval_gateway_wait import _ApprovalEntry
    from tools.delegate_tool_registry import _register_subagent
    authority, live, state, actor, root = owner
    child = SimpleNamespace(_subagent_id='child', _delegate_depth=1, _interrupt_requested=False,
                            _delegate_parent_ref=lambda: root)
    sid = _register_child(child, root, 'edit', owner_session_id='s', owner_transport=object(), owner_session_record=live)
    try:
        with child_approval_factory((authority, 's', 1), root)(child, root, sid):
            route = get_current_approval_route()
            entry = _ApprovalEntry({'command': 'edit', 'allow_session': False, 'allow_permanent': False})
            with approval._lock:
                approval._gateway_queues[route] = [entry]
            approval._gateway_notify_cbs[route](entry.data)
            assert live.controls.snapshot('s', 1)
            from tools.delegate_tool_registry import _active_subagents
            invalidate = {
                'stop': lambda: setattr(child, '_interrupt_requested', True),
                'session': lambda: authority.sessions.update(s=LiveSession(None, 'replacement')),
                'revoke': lambda: live.controls.revoke_children('s'),
                'epoch': lambda: setattr(authority, 'epoch', 'replacement epoch'),
                'retired': lambda: setattr(authority, 'retired', True),
                'record': lambda: _register_subagent({'subagent_id': sid, 'agent': child, 'status': 'running'}),
                'wrong_owner': lambda: _active_subagents[sid].update(owner_session_id='other'),
                'old_live': lambda: _active_subagents[sid].update(owner_session_record=LiveSession(None, 'parent-route')),
            }
            invalidate[invalid]()
            assert not live.controls.snapshot('s', 1)
            assert entry.event.is_set()
            assert entry.result is None
            assert not live.controls.child_prompt_valid(entry.data['request_id'], 1)
        assert route not in approval._gateway_notify_cbs
        assert route not in approval._gateway_queues
        assert not live.controls._child_validators
    finally:
        _unregister_subagent(sid, agent=child)


def test_child_response_and_cleanup_do_not_retire_new_parent_prompt(owner):
    from gateway.session_child_approval import child_approval_factory
    from tools.approval_context import get_current_approval_route
    from tools.approval_gateway_wait import _ApprovalEntry
    authority, live, state, actor, root = owner
    child = SimpleNamespace(_subagent_id='child', _delegate_depth=1, _interrupt_requested=False,
                            _delegate_parent_ref=lambda: root)
    sid = _register_child(child, root, 'edit', owner_session_id='s', owner_transport=object(), owner_session_record=live)
    parent_entry = _ApprovalEntry({'command': 'parent command'})
    try:
        with child_approval_factory((authority, 's', 1), root)(child, root, sid):
            route = get_current_approval_route()
            entry = _ApprovalEntry({'command': 'child command'})
            with approval._lock:
                approval._gateway_queues[route] = [entry]
                approval._gateway_queues['parent-route'] = [parent_entry]
            approval._gateway_notify_cbs[route](entry.data)
            state.execution_generation = 2
            live.controls.register('s', 'parent-route', 2, parent_entry.data)
            with pytest.raises(RuntimeStoreError):
                asyncio.run(authority.respond(actor, SessionRef('profile', 's'), 2,
                                              entry.data['request_id'], {'choice': 'once'}))
            assert entry.result is None
            assert asyncio.run(authority.respond(actor, SessionRef('profile', 's'), 1,
                                                entry.data['request_id'], {'choice': 'once'}))['status'] == 'resolved'
            assert parent_entry.data['request_id'] in live.controls.pending
        assert parent_entry.data['request_id'] in live.controls.pending
    finally:
        approval.unregister_gateway_notify('parent-route')
        _unregister_subagent(sid, agent=child)


def test_real_child_runner_inherits_route_after_parent_binding_exits(owner, tmp_path, monkeypatch):
    from gateway.session_child_approval import bind_owned_child_approvals
    from gateway import session_policy
    from tools import delegate_tool
    from model_tools import handle_function_call
    authority, live, state, actor, root = owner
    monkeypatch.setattr(session_policy, 'active_policy', lambda: SimpleNamespace(source='acp'))
    monkeypatch.setattr(delegate_tool, '_get_worktree_isolation', lambda: False)
    monkeypatch.setattr(delegate_tool, '_get_child_timeout', lambda: 10)
    ready, go = threading.Event(), threading.Event()
    path = tmp_path / 'actual-child.txt'
    root._current_task_id = None
    root._active_children = []
    root._interrupt_requested = False

    class Child:
        _subagent_id = 'runner-child'
        session_id = 'runner-child'
        _delegate_depth = 1
        _interrupt_requested = False
        _delegate_parent_ref = staticmethod(lambda: root)
        tool_progress_callback = None

        def run_conversation(self, **kwargs):
            ready.set()
            assert go.wait(5)
            result = handle_function_call('write_file', {'path': str(path), 'content': 'approved child'})
            return {'final_response': result, 'completed': True, 'messages': []}

        def close(self):
            pass

    with ThreadPoolExecutor(max_workers=1) as pool:
        with bind_owned_child_approvals((authority, 's', 1), root), editor_scope(SimpleNamespace(source='acp', edit_approval_policy='ask', cwd=None)):
            future = pool.submit(contextvars.copy_context().run, delegate_tool._run_single_child,
                                 0, 'edit', Child(), root)
            assert ready.wait(5)
        state.execution_state = 'idle'
        go.set()
        from tests.waiting import wait_until
        try:
            prompt, = wait_until(lambda: live.controls.snapshot('s', 1), timeout=5)
            from acp.schema import AllowedOutcome
            from acp_adapter.gateway_server import GatewayACPAgent
            from unittest.mock import AsyncMock
            editor = GatewayACPAgent()
            editor._conn = SimpleNamespace(
                request_permission=AsyncMock(return_value=SimpleNamespace(
                    outcome=AllowedOutcome(outcome='selected', option_id='allow_once'))),
                session_update=AsyncMock())

            async def rpc(method, **params):
                assert method == 'approval.respond'
                return await authority.respond(actor, SessionRef('profile', params['session_id']),
                    params['execution_generation'], params['prompt_id'], {'choice': params['choice']})

            editor._gateway = SimpleNamespace(rpc=rpc)
            assert asyncio.run(editor._answer_permission('s', prompt)) is True
            card = editor._conn.request_permission.await_args.kwargs['tool_call']
            assert card.kind == 'edit'
            assert card.content[0].new_text == 'approved child'
        finally:
            # Never leave a worker waiting for human consent on an assertion failure.
            for route in tuple(approval._gateway_notify_cbs):
                if route.startswith('child-approval:') and not live.controls.pending:
                    approval.unregister_gateway_notify(route)
        result = future.result(timeout=10)
    assert result['status'] == 'completed', result
    assert path.read_text() == 'approved child'
    assert not live.controls._child_validators
    assert not any(r.startswith('child-approval:') for r in approval._gateway_notify_cbs)


def test_parallel_children_keep_pending_prompts_across_parent_settlement_and_detach(owner):
    from gateway.session_child_approval import child_approval_factory
    from tools.approval_context import get_current_approval_route
    from tools.approval_gateway_wait import _ApprovalEntry
    authority, live, state, actor, root = owner
    factory = child_approval_factory((authority, 's', 1), root)
    children = [SimpleNamespace(_subagent_id=f'parallel-{i}', _delegate_depth=1,
                _interrupt_requested=False, _delegate_parent_ref=lambda: root) for i in range(2)]
    scopes, entries, routes = [], [], []
    try:
        for child in children:
            sid = _register_child(child, root, 'edit', owner_session_id='s', owner_transport=object(), owner_session_record=live)
            scope = factory(child, root, sid)
            scope.__enter__()
            scopes.append(scope)
            route = get_current_approval_route()
            routes.append(route)
            entry = _ApprovalEntry({'command': 'edit'})
            entries.append(entry)
            with approval._lock:
                approval._gateway_queues[route] = [entry]
            approval._gateway_notify_cbs[route](entry.data)
        assert routes[0] != routes[1]
        state.execution_state = 'idle'
        approval.unregister_gateway_notify('parent-route')
        live.subscribers.clear()  # Transport loss is not an explicit close or denial.
        assert len(live.controls.snapshot('s', None)) == 2
        assert all(not e.event.is_set() for e in entries)
        live.subscribers['reattached'] = actor
        assert asyncio.run(authority.respond(actor, SessionRef('profile', 's'), 1,
                                            entries[0].data['request_id'], {'choice': 'once'}))['status'] == 'resolved'
        scopes.pop().__exit__(None, None, None)  # Second child retires only its own route.
        assert routes[0] in approval._gateway_notify_cbs
        assert routes[1] not in approval._gateway_notify_cbs
        assert entries[1].result is None
    finally:
        for scope in reversed(scopes):
            scope.__exit__(None, None, None)
        for child in children:
            _unregister_subagent(child._subagent_id, agent=child)
    assert not live.controls._child_validators


@pytest.mark.parametrize('revoked', [False, True])
def test_factory_captured_before_dispatch_handles_late_nested_child(owner, revoked):
    from gateway.session_child_approval import child_approval_factory
    from tools.approval_context import get_current_approval_route
    from tools.approval_gateway_wait import _ApprovalEntry
    authority, live, state, actor, root = owner
    factory = child_approval_factory((authority, 's', 1), root)
    parent = SimpleNamespace(_delegate_parent_ref=lambda: root)
    child = SimpleNamespace(_subagent_id='nested', _delegate_depth=2, _interrupt_requested=False,
                            _delegate_parent_ref=lambda: parent)
    state.execution_state = 'idle'
    if revoked:
        live.controls.revoke_children('s')
    sid = _register_child(child, parent, 'edit', owner_session_id='s', owner_transport=object(), owner_session_record=live)
    try:
        with factory(child, parent, sid):
            route = get_current_approval_route()
            entry = _ApprovalEntry({'command': 'edit'})
            with approval._lock:
                approval._gateway_queues[route] = [entry]
            notify = approval._gateway_notify_cbs[route]
            if revoked:
                with pytest.raises(RuntimeStoreError):
                    notify(entry.data)
            else:
                notify(entry.data)
                assert live.controls.child_prompt_valid(entry.data['request_id'], 1)
    finally:
        _unregister_subagent(sid, agent=child)


def test_nested_async_registration_remains_owned_by_root_stop(owner, monkeypatch):
    """Real route resolution + Stop selection; registry storage alone is in memory."""
    from gateway.session_child_approval import child_approval_factory
    from tools import async_delegation as ad
    from tools.approval_context import set_current_session_key, reset_current_session_key
    from tools.delegate_tool_dispatch import _resolve_async_session_key
    authority, live, state, actor, root = owner
    child = SimpleNamespace(_subagent_id='nested-owner', session_id='child-session',
                            _delegate_parent_ref=lambda: root, _interrupt_requested=False)
    sid = _register_child(child, root, 'nested background', owner_session_id=None,
                          owner_transport=None, owner_session_record=None)
    assert sid is not None
    records, stopped = {}, []
    monkeypatch.setattr(ad, '_records', records)
    token = set_current_session_key('parent-route')

    def register_and_stop(ident):
        route, ui_id = _resolve_async_session_key(child, '')
        records[ident] = dict(delegation_id=ident, status='running', session_key=route,
                             origin_ui_session_id=ui_id, parent_session_id=child.session_id,
                             interrupt_fn=lambda: stopped.append(ident))
        return ad.interrupt_for_session(session_key='parent-route', parent_session_id=root.session_id)

    try:
        assert register_and_stop('before') == 1
        records.clear()
        with child_approval_factory((authority, 's', 1), root)(child, root, sid):
            assert register_and_stop('inside') == 1
            assert records['inside']['session_key'] == 'parent-route'
        assert stopped == ['before', 'inside']
    finally:
        reset_current_session_key(token)
        _unregister_subagent(sid, agent=child)


@pytest.mark.parametrize('ending', ['once', 'timeout', 'interrupt'])
def test_child_command_wait_uses_private_queue_but_owner_deadline(owner, monkeypatch, ending):
    from gateway.session_child_approval import child_approval_factory
    from tools import approval_context as ctx, approval_human_wait as hw
    from tools import approval_gateway_wait as gw
    authority, live, state, actor, root = owner
    child = SimpleNamespace(_subagent_id='command-child', _delegate_parent_ref=lambda: root,
                            _interrupt_requested=False)
    sid = _register_child(child, root, 'command', owner_session_id=None,
                          owner_transport=None, owner_session_record=None)
    assert sid is not None
    token = ctx.set_current_session_key('parent-route')
    monkeypatch.setattr(hw, '_human_wait_states', {})
    monkeypatch.setattr(ctx, '_get_approval_timeout', lambda: 0 if ending == 'timeout' else 5)
    monkeypatch.setattr(gw, 'is_interrupted', lambda: ending == 'interrupt')
    original_poll = gw._poll_event
    seen = []

    def poll(event, route, **kwargs):
        # Exercise the real poll and its human-wait context, without clock sleeps.
        original_window = gw.human_wait_window
        from contextlib import contextmanager

        @contextmanager
        def window(key):
            seen.append(key)
            with original_window(key):
                assert hw._human_wait_states['parent-route'].pending == 1
                yield

        monkeypatch.setattr(gw, 'human_wait_window', window)
        return original_poll(event, route, **kwargs)

    monkeypatch.setattr(gw, '_poll_event', poll)
    try:
        with child_approval_factory((authority, 's', 1), root)(child, root, sid):
            route = ctx.get_current_approval_route()
            assert route != ctx.get_current_session_key()
            real_notify = approval._gateway_notify_cbs[route]
            assert callable(real_notify)

            def notify(data):
                real_notify(data)
                assert route in approval._gateway_queues
                assert 'parent-route' not in approval._gateway_queues
                if ending == 'once':
                    approval.resolve_gateway_approval(route, 'once', request_id=data['request_id'])

            approval.register_gateway_notify(route, notify)
            cb = approval._gateway_notify_cb(ctx.get_current_session_key())
            result = gw._await_gateway_decision('parent-route', cb, {'command': 'fixture', 'pattern_key': 'fixture'})
            assert seen == ['parent-route']
            assert not approval._gateway_queues.get(route)
            assert (result['choice'] == 'once') == (ending == 'once')
            assert result['resolved'] == (ending != 'timeout')
            assert bool(result.get('cancelled')) == (ending == 'interrupt')
        assert route not in approval._gateway_notify_cbs
        assert ctx.get_current_approval_route() == 'parent-route'
    finally:
        ctx.reset_current_session_key(token)
        _unregister_subagent(sid, agent=child)


def test_wire_data_cannot_extend_an_ordinary_prompt_generation(owner):
    from tools.approval_gateway_wait import _ApprovalEntry
    authority, live, state, actor, root = owner
    entry = _ApprovalEntry({'command': 'ordinary', 'validator': True, 'child': True})
    with approval._lock:
        approval._gateway_queues['parent-route'] = [entry]
    try:
        authority.register_approval('s', 1, 'parent-route', entry.data)
        state.execution_state = 'idle'
        with pytest.raises(RuntimeStoreError):
            asyncio.run(authority.respond(actor, SessionRef('profile', 's'), 1,
                                          entry.data['request_id'], {'choice': 'once'}))
        assert entry.result is None
        assert not live.controls.snapshot('s', None)
        assert not live.controls._child_validators
    finally:
        approval.unregister_gateway_notify('parent-route')


@pytest.mark.asyncio
async def test_explicit_close_revokes_before_waiting_for_workers(owner, monkeypatch):
    from gateway import session_viewer_close
    authority, live, state, actor, root = owner
    authority.pending_closes = {}
    live.subscribers.clear()
    monkeypatch.setattr(session_viewer_close, '_physical_target', lambda *a: 's')
    from unittest.mock import AsyncMock
    monkeypatch.setattr(session_viewer_close, 'settle_viewer_close', AsyncMock())
    monkeypatch.setattr(session_viewer_close, '_persist_close', lambda *a: None)
    before = live.controls._child_epoch
    try:
        await session_viewer_close.close_viewer_session(authority, 's', 'new_session')
        assert live.controls._child_epoch == before + 1
    finally:
        from tools.async_delegation import allow_for_session
        allow_for_session((authority.profile_id, 's'))



