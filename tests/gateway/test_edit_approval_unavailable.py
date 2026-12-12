"""An edit nobody was asked about is "unavailable", never "denied by ACP client".

Only a delivered human ``deny`` may read as a denial. No prompt route, a failed delivery, a timeout or
a withdrawn prompt all mean no human decision exists, and the file stays untouched either way.
"""
from types import SimpleNamespace

import pytest

from acp_adapter.edit_approval import maybe_require_edit_approval
from approval import gate as approval
from approval.context import reset_current_session_key, set_current_session_key
from gateway.session_local_editor import editor_scope

ASK = SimpleNamespace(source='acp', edit_approval_policy='ask', cwd=None)


def _guard(path):
    with editor_scope(ASK):
        return maybe_require_edit_approval('write_file', {'path': str(path), 'content': 'x'})


def test_missing_route_is_unavailable_not_denied(tmp_path):
    token = set_current_session_key('no-notifier-route')
    try:
        error = _guard(tmp_path / 'new')
    finally:
        reset_current_session_key(token)
    assert 'Edit approval unavailable' in error
    assert 'denied' not in error
    assert not (tmp_path / 'new').exists()


def test_failed_delivery_is_unavailable(tmp_path):
    """The real waiter: the notifier raises, so the prompt never reached anyone."""
    route = 'raising-notifier'

    def notify(data):
        raise RuntimeError('client went away')

    approval.register_gateway_notify(route, notify)
    token = set_current_session_key(route)
    try:
        error = _guard(tmp_path / 'new')
    finally:
        reset_current_session_key(token)
        approval.unregister_gateway_notify(route)
    assert 'Edit approval unavailable' in error and 'could not be delivered' in error
    assert 'denied' not in error
    assert not (tmp_path / 'new').exists()
    assert not approval._gateway_queues.get(route)


def test_timeout_is_unavailable(tmp_path, monkeypatch):
    """The real waiter with a zero timeout: delivered, but nobody answered."""
    from approval import context as ctx
    route = 'silent-notifier'
    monkeypatch.setattr(ctx, '_get_approval_timeout', lambda: 0)
    approval.register_gateway_notify(route, lambda data: None)
    token = set_current_session_key(route)
    try:
        error = _guard(tmp_path / 'new')
    finally:
        reset_current_session_key(token)
        approval.unregister_gateway_notify(route)
    assert 'Edit approval unavailable' in error and 'timed out' in error
    assert 'denied' not in error
    assert not (tmp_path / 'new').exists()


def test_withdrawn_prompt_is_unavailable(tmp_path):
    """The prompt was withdrawn (session closed / client cannot render): a cancel, not a deny."""
    route = 'withdrawing-notifier'

    def notify(data):
        # The waiter enqueues right after notify returns; withdraw once it is there.
        import threading

        def withdraw():
            import time
            for _ in range(500):
                if approval.withdraw_gateway_approval(route, data['request_id'], 'session closed'):
                    return
                time.sleep(0.01)
        threading.Thread(target=withdraw, daemon=True).start()

    approval.register_gateway_notify(route, notify)
    token = set_current_session_key(route)
    try:
        error = _guard(tmp_path / 'new')
    finally:
        reset_current_session_key(token)
        approval.unregister_gateway_notify(route)
    assert 'Edit approval unavailable' in error and 'withdrawn' in error
    assert 'denied' not in error
    assert not (tmp_path / 'new').exists()


@pytest.mark.parametrize('choice', ['once', 'deny'])
def test_delivered_answer_keeps_its_meaning(tmp_path, choice):
    """A real human answer: ``deny`` stays "denied by ACP client", ``once`` lets the edit through."""
    import threading
    route = 'answering-notifier'

    def notify(data):
        def answer():
            import time
            for _ in range(500):
                if approval.resolve_gateway_approval(route, choice, request_id=data['request_id']):
                    return
                time.sleep(0.01)
        threading.Thread(target=answer, daemon=True).start()

    approval.register_gateway_notify(route, notify)
    token = set_current_session_key(route)
    try:
        error = _guard(tmp_path / 'new')
    finally:
        reset_current_session_key(token)
        approval.unregister_gateway_notify(route)
    if choice == 'once':
        assert error is None
    else:
        assert 'Edit approval denied by ACP client' in error
        assert 'unavailable' not in error
