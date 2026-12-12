"""A background child's edit approval in an ACP session outlives the parent turn (carry27 follow-up).

The parent ACP turn dispatches a background ``delegate_task`` child and ends. The child then asks to
edit a file under the session's ``ask`` policy. Before this fix no prompt reached the editor and the
edit came back as "denied by ACP client". Now the prompt goes onto the session's event stream as an
``approval.request``, an answer through ``SessionAuthority.respond`` decides the edit, and an explicit
``/stop``, a viewer close or a retirement end the transport so the child reads "unavailable".

Drives the real ``approval_transport`` (via ``TurnRunner._run_conversation_with_approval``), the real
``dispatch_async_delegation`` lease, the real editor guard (``editor_scope`` +
``maybe_require_edit_approval``) and the real ``SessionAuthority.respond``. Only the authority's
storage reads are replaced.
"""
from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest

import gateway.run as gateway_run  # bootstrap before the per-test home I/O guard
from acp_adapter.edit_approval import maybe_require_edit_approval
from agent.subagents import background as ad
from approval import gate as approval
from gateway.config import Platform
from gateway.run_turn_runner import TurnRunner
from gateway.session import SessionSource
from gateway.session_authority import LiveSession, SessionAuthority
from gateway.session_contract import SessionRef
from gateway.session_local_editor import editor_scope
from gateway.turn_context import TurnContext
from persistence.core.errors import AuthorityRefusal
from tests.waiting import wait_until

SESSION_ID = "s"
ROUTE = "agent:main:local:dm:s"
ASK = SimpleNamespace(source="acp", edit_approval_policy="ask", cwd=None)


@pytest.fixture
def owner(monkeypatch):
    """A canonical owner whose turn generation 1 runs, then settles; a subscribed viewer."""
    monkeypatch.setattr(approval.approval_context, "_get_approval_timeout", lambda: 10)
    ad._reset_for_tests()
    authority = SessionAuthority.__new__(SessionAuthority)
    authority.profile_id, authority.epoch = "profile", "epoch"
    authority.retiring = authority.retired = False
    authority.executing = {}
    source = SessionSource(platform=Platform.LOCAL, chat_id=SESSION_ID, chat_type="dm", user_id="u")
    live = LiveSession(source, ROUTE)
    actor = object()
    live.subscribers["viewer"] = actor
    authority.sessions = {SESSION_ID: live}
    state = SimpleNamespace(execution_generation=1, execution_state="running")
    monkeypatch.setattr(authority, "_handle", lambda ref: state)
    monkeypatch.setattr(authority, "authorize", lambda actor_arg, ref, capability: (
        None if ref.session_id == SESSION_ID and actor_arg is actor else
        (_ for _ in ()).throw(AuthorityRefusal("permission_denied"))))
    frames = []
    live.event_stream.observers.add(frames.append)
    yield SimpleNamespace(authority=authority, live=live, state=state, actor=actor, frames=frames)
    ad.interrupt_all()
    ad._reset_for_tests()
    approval.unregister_gateway_notify(ROUTE)
    with approval._lock:
        approval._gateway_queues.pop(ROUTE, None)


def _acp_turn(o, monkeypatch, *, source="acp"):
    from gateway import session_policy
    monkeypatch.setattr(session_policy, "active_policy", lambda: SimpleNamespace(source=source))
    runner = object.__new__(gateway_run.GatewayRunner)
    runner.adapters = {}
    runner.config = runner.hooks = runner.session_authority = None
    runner._consume_pending_native_image_paths = lambda key: []
    ctx = TurnContext(source=o.live.source, session_key=ROUTE, session_id=SESSION_ID, user_config={},
                      message="go", _run_still_current=lambda: True)
    turn = TurnRunner.__new__(TurnRunner)
    turn._runner, turn._ctx = runner, ctx
    turn._approval_owner = (o.authority, SESSION_ID, 1)
    return turn


def _dispatch_then_end(turn, child_body, o):
    """The parent ACP turn dispatches a background child and returns; generation 1 settles."""
    dispatched = {}

    def run_conversation(message, **_kw):
        dispatched.update(ad.dispatch_async_delegation(
            goal="write a file", context=None, toolsets=None, role="leaf", model=None,
            session_key=ROUTE, runner=child_body))
        return {"final_response": "started a helper"}

    turn._run_conversation_with_approval(SimpleNamespace(run_conversation=run_conversation), [], None, None, None)
    assert dispatched["status"] == "dispatched"
    assert approval._gateway_notify_cbs.get(ROUTE) is None, "the parent turn ended: its notifier is gone"
    o.state.execution_state = "idle"  # the parent's generation is no longer running


def _edit_child(path, go, results):
    def child():
        assert go.wait(5)
        with editor_scope(ASK):
            results.append(maybe_require_edit_approval("write_file", {"path": str(path), "content": "child"}))
        if results[-1] is None:
            path.write_text("child")  # the guard let it through: the tool would now write
        return {"status": "completed"}
    return child


def _requests(o):
    return [f["params"] for f in o.frames if f["params"]["type"] == "approval.request"]


def _settled(o):
    return [f["params"] for f in o.frames if f["params"]["type"] == "approval.settled"]


def _respond(o, prompt, choice, *, generation=None, actor=None):
    return asyncio.run(o.authority.respond(actor or o.actor, SessionRef("profile", SESSION_ID),
                                           prompt["execution_generation"] if generation is None else generation,
                                           prompt["prompt_id"], {"choice": choice}))


@pytest.mark.parametrize("choice", ["once", "deny"])
def test_child_edit_after_the_parent_turn_is_asked_on_the_session_stream(owner, monkeypatch, tmp_path, choice):
    o, path, go, results = owner, tmp_path / "new.txt", threading.Event(), []
    _dispatch_then_end(_acp_turn(o, monkeypatch), _edit_child(path, go, results), o)
    go.set()
    request, = wait_until(lambda: _requests(o), timeout=5, what="the child's approval.request")
    payload = request["payload"]
    assert payload["choices"] == ["once", "deny"]
    assert payload["edit"]["new_text"] == "child"
    assert payload["execution_generation"] == 1
    assert "execution_generation" not in request and "admission_id" not in request, \
        "a child prompt is never stamped as the running turn's"
    assert not path.exists()
    # Viewers who reattach see it too, although generation 1 is no longer running.
    assert [p["prompt_id"] for p in o.live.controls.snapshot(SESSION_ID, None)] == [payload["prompt_id"]]
    assert _respond(o, payload, choice)["status"] == "resolved"
    wait_until(lambda: results, timeout=5, what="the child's guard returned")
    if choice == "once":
        assert results == [None] and path.read_text() == "child"
    else:
        assert "denied by ACP client" in results[0] and not path.exists()
    wait_until(lambda: _settled(o), timeout=5, what="the prompt settled for every viewer")
    assert not o.live.controls.pending and not o.live.controls._child_validators


def test_child_prompt_is_answerable_while_a_new_turn_runs_without_touching_it(owner, monkeypatch, tmp_path):
    """A newer turn (generation 2) runs while the child waits: the child's answer under its own
    generation never retires the new turn's prompt, and generation 2 cannot answer the child's."""
    from approval.gateway_wait import _ApprovalEntry
    o, path, go, results = owner, tmp_path / "new.txt", threading.Event(), []
    _dispatch_then_end(_acp_turn(o, monkeypatch), _edit_child(path, go, results), o)
    go.set()
    request, = wait_until(lambda: _requests(o), timeout=5)
    child_prompt = request["payload"]
    o.state.execution_generation, o.state.execution_state = 2, "running"
    o.authority.executing[SESSION_ID] = 2
    parent_entry = _ApprovalEntry({"command": "parent command"})
    with approval._lock:
        approval._gateway_queues.setdefault(ROUTE, []).append(parent_entry)
    o.live.controls.register(SESSION_ID, ROUTE, 2, parent_entry.data)
    try:
        with pytest.raises(AuthorityRefusal):
            _respond(o, child_prompt, "once", generation=2)
        assert not results
        assert _respond(o, child_prompt, "once")["status"] == "resolved"
        wait_until(lambda: results, timeout=5)
        assert results == [None]
        assert parent_entry.data["request_id"] in o.live.controls.pending, "the new turn's prompt stays"
    finally:
        approval.withdraw_gateway_approval(ROUTE, parent_entry.data["request_id"], "test teardown")


def test_child_prompt_refuses_an_unsubscribed_or_foreign_actor(owner, monkeypatch, tmp_path):
    o, path, go, results = owner, tmp_path / "new.txt", threading.Event(), []
    _dispatch_then_end(_acp_turn(o, monkeypatch), _edit_child(path, go, results), o)
    go.set()
    request, = wait_until(lambda: _requests(o), timeout=5)
    prompt = request["payload"]
    with pytest.raises(AuthorityRefusal):
        _respond(o, prompt, "once", actor=object())
    o.live.subscribers.clear()
    with pytest.raises(AuthorityRefusal):
        _respond(o, prompt, "once")
    o.live.subscribers["viewer"] = o.actor
    with pytest.raises(AuthorityRefusal):
        _respond(o, prompt, "always")  # an edit is a one-use consent
    assert not results and not path.exists()
    assert _respond(o, prompt, "deny")["status"] == "resolved"
    wait_until(lambda: results, timeout=5)


def _revoke(o, how, monkeypatch):
    if how == "stop":
        from gateway import session_ancillary
        monkeypatch.setattr(session_ancillary, "physical_target", lambda authority, ref: SESSION_ID)
        session_ancillary._interrupt_delegations(o.authority, SessionRef("profile", SESSION_ID))
    elif how == "retire":
        from gateway import session_mutations
        o.authority.runner = SimpleNamespace(session_store=None)
        monkeypatch.setattr("gateway.session_policy.release_launch_secrets", lambda *a: None)
        monkeypatch.setattr("gateway.session_policy.release_session_workspaces", lambda *a: None)
        # The rest of retirement (local adapter state, editor MCP, prefill, devices) is not under test.
        monkeypatch.setattr("gateway.session_local.forget_live_session", lambda *a: None)
        monkeypatch.setattr("gateway.session_local_mcp.release_editor_mcp", lambda *a: None)
        monkeypatch.setattr("gateway.session_worker_construct.release_session_prefill", lambda *a: None)
        monkeypatch.setattr(session_mutations, "release_session_devices", lambda *a: None)
        session_mutations.retire_live_sessions(o.authority, [SESSION_ID])
    elif how == "close":
        from gateway import session_viewer_close
        from unittest.mock import AsyncMock
        o.authority.pending_closes = {}
        o.live.subscribers.clear()
        monkeypatch.setattr(session_viewer_close, "_physical_target", lambda *a: SESSION_ID)
        monkeypatch.setattr(session_viewer_close, "_store_and_settle", AsyncMock())
        asyncio.run(session_viewer_close.close_viewer_session(o.authority, SESSION_ID, "new_session"))
    else:
        raise AssertionError(how)


@pytest.mark.parametrize("how", ["stop", "close", "retire"])
def test_ending_the_session_withdraws_a_waiting_child_prompt_as_unavailable(owner, monkeypatch, tmp_path, how):
    """The child's background run keeps going here (its runner ignores interrupts), so only the
    transport revoke can end the wait: it must read "unavailable", never a denial."""
    o, path, go, results = owner, tmp_path / "new.txt", threading.Event(), []
    _dispatch_then_end(_acp_turn(o, monkeypatch), _edit_child(path, go, results), o)
    go.set()
    request, = wait_until(lambda: _requests(o), timeout=5)
    _revoke(o, how, monkeypatch)
    wait_until(lambda: results, timeout=5, what="the child's wait was withdrawn")
    assert "Edit approval unavailable" in results[0] and "denied" not in results[0]
    assert not path.exists()
    assert not o.live.controls.pending and not o.live.controls._child_validators
    assert request["payload"]["prompt_id"] in [s["payload"]["prompt_id"] for s in _settled(o)]


@pytest.mark.parametrize("how", ["stop", "close", "retire"])
def test_a_child_that_asks_after_the_session_ended_is_unavailable(owner, monkeypatch, tmp_path, how):
    o, path, go, results = owner, tmp_path / "new.txt", threading.Event(), []
    _dispatch_then_end(_acp_turn(o, monkeypatch), _edit_child(path, go, results), o)
    _revoke(o, how, monkeypatch)
    go.set()
    wait_until(lambda: results, timeout=5)
    assert "Edit approval unavailable" in results[0] and "denied" not in results[0]
    assert not _requests(o) and not path.exists()


def test_a_turn_stop_does_not_end_the_child_transport(owner, monkeypatch, tmp_path):
    """A turn Stop (``session.interrupt``) leaves background children running (upstream 3ae67dc3d6):
    it must not revoke their approvals either. Only revoke_children does."""
    o, path, go, results = owner, tmp_path / "new.txt", threading.Event(), []
    _dispatch_then_end(_acp_turn(o, monkeypatch), _edit_child(path, go, results), o)
    before = o.live.controls.child_epoch
    # The turn ending and the next turn starting are not revocations.
    approval.unregister_gateway_notify(ROUTE)
    o.state.execution_generation, o.state.execution_state = 2, "running"
    go.set()
    request, = wait_until(lambda: _requests(o), timeout=5)
    assert o.live.controls.child_epoch == before
    assert _respond(o, request["payload"], "once")["status"] == "resolved"
    wait_until(lambda: results, timeout=5)
    assert results == [None]


def test_child_timeout_retires_the_card_and_reads_unavailable(owner, monkeypatch, tmp_path):
    monkeypatch.setattr(approval.approval_context, "_get_approval_timeout", lambda: 1)
    o, path, go, results = owner, tmp_path / "new.txt", threading.Event(), []
    _dispatch_then_end(_acp_turn(o, monkeypatch), _edit_child(path, go, results), o)
    go.set()
    request, = wait_until(lambda: _requests(o), timeout=5)
    assert request["payload"]["timeout_s"] == 1
    wait_until(lambda: results, timeout=5)
    assert "Edit approval unavailable" in results[0] and "timed out" in results[0]
    wait_until(lambda: _settled(o), timeout=5, what="the expired card is retired for every viewer")
    assert not o.live.controls.pending


def test_a_non_acp_local_turn_still_fails_closed(owner, monkeypatch, tmp_path):
    """TUI/Desktop keep upstream's behaviour: no transport after the turn, so the child is refused
    (and reported unavailable, never as a denial)."""
    o, path, go, results = owner, tmp_path / "new.txt", threading.Event(), []
    _dispatch_then_end(_acp_turn(o, monkeypatch, source="tui"), _edit_child(path, go, results), o)
    go.set()
    wait_until(lambda: results, timeout=5)
    assert "Edit approval unavailable" in results[0]
    assert not _requests(o)


def test_wire_fields_cannot_make_an_ordinary_prompt_outlive_its_generation(owner):
    """Only the in-process transport installs a validator; a payload claiming to be a child's is not one."""
    from approval.gateway_wait import _ApprovalEntry
    o = owner
    entry = _ApprovalEntry({"command": "ordinary", "validator": True, "child": True, "background": True})
    with approval._lock:
        approval._gateway_queues[ROUTE] = [entry]
    o.live.controls.register(SESSION_ID, ROUTE, 1, entry.data)
    o.state.execution_state = "idle"
    with pytest.raises(AuthorityRefusal):
        asyncio.run(o.authority.respond(o.actor, SessionRef("profile", SESSION_ID), 1,
                                        entry.data["request_id"], {"choice": "once"}))
    assert entry.result is None
    assert not o.live.controls._child_validators
