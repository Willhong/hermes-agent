"""The lease transport an ACP turn leaves its background children (carry27 follow-up to #133514).

A background ``delegate_task`` child keeps the ``background_notify`` its dispatching turn published
(``approval.notify_lease``). Chat platforms publish one that renders through the chat adapter
(``gateway/run_turn_runner_approval_transport.py``). A local viewer publishes none, so a child that
asks after the parent turn ended fails closed. For an ACP session that turned the edit approval
prompt into "Edit approval denied by ACP client" for an edit nobody was ever asked about.

This module is the ACP counterpart: the child's prompt goes onto the session's own event stream as
an ``approval.request`` the attached editor shows as a permission card, answered through
``approval.respond`` like any other prompt. It never borrows the parent turn's generation: the prompt
carries the dispatching generation only as its wire identity, is published without the execution
stamp, and stays answerable after that generation settled (``PendingControls`` child prompts).

The transport ends with the session's ownership, not with a turn: an explicit ``/stop``, the viewer
closing the session, the session's retirement and the profile's retirement revoke it
(``PendingControls.revoke_children``). A turn Stop does not: it no longer ends background children
(upstream 3ae67dc3d6), so it must not end their approvals either. Once revoked, a waiting prompt is
withdrawn and a new one fails to deliver; both read as "unavailable", never as a denial.
"""
from __future__ import annotations

UNAVAILABLE = "Approval notification unavailable: the session that dispatched this background task was stopped or closed"


def acp_background_notify(turn):
    """The ``background_notify`` for an ACP turn that has a canonical owner, else None."""
    owner = getattr(turn, "_approval_owner", None)
    if owner is None:
        return None
    from gateway.session_policy import active_policy
    policy = active_policy()
    if policy is None or getattr(policy, "source", None) != "acp":
        return None
    authority, session_id, generation = owner
    live = authority.sessions.get(session_id)
    route = turn._ctx.session_key or ""
    if live is None or not route:
        return None
    controls = live.controls
    # Captured now: a revoke, a new authority epoch or a replaced live session invalidates it for good.
    epoch, child_epoch = authority.epoch, controls.child_epoch

    def valid():
        return (controls.child_epoch == child_epoch and authority.epoch == epoch
                and not getattr(authority, "retiring", False) and not getattr(authority, "retired", False)
                and authority.sessions.get(session_id) is live)

    def background_notify(data):
        from approval.gate import observe_gateway_settle
        with live.event_stream.lock:
            if not valid():
                raise RuntimeError(UNAVAILABLE)
            controls.register(session_id, route, generation, data, timeout_s=data.get("timeout_s"),
                              validator=valid)
        request_id = data["request_id"]
        # The waiter may end without an answer through this surface (timeout, lease release when the
        # child exits): the card is retired then, not at some later snapshot. An entry that already
        # ended before the observer could attach is retired right away.
        if not observe_gateway_settle(route, request_id, lambda _reason: controls.settle_children(session_id)):
            controls.settle_children(session_id)
            return
        from gateway.session_prompt_hooks import control_opened
        control_opened(authority, session_id, controls, request_id)

    return background_notify
