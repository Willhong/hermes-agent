"""Regression tests for ``speed`` surviving a route change (Anthropic Fast Mode -> Codex).

With ``agent.service_tier: fast`` pinned on an Anthropic primary, ``agent.request_overrides``
carries ``{"speed": "fast"}``. When Anthropic rate-limits the turn (``Usage credits are required
for fast mode.``) the provider fallback swaps the agent onto ``openai-codex``/``gpt-5.6-sol`` in
place but kept ``request_overrides`` verbatim, so the Codex Responses preflight aborted the very
turn the fallback existed to rescue:

    Codex Responses request has unsupported field(s): speed.

``service_tier`` is deliberately left alone — only the OpenAI-wire builders splat overrides into
the request, and the xAI Responses route strips unsupported tiers itself.
"""

import pytest

from agent.fast_mode import rescope_request_overrides
from agent.transports.codex import ResponsesApiTransport


class _Agent:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _agent(**kw):
    defaults = {"model": "claude-opus-4-8", "provider": "anthropic",
                "base_url": "https://api.anthropic.com", "api_mode": "anthropic_messages"}
    return _Agent(**{**defaults, **kw})


def test_fallback_to_codex_drops_speed():
    a = _agent(model="gpt-5.6-sol", provider="openai-codex",
               base_url="https://chatgpt.com/backend-api/codex/", api_mode="codex_responses",
               request_overrides={"speed": "fast", "extra_body": {"k": "v"}})
    rescope_request_overrides(a)
    assert "speed" not in a.request_overrides
    assert a.request_overrides["extra_body"] == {"k": "v"}  # unrelated overrides untouched


def test_anthropic_route_keeps_speed():
    a = _agent(request_overrides={"speed": "fast"})
    rescope_request_overrides(a)
    assert a.request_overrides == {"speed": "fast"}


def test_service_tier_is_not_rescoped():
    a = _agent(model="gpt-5.6-sol", provider="openai-codex",
               base_url="https://chatgpt.com/backend-api/codex/", api_mode="codex_responses",
               request_overrides={"service_tier": "priority"})
    rescope_request_overrides(a)
    assert a.request_overrides == {"service_tier": "priority"}


@pytest.mark.parametrize("overrides", [None, {}, {"speed": "slow"}])
def test_noop_without_a_pinned_fast_speed(overrides):
    a = _agent(request_overrides=overrides)
    rescope_request_overrides(a)
    assert a.request_overrides == overrides


def test_codex_transport_strips_speed_from_request_overrides():
    """Defense in depth: a delegate child inheriting the parent's overrides reaches the
    transport without going through the fallback/switch rescope."""
    kwargs = ResponsesApiTransport().build_kwargs(
        model="gpt-5.6-sol", messages=[{"role": "user", "content": "hi"}], tools=[],
        base_url="https://chatgpt.com/backend-api/codex/", provider="openai-codex",
        is_codex_backend=True, request_overrides={"speed": "fast"},
    )
    assert "speed" not in kwargs
