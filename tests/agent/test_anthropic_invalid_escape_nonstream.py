"""Anthropic streaming ``invalid escape`` must flip to non-streaming on the
SAME provider instead of failing over to the fallback model.

When Claude emits a tool call whose input JSON carries a JSON-*invalid*
backslash escape (raw regex ``\\d``/``\\w``, a Windows path ``C:\\Users``, a
``\\ `` backslash-space, ...), the Anthropic SDK's incremental
``jiter.from_json`` accumulate raises ``ValueError("invalid escape at line 1
column N")`` while stitching the streamed ``input_json_delta`` chunks. This is
deterministic across every ``partial_mode``, so re-streaming the identical turn
is doomed — the pre-fix behaviour fell straight through to the provider fallback
chain and silently swapped ``claude-opus-4-8`` for the Codex fallback mid-session.

The fix (three layers, matching the carried commits 05844d1a65 + 34b82eab55,
re-homed onto the Sep-2026 turn_*.py decomposition):
  - run_agent.AIAgent._is_invalid_escape_stream_error — the predicate.
  - chat_completion_helpers._StreamingCall._handle_stream_error — set a ONE-SHOT
    ``_force_nonstream_next_call`` flag and stop (propagate the error) so the main
    retry loop re-issues the SAME turn.
  - turn_api_call._should_stream — consume the one-shot flag (non-stream this
    retry, then clear it).
  - turn_api_error.settle_unrecovered_error — do NOT classify the flipped
    invalid-escape ValueError as a non-retryable local validation error.
"""
from unittest.mock import MagicMock

import pytest


def _make_anthropic_agent(**kwargs):
    from run_agent import AIAgent

    defaults = dict(
        api_key="test-key",
        base_url="https://example.com/v1",
        model="claude-opus-4-8",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
    )
    defaults.update(kwargs)
    agent = AIAgent(**defaults)
    agent.api_mode = "anthropic_messages"
    agent._anthropic_client = MagicMock()
    agent._anthropic_api_key = "test-anthropic-key"
    return agent


class TestInvalidEscapePredicate:
    def test_predicate_matches_real_error_messages(self):
        agent = _make_anthropic_agent()
        for col in (139, 357, 520, 669, 2782):
            err = ValueError(f"invalid escape at line 1 column {col}")
            assert agent._is_invalid_escape_stream_error(err) is True

    def test_predicate_ignores_expected_ident(self):
        """The sibling 'expected ident' malformed-frame error is a DIFFERENT
        recovery (transient retry), not the invalid-escape non-stream flip."""
        agent = _make_anthropic_agent()
        err = ValueError("expected ident at line 1 column 149")
        assert agent._is_invalid_escape_stream_error(err) is False
        # ...and it is still recognized by the transient parse-error predicate.
        assert agent._is_provider_stream_parse_error(err) is True

    def test_predicate_false_for_non_anthropic_mode(self):
        agent = _make_anthropic_agent()
        agent.api_mode = "chat_completions"
        err = ValueError("invalid escape at line 1 column 357")
        assert agent._is_invalid_escape_stream_error(err) is False

    def test_predicate_false_for_non_valueerror(self):
        agent = _make_anthropic_agent()
        assert (
            agent._is_invalid_escape_stream_error(
                RuntimeError("invalid escape at line 1 column 357")
            )
            is False
        )


class TestShouldStreamHonoursOneShotFlag:
    """The one-shot ``_force_nonstream_next_call`` flag routes exactly one retry
    through the non-streaming path, then clears itself so later turns keep
    streaming UX (distinct from the session-wide ``_disable_streaming``)."""

    def test_flag_forces_non_stream_then_clears(self):
        from agent.turn_api_call import _should_stream

        agent = _make_anthropic_agent()
        agent._disable_streaming = False
        agent._force_nonstream_next_call = True
        # Give it stream consumers so the ONLY reason to disable streaming is the flag.
        agent._has_stream_consumers = lambda: True

        assert _should_stream(agent) is False  # flag honoured this retry
        assert agent._force_nonstream_next_call is False  # one-shot: cleared
        assert _should_stream(agent) is True  # later turns stream again

    def test_disable_streaming_still_wins(self):
        from agent.turn_api_call import _should_stream

        agent = _make_anthropic_agent()
        agent._disable_streaming = True
        agent._force_nonstream_next_call = False
        assert _should_stream(agent) is False
