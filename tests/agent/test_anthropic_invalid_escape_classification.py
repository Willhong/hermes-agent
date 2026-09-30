"""The flip is only effective if ``settle_unrecovered_error`` does NOT treat the
armed invalid-escape ValueError as a non-retryable local validation error.

Guards the regression where the flip handler set ``_force_nonstream_next_call``
but the error was still classified as a local bug, so the turn took the
non-retryable client-error path and eagerly fell back to another provider —
the flag was set but never consumed (opus -> Codex mid-session in the same tick).

Re-homed onto the Sep-2026 turn_*.py decomposition: the classifier moved from
the monolithic ``run_conversation`` (agent/conversation_loop.py) into
``agent/turn_api_error.py::settle_unrecovered_error``, and the exclusion is now a
``_flipped_invalid_escape`` gate on top of the pure ``_is_local_validation_error``
predicate. This mirrors that gate expression so any future refactor must preserve
the invariant.
"""
from unittest.mock import MagicMock

from agent.turn_api_error import _is_local_validation_error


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
    return agent


def _is_client_error_local_part(agent, api_error):
    """Mirror the local-validation half of ``settle_unrecovered_error``'s
    ``is_client_error`` expression (the classified-reason half is orthogonal):

        _flipped = _force_nonstream_next_call and _is_invalid_escape_stream_error(err)
        local    = _is_local_validation_error(err) and not _flipped

    True here => the turn takes the non-retryable client-error path (eager
    fallback). False => it stays retryable, so the non-stream flip is honoured.
    """
    _flipped = (
        getattr(agent, "_force_nonstream_next_call", False)
        and agent._is_invalid_escape_stream_error(api_error)
    )
    return _is_local_validation_error(api_error) and not _flipped


class TestFlippedInvalidEscapeIsRetryable:
    def test_flipped_invalid_escape_is_retryable(self):
        """Flag armed + invalid-escape error => NOT a client error, so the loop
        retries on the same provider (flip honoured)."""
        agent = _make_anthropic_agent()
        agent._force_nonstream_next_call = True  # armed by the flip handler
        err = ValueError("invalid escape at line 1 column 357")
        assert _is_client_error_local_part(agent, err) is False

    def test_invalid_escape_without_flag_is_transient_upstream(self):
        """Upstream now lists ``invalid escape at line`` in
        PROVIDER_STREAM_PARSE_MARKERS, so a bare invalid-escape ValueError is a
        transient provider stream-parse failure (retryable) even with the flag
        NOT armed. The bounded-retry guarantee comes from the retry budget, not
        from this classification; the carry only adds the non-stream flip."""
        agent = _make_anthropic_agent()
        assert getattr(agent, "_force_nonstream_next_call", False) is False
        err = ValueError("invalid escape at line 1 column 357")
        assert _is_client_error_local_part(agent, err) is False

    def test_unrelated_valueerror_still_non_retryable(self):
        """A genuine local ValueError (programming bug) stays non-retryable even
        with the flag set — the exclusion is narrow to the invalid-escape
        predicate, it does not blanket-exempt every ValueError."""
        agent = _make_anthropic_agent()
        agent._force_nonstream_next_call = True
        err = ValueError("some unrelated local bug")
        assert _is_client_error_local_part(agent, err) is True
