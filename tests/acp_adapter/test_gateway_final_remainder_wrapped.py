"""A final the owner wrapped around its own stream is shown once, not appended in full again.

The gateway's settled reply can differ from the streamed deltas only around them: the stream opened
with whitespace the final trimmed, ``show_reasoning`` prepended a reasoning block (already shown as
thought chunks), or the runtime footer appended a line. The editor must add only the unseen footer.
"""
from acp_adapter.gateway_reply import GatewayReplyMixin

BODY = "맞아, 업데이트 때문에 생긴 변화야.\n\n**왜**\n- 이유 하나\n- 이유 둘"
FOOTER = "\n\nclaude-opus-5-5 · 27% · ~"
REASONING = "💭 **Reasoning:**\n```\n**Planning the reply**\n```\n\n"


def _remainder(streamed, text):
    mixin = GatewayReplyMixin()
    mixin._streamed, mixin._segments, mixin._cut = {"a": streamed}, {}, {}
    return mixin._final_remainder("a", {"text": text, "outcome": "completed"})


def test_leading_whitespace_stream_with_footer_adds_only_the_footer():
    assert _remainder("\n\n" + BODY, BODY + FOOTER) == FOOTER


def test_reasoning_prefixed_final_adds_nothing():
    assert _remainder(BODY, REASONING + BODY) == ""


def test_reasoning_prefix_and_footer_adds_only_the_footer():
    assert _remainder("\n\n" + BODY, REASONING + BODY + FOOTER) == FOOTER


def test_a_genuinely_different_final_is_still_shown_in_full():
    assert _remainder("Let me check. ", "Done: the file is fixed.") == "\n\nDone: the file is fixed."


def test_a_final_that_continues_with_new_paragraphs_is_shown_in_full():
    text = "Intro\n\n" + BODY + "\n\nMore analysis\nacross lines"
    assert _remainder(BODY, text) == "\n\n" + text


def test_plain_prefix_stream_is_unchanged():
    assert _remainder("Hello ", "Hello world") == "world"
