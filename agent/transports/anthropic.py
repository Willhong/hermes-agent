"""Anthropic Messages API transport: conversion via agent/anthropic_adapter.py, normalization here."""

import re
from typing import Any, Collection, Dict, List, Optional, Tuple

from agent.transports.base import ProviderTransport
from agent.transports.types import NormalizedResponse, ToolCall

_MCP_PREFIX = "mcp__"
_THINKING_TYPES = ("thinking", "redacted_thinking")


def _unprefix_oauth_tool_name(name: str, offered: Collection[str] = ()) -> str:
    """Reverse the OAuth-wire ``mcp__`` prefix back to the registered tool name.
    Two originals map onto one wire name (``read_file`` / ``mcp_linear_get_issue``), so
    resolve against the names actually offered before consulting the registry. A registered
    name can be withheld by check_fn while remaining discoverable through get_entry; it must
    not shadow a different offered tool that shares the wire name. Registry fallback keeps
    native precedence when no offered candidate matches. OAuth wire aliases are checked LAST."""
    from agent.anthropic_adapter import _OAUTH_TOOL_NAME_REVERSE_ALIASES
    from tools.registry import registry as _tool_registry
    bare = name[len(_MCP_PREFIX):]
    candidates = (name, "mcp_" + bare, bare)
    for candidate in candidates:
        if candidate in offered:
            return candidate
    for candidate in candidates:
        if _tool_registry.get_entry(candidate):
            return candidate
    return _OAUTH_TOOL_NAME_REVERSE_ALIASES.get(bare, name)


# build_kwargs params forwarded to build_anthropic_kwargs, with the defaults applied when absent.
_BUILD_KWARG_DEFAULTS = {
    "max_tokens": 16384, "reasoning_config": None, "tool_choice": None, "is_oauth": False, "preserve_dots": False,
    "context_length": None, "base_url": None, "fast_mode": False, "drop_context_1m_beta": False,
}

# ── Text-embedded tool-call salvage (issue: opus-4-8 antml: prefix drop) ──
# Anthropic OAuth turns tool calls into structured ``tool_use`` blocks ONLY
# when the model emits the namespaced ``antml:invoke`` markup correctly.
# Some Claude builds (observed: opus-4-8) intermittently drop either the
# ``antml:`` namespace prefix (emitting bare ``<invoke name="...">``) or the
# opening angle bracket on the outer invoke tag (emitting
# ``antml:invoke name="...">`` while keeping the closing ``</invoke>``).
# The API can't recognise it, so it comes back as a plain ``text`` block with
# ``stop_reason="end_turn"`` and NO ``tool_use`` — the agent loop then treats
# the turn as a final answer and halts WITHOUT running the tool.
#
# These regexes recover a *complete* invoke block (closing tag required) from
# assistant text so the transport can re-promote it to a real tool call.
# Both the namespaced (``antml:invoke``) and bare (``invoke``) spellings are
# matched, and the opening-tag angle bracket is optional only when the
# namespace is still present. The opening tag's CLOSING ``>`` is also optional
# (``>?``): opus-4-8 in long sessions sometimes drops BOTH angle brackets of
# the outer invoke tag (emitting ``antml:invoke name="..."`` directly followed
# by the first ``<parameter>`` on the next line) while keeping the closing
# ``</invoke>``. A required ``>`` would miss that variant and leak the raw
# markup into chat. Plain prose like ``invoke name="..."`` is still not
# salvaged because a closing ``</invoke>`` is always required.
_SALVAGE_INVOKE_RE = re.compile(
    r"(?:<(?:antml:)?|antml:)invoke\s+name\s*=\s*\"([^\"]+)\"\s*>?(.*?)</(?:antml:)?invoke\s*>",
    re.DOTALL | re.IGNORECASE,
)
_SALVAGE_PARAM_RE = re.compile(
    r"<(?:antml:)?parameter\s+name\s*=\s*\"([^\"]+)\"\s*>(.*?)</(?:antml:)?parameter\s*>",
    re.DOTALL | re.IGNORECASE,
)


def _coerce_salvaged_value(raw: str) -> Any:
    """Best-effort type recovery for a text-extracted parameter value.

    Structured ``tool_use`` blocks carry already-typed JSON (ints, bools,
    lists). Text-embedded parameters are always strings, so we try
    ``json.loads`` to mirror what the structured call would have contained
    (``"61"`` -> ``61``, ``"true"`` -> ``True``, ``'{"a": 1}'`` -> dict).
    Anything that isn't valid JSON (file paths, shell commands, prose) is
    kept as the trimmed string — identical to how the model would pass it.
    """
    import json

    s = raw.strip()
    if s == "":
        return ""
    try:
        return json.loads(s)
    except (ValueError, TypeError):
        return s


def salvage_tool_calls_from_text(text: str) -> Tuple[List[Dict[str, Any]], str]:
    """Recover bare ``<invoke>`` tool-call markup left in assistant text.

    Returns ``(calls, cleaned_text)`` where ``calls`` is a list of
    ``{"name": str, "arguments": {...}}`` dicts (empty when nothing is
    salvageable) and ``cleaned_text`` is ``text`` with every salvaged
    invoke block removed so the raw markup never reaches the user.

    Only *complete* blocks (with a closing ``</invoke>``) are salvaged;
    a truncated tail is left untouched so a half-streamed call is not
    executed with partial arguments.
    """
    if not text or "invoke" not in text.lower():
        return [], text

    calls: List[Dict[str, Any]] = []

    def _replace(match: "re.Match") -> str:
        name = (match.group(1) or "").strip()
        body = match.group(2) or ""
        if not name:
            # No tool name — leave the original markup in place.
            return match.group(0)
        args: Dict[str, Any] = {}
        for pname, pval in _SALVAGE_PARAM_RE.findall(body):
            key = (pname or "").strip()
            if key:
                args[key] = _coerce_salvaged_value(pval)
        calls.append({"name": name, "arguments": args})
        return ""

    cleaned = _SALVAGE_INVOKE_RE.sub(_replace, text)
    if not calls:
        return [], text
    return calls, cleaned.strip()


class AnthropicTransport(ProviderTransport):
    """Transport for api_mode='anthropic_messages'."""

    _STOP_REASON_MAP = {
        "end_turn": "stop", "tool_use": "tool_calls", "max_tokens": "length", "stop_sequence": "stop",
        "refusal": "content_filter", "model_context_window_exceeded": "length",
    }

    @property
    def api_mode(self) -> str:
        return "anthropic_messages"

    def convert_messages(self, messages: list[dict[str, Any]], **kwargs) -> Any:
        """Convert OpenAI messages to an Anthropic (system, messages) tuple; ``base_url`` and ``model`` pick the thinking-replay policy."""
        from agent.anthropic_message_convert import convert_messages_to_anthropic
        return convert_messages_to_anthropic(messages, base_url=kwargs.get("base_url"), model=kwargs.get("model"))

    def convert_tools(self, tools: list[dict[str, Any]]) -> Any:
        """Convert OpenAI tool schemas to Anthropic input_schema format."""
        from agent.anthropic_message_convert import convert_tools_to_anthropic
        return convert_tools_to_anthropic(tools)

    def build_kwargs(
        self, model: str, messages: list[dict[str, Any]], tools: Optional[list[dict[str, Any]]] = None, **params,
    ) -> dict[str, Any]:
        """Build Anthropic messages.create() kwargs (converts messages and tools internally)."""
        from agent.anthropic_adapter import build_anthropic_kwargs
        return build_anthropic_kwargs(
            model=model, messages=messages, tools=tools,
            **{key: params.get(key, default) for key, default in _BUILD_KWARG_DEFAULTS.items()},
        )

    def normalize_response(self, response: Any, **kwargs) -> NormalizedResponse:
        """Parse content blocks (text/thinking/tool_use), map stop_reason, collect reasoning_details."""
        import json
        from agent.anthropic_message_convert import _sanitize_replay_block, _to_plain_data
        strip_tool_prefix = kwargs.get("strip_tool_prefix", False)
        offered_tool_names = kwargs.get("tool_names") or ()
        text_parts, reasoning_parts, reasoning_details, tool_calls = [], [], [], []
        # Anthropic signs each thinking block against the blocks PRECEDING it; when thinking
        # interleaves with tool_use the parallel lists lose that order and replay -> HTTP 400.
        ordered_blocks = []
        for block in response.content:
            block_dict = _to_plain_data(block)
            # Sanitize at capture so output-only SDK fields never persist and replay (400).
            clean_block = _sanitize_replay_block(block_dict) if isinstance(block_dict, dict) else None
            if clean_block is not None:
                ordered_blocks.append(clean_block)
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type in _THINKING_TYPES:
                if block.type == "thinking":
                    reasoning_parts.append(block.thinking)
                detail = clean_block if clean_block is not None else block_dict  # raw only if sanitize dropped it
                if isinstance(detail, dict):
                    reasoning_details.append(detail)
            elif block.type == "tool_use":
                name = block.name
                if strip_tool_prefix and name.startswith(_MCP_PREFIX):
                    name = _unprefix_oauth_tool_name(name, offered_tool_names)
                tool_calls.append(ToolCall(id=block.id, name=name, arguments=json.dumps(block.input)))

        finish_reason = self.response_finish_reason(response)

        # Anthropic OAuth occasionally returns malformed antml invoke markup as
        # plain text instead of a structured tool_use block. Re-promote only
        # complete calls; never execute a truncated call with partial arguments.
        if not tool_calls and text_parts:
            salvaged, cleaned = salvage_tool_calls_from_text("\n".join(text_parts))
            if salvaged:
                tool_calls.extend(
                    ToolCall(id=None, name=call["name"], arguments=json.dumps(call.get("arguments", {})))
                    for call in salvaged
                )
                text_parts = [cleaned] if cleaned else []
                finish_reason = "tool_calls"

        provider_data = {"reasoning_details": reasoning_details} if reasoning_details else {}
        stop_details = _to_plain_data(getattr(response, "stop_details", None))
        if stop_details is not None:
            provider_data["stop_details"] = stop_details
        # Ordered channel only for the shape the parallel lists reconstruct wrongly.
        signed = any(b.get("type") in _THINKING_TYPES and (b.get("signature") or b.get("data")) for b in ordered_blocks)
        if signed and any(b.get("type") == "tool_use" for b in ordered_blocks):
            provider_data["anthropic_content_blocks"] = ordered_blocks
        return NormalizedResponse(
            content="\n".join(text_parts) if text_parts else None, tool_calls=tool_calls or None,
            finish_reason=finish_reason,
            reasoning="\n\n".join(reasoning_parts) if reasoning_parts else None, usage=None,
            provider_data=provider_data or None,
        )

    def response_finish_reason(self, response: Any) -> str:
        """``stop_reason`` mapped to the OpenAI vocabulary. Bedrock InvokeModel guardrail blocks keep
        ``stop_reason=end_turn`` and hand back the guardrail's canned text as an ordinary reply; they
        must surface as ``content_filter`` so the loop treats them as a refusal, not model output."""
        from agent.bedrock_adapter import anthropic_response_guardrail_intervened
        if anthropic_response_guardrail_intervened(response):
            return "content_filter"
        return self.map_finish_reason(response.stop_reason)

    def validate_response(self, response: Any) -> bool:
        """Structural check; empty content is legitimate for ``end_turn``/``refusal`` (retrying
        either would loop forever)."""
        content_blocks = getattr(response, "content", None)
        return isinstance(content_blocks, list) and (
            bool(content_blocks) or getattr(response, "stop_reason", None) in {"end_turn", "refusal"}
        )

    def extract_cache_stats(self, response: Any) -> Optional[dict[str, int]]:
        """Anthropic cache_read / cache_creation token counts."""
        usage = getattr(response, "usage", None)
        if usage is None:
            return None
        cached = getattr(usage, "cache_read_input_tokens", 0) or 0
        written = getattr(usage, "cache_creation_input_tokens", 0) or 0
        return {"cached_tokens": cached, "creation_tokens": written} if cached or written else None


from agent.transports import register_transport

register_transport("anthropic_messages", AnthropicTransport)
