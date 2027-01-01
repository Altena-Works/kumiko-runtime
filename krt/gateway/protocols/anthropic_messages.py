"""Anthropic Messages API adapter (`POST /v1/messages`, `POST /v1/messages/count_tokens`)."""
from __future__ import annotations

import json
import uuid
from typing import Any

from ..dialects.base import flatten_content_to_text, normalize_tool_call_arguments
from ..types import (
    CanonicalMessage,
    CanonicalRequest,
    CanonicalTool,
    ContentDelta,
    ContextLengthExceededError,
    FinishEvent,
    GatewayError,
    InvalidRequestError,
    PrefillComplete,
    ReasoningDelta,
    SamplingParams,
    StreamEvent,
    ToolCallArgsDelta,
    ToolCallEnd,
    ToolCallStart,
    ToolChoice,
    UsageTelemetry,
)
from .openai_chat import _parse_stop


def format_anthropic_error(err: GatewayError) -> tuple[int, dict[str, Any]]:
    if isinstance(err, ContextLengthExceededError):
        # Claude Code specifically matches "prompt is too long" in Anthropic 400 error JSON
        if err.prompt_tokens > 0 and err.max_seq > 0:
            msg = f"prompt is too long: {err.prompt_tokens} tokens > {err.max_seq} maximum"
        elif "prompt is too long" in err.message.lower():
            msg = err.message
        else:
            msg = f"prompt is too long: {err.message}"
        return 400, {"type": "error", "error": {"type": "invalid_request_error", "message": msg}}
    return err.status_code, {"type": "error", "error": {"type": err.error_type, "message": err.message}}


def _map_anthropic_thinking_to_effort(body: dict[str, Any]) -> str | None:
    thinking = body.get("thinking")
    output_cfg = body.get("output_config") if isinstance(body.get("output_config"), dict) else {}
    out_eff = output_cfg.get("effort")
    eff_map = {"low": "low", "medium": "medium", "high": "high", "max": "xhigh", "xhigh": "xhigh"}

    if isinstance(thinking, dict):
        ttype = str(thinking.get("type") or "").lower()
        if ttype == "disabled":
            return "low"
        if ttype == "adaptive":
            return eff_map.get(str(out_eff).lower()) if out_eff else None
        if ttype == "enabled":
            budget = thinking.get("budget_tokens")
            if isinstance(budget, (int, float)):
                b = int(budget)
                if b <= 2048:
                    return "low"
                if b <= 8192:
                    return "medium"
                if b <= 24576:
                    return "high"
                return "xhigh"
            return "high"
    if out_eff:
        return eff_map.get(str(out_eff).lower())
    return None


def _parse_anthropic_tool_choice(raw: Any) -> tuple[ToolChoice, bool]:
    """Returns `(ToolChoice, parallel_tool_calls)`."""
    if not isinstance(raw, dict):
        return ToolChoice(mode="auto"), True
    parallel = not bool(raw.get("disable_parallel_tool_use", False))
    ttype = str(raw.get("type") or "auto").lower()
    if ttype == "none":
        return ToolChoice(mode="none"), parallel
    if ttype == "any":
        return ToolChoice(mode="required"), parallel
    if ttype == "tool" and raw.get("name"):
        return ToolChoice(mode="function", name=str(raw["name"])), parallel
    return ToolChoice(mode="auto"), parallel


def _parse_anthropic_tools(raw_tools: Any) -> list[CanonicalTool] | None:
    if not isinstance(raw_tools, list) or not raw_tools:
        return None
    out: list[CanonicalTool] = []
    for t in raw_tools:
        if not isinstance(t, dict):
            continue
        name = t.get("name")
        if not name:
            continue
        schema = t.get("input_schema") if isinstance(t.get("input_schema"), dict) else {}
        out.append(
            CanonicalTool(
                name=str(name),
                description=str(t.get("description") or ""),
                parameters=schema,
            )
        )
    return out or None


def parse_anthropic_messages_request(
    body: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
) -> CanonicalRequest:
    raw_msgs = body.get("messages")
    if not isinstance(raw_msgs, list):
        raise InvalidRequestError("`messages` must be a list.")

    messages: list[CanonicalMessage] = []

    raw_system = body.get("system")
    if isinstance(raw_system, str) and raw_system.strip():
        messages.append(CanonicalMessage(role="system", content=raw_system))
    elif isinstance(raw_system, list):
        sys_parts: list[str] = []
        for blk in raw_system:
            if isinstance(blk, str) and blk.strip():
                sys_parts.append(blk)
            elif isinstance(blk, dict) and isinstance(blk.get("text"), str) and blk["text"].strip():
                sys_parts.append(blk["text"])
        if sys_parts:
            messages.append(CanonicalMessage(role="system", content="\n\n".join(sys_parts)))

    for m in raw_msgs:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "user")
        content = m.get("content", "")

        if role == "assistant":
            if isinstance(content, str):
                messages.append(CanonicalMessage(role="assistant", content=content))
            elif isinstance(content, list):
                thinking_parts: list[str] = []
                text_parts: list[str] = []
                tool_calls: list[dict[str, Any]] = []
                for blk in content:
                    if isinstance(blk, str):
                        text_parts.append(blk)
                        continue
                    if not isinstance(blk, dict):
                        continue
                    btype = str(blk.get("type") or "")
                    if btype == "thinking":
                        t = blk.get("thinking") or blk.get("text") or ""
                        if isinstance(t, str) and t:
                            thinking_parts.append(t)
                    elif btype == "text":
                        t = blk.get("text") or ""
                        if isinstance(t, str) and t:
                            text_parts.append(t)
                    elif btype == "tool_use":
                        cid = str(blk.get("id") or f"toolu_{uuid.uuid4().hex[:16]}")
                        fname = str(blk.get("name") or "")
                        args = normalize_tool_call_arguments(blk.get("input", {}))
                        tool_calls.append({"id": cid, "type": "function", "function": {"name": fname, "arguments": args}})
                messages.append(
                    CanonicalMessage(
                        role="assistant",
                        content="\n".join(text_parts),
                        tool_calls=tool_calls or None,
                        reasoning_content="\n".join(thinking_parts) or None,
                    )
                )
            else:
                messages.append(CanonicalMessage(role="assistant", content=str(content or "")))
        elif role == "user":
            if isinstance(content, str):
                messages.append(CanonicalMessage(role="user", content=content))
            elif isinstance(content, list):
                # Preserve exact ordering: tool_result blocks become `tool` messages; text blocks become `user` message(s)
                pending_user_parts: list[str] = []
                for blk in content:
                    if isinstance(blk, str):
                        pending_user_parts.append(blk)
                        continue
                    if not isinstance(blk, dict):
                        continue
                    btype = str(blk.get("type") or "")
                    if btype == "tool_result":
                        if pending_user_parts:
                            messages.append(CanonicalMessage(role="user", content="\n".join(pending_user_parts)))
                            pending_user_parts = []
                        tuid = str(blk.get("tool_use_id") or "")
                        res_txt = flatten_content_to_text(blk.get("content"))
                        if blk.get("is_error"):
                            res_txt = f"[Error] {res_txt}" if res_txt else "[Error]"
                        messages.append(CanonicalMessage(role="tool", content=res_txt, tool_call_id=tuid))
                    elif btype in ("text", "input_text"):
                        t = blk.get("text")
                        if isinstance(t, str):
                            pending_user_parts.append(t)
                if pending_user_parts:
                    messages.append(CanonicalMessage(role="user", content="\n".join(pending_user_parts)))
            else:
                messages.append(CanonicalMessage(role="user", content=str(content or "")))
        else:
            messages.append(CanonicalMessage(role=role, content=flatten_content_to_text(content)))

    tool_choice, parallel = _parse_anthropic_tool_choice(body.get("tool_choice"))
    max_tokens = int(body.get("max_tokens") or 4096)
    if max_tokens <= 0:
        raise InvalidRequestError("`max_tokens` must be positive.")

    sampling = SamplingParams(
        max_tokens=max_tokens,
        temperature=None if body.get("temperature") is None else float(body["temperature"]),
        top_p=None if body.get("top_p") is None else float(body["top_p"]),
        top_k=None if body.get("top_k") is None else int(body["top_k"]),
        min_p=float(body.get("min_p") or 0.0),
        seed=None if body.get("seed") is None else int(body["seed"]),
        stop=_parse_stop(body.get("stop_sequences")),
    )

    return CanonicalRequest(
        protocol="anthropic_messages",
        requested_model=str(body.get("model") or ""),
        session_key=headers.get("x-krt-session-id") if headers else None,
        messages=messages,
        tools=_parse_anthropic_tools(body.get("tools")),
        tool_choice=tool_choice,
        parallel_tool_calls=parallel,
        reasoning_effort=_map_anthropic_thinking_to_effort(body),
        sampling=sampling,
        stream=bool(body.get("stream", False)),
    )


def _map_anthropic_stop_reason(reason: str, has_tool_use: bool) -> str:
    if has_tool_use or reason == "tool_calls":
        return "tool_use"
    if reason == "length":
        return "max_tokens"
    if reason == "stop_sequence":
        return "stop_sequence"
    return "end_turn"


def render_anthropic_messages_response(events: list[StreamEvent], *, model_id: str) -> dict[str, Any]:
    thinking_parts: list[str] = []
    text_parts: list[str] = []
    tool_blocks: list[dict[str, Any]] = []
    finish_evt: FinishEvent | None = None

    for ev in events:
        if isinstance(ev, ReasoningDelta):
            thinking_parts.append(ev.text)
        elif isinstance(ev, ContentDelta):
            text_parts.append(ev.text)
        elif isinstance(ev, ToolCallEnd):
            tool_blocks.append({
                "type": "tool_use",
                "id": ev.call_id,
                "name": ev.name,
                "input": ev.arguments if isinstance(ev.arguments, dict) else {},
            })
        elif isinstance(ev, FinishEvent):
            finish_evt = ev

    content_blocks: list[dict[str, Any]] = []
    thinking_text = "".join(thinking_parts).strip()
    if thinking_text:
        content_blocks.append({"type": "thinking", "thinking": thinking_text})
    text_out = "".join(text_parts).strip()
    if text_out or not tool_blocks:
        content_blocks.append({"type": "text", "text": text_out})
    content_blocks.extend(tool_blocks)

    reason = finish_evt.reason if finish_evt is not None else "stop"
    stop_seq = finish_evt.stop_sequence if finish_evt is not None else None
    usage = finish_evt.usage if finish_evt is not None else UsageTelemetry(0, 0, 0)
    new_prompt = max(0, usage.prompt_tokens - usage.cached_tokens)

    return {
        "id": f"msg_{uuid.uuid4().hex[:20]}",
        "type": "message",
        "role": "assistant",
        "model": model_id,
        "content": content_blocks,
        "stop_reason": _map_anthropic_stop_reason(reason, bool(tool_blocks)),
        "stop_sequence": stop_seq,
        "usage": {
            "input_tokens": usage.prompt_tokens,
            "output_tokens": usage.completion_tokens,
            "cache_read_input_tokens": usage.cached_tokens,
            "cache_creation_input_tokens": new_prompt,
        },
    }


class AnthropicStreamFormatter:
    """Stateful live named-SSE formatter for `POST /v1/messages`."""

    def __init__(self, model_id: str, *, prompt_tokens: int = 0):
        self.model_id = model_id
        self.prompt_tokens = int(prompt_tokens)
        self.msg_id = f"msg_{uuid.uuid4().hex[:20]}"
        self._started = False
        self._block_index = -1
        self._open_block_kind: str | None = None  # thinking | text | tool_use
        self._saw_tool_use = False

    def _emit(self, event_name: str, payload: dict[str, Any]) -> bytes:
        return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")

    def _emit_message_start(self, prompt_tokens: int, cached_tokens: int) -> bytes:
        self._started = True
        new_prompt = max(0, prompt_tokens - cached_tokens)
        return self._emit(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": self.msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": self.model_id,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {
                        "input_tokens": prompt_tokens,
                        "output_tokens": 0,
                        "cache_read_input_tokens": cached_tokens,
                        "cache_creation_input_tokens": new_prompt,
                    },
                },
            },
        )

    def init_bytes(self) -> bytes:
        return self._emit("ping", {"type": "ping"})

    def keepalive_bytes(self) -> bytes:
        return self._emit("ping", {"type": "ping"})

    def _close_open_block(self) -> list[bytes]:
        if self._open_block_kind is None:
            return []
        self._open_block_kind = None
        return [self._emit("content_block_stop", {"type": "content_block_stop", "index": self._block_index})]

    def _ensure_started(self) -> list[bytes]:
        if self._started:
            return []
        return [self._emit_message_start(self.prompt_tokens, 0)]

    def format_event(self, ev: StreamEvent) -> list[bytes]:
        if isinstance(ev, PrefillComplete):
            if not self._started:
                return [self._emit_message_start(ev.prompt_tokens, ev.cached_tokens)]
            return []

        if isinstance(ev, ReasoningDelta):
            if not ev.text:
                return []
            out = self._ensure_started()
            if self._open_block_kind != "thinking":
                out.extend(self._close_open_block())
                self._block_index += 1
                self._open_block_kind = "thinking"
                out.append(
                    self._emit(
                        "content_block_start",
                        {"type": "content_block_start", "index": self._block_index, "content_block": {"type": "thinking", "thinking": ""}},
                    )
                )
            out.append(
                self._emit(
                    "content_block_delta",
                    {"type": "content_block_delta", "index": self._block_index, "delta": {"type": "thinking_delta", "thinking": ev.text}},
                )
            )
            return out

        if isinstance(ev, ContentDelta):
            if not ev.text:
                return []
            out = self._ensure_started()
            if self._open_block_kind != "text":
                out.extend(self._close_open_block())
                self._block_index += 1
                self._open_block_kind = "text"
                out.append(
                    self._emit(
                        "content_block_start",
                        {"type": "content_block_start", "index": self._block_index, "content_block": {"type": "text", "text": ""}},
                    )
                )
            out.append(
                self._emit(
                    "content_block_delta",
                    {"type": "content_block_delta", "index": self._block_index, "delta": {"type": "text_delta", "text": ev.text}},
                )
            )
            return out

        if isinstance(ev, ToolCallStart):
            self._saw_tool_use = True
            out = self._ensure_started()
            out.extend(self._close_open_block())
            self._block_index += 1
            self._open_block_kind = "tool_use"
            out.append(
                self._emit(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": self._block_index,
                        "content_block": {"type": "tool_use", "id": ev.call_id, "name": ev.name, "input": {}},
                    },
                )
            )
            return out

        if isinstance(ev, ToolCallArgsDelta):
            if not ev.json_chunk or self._open_block_kind != "tool_use":
                return []
            return [
                self._emit(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": self._block_index,
                        "delta": {"type": "input_json_delta", "partial_json": ev.json_chunk},
                    },
                )
            ]

        if isinstance(ev, ToolCallEnd):
            if self._open_block_kind == "tool_use":
                return self._close_open_block()
            return []

        if isinstance(ev, FinishEvent):
            out = self._ensure_started()
            out.extend(self._close_open_block())
            stop_reason = _map_anthropic_stop_reason(ev.reason, self._saw_tool_use)
            out.append(
                self._emit(
                    "message_delta",
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": stop_reason, "stop_sequence": ev.stop_sequence},
                        "usage": {"output_tokens": ev.usage.completion_tokens},
                    },
                )
            )
            out.append(self._emit("message_stop", {"type": "message_stop"}))
            return out

        return []
