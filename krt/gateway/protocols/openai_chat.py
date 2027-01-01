"""OpenAI Chat Completions protocol adapter (`POST /v1/chat/completions`)."""
from __future__ import annotations

import json
import time
import uuid
from typing import Any

from ..types import (
    CanonicalMessage,
    CanonicalRequest,
    CanonicalTool,
    ContentDelta,
    FinishEvent,
    GatewayError,
    InvalidRequestError,
    PrefillComplete,
    ReasoningDelta,
    ResponseFormat,
    SamplingParams,
    StreamEvent,
    TokenLogprob,
    ToolCallArgsDelta,
    ToolCallEnd,
    ToolCallStart,
    ToolChoice,
    UsageTelemetry,
)


def format_openai_error(err: GatewayError) -> tuple[int, dict[str, Any]]:
    body: dict[str, Any] = {
        "error": {
            "message": err.message,
            "type": err.error_type,
        }
    }
    if err.error_code:
        body["error"]["code"] = err.error_code
    return err.status_code, body


def _parse_stop(raw_stop: Any) -> list[str]:
    if isinstance(raw_stop, str):
        return [raw_stop] if raw_stop else []
    if isinstance(raw_stop, list):
        return [str(s) for s in raw_stop if isinstance(s, str) and s]
    return []


def _parse_tool_choice(raw: Any) -> ToolChoice:
    if raw is None or raw == "auto":
        return ToolChoice(mode="auto")
    if isinstance(raw, str):
        low = raw.lower()
        if low == "none":
            return ToolChoice(mode="none")
        if low == "required":
            return ToolChoice(mode="required")
        return ToolChoice(mode="auto")
    if isinstance(raw, dict):
        t = str(raw.get("type") or "").lower()
        if t == "none":
            return ToolChoice(mode="none")
        if t in ("required", "any"):
            return ToolChoice(mode="required")
        if t == "function":
            fn = raw.get("function") if isinstance(raw.get("function"), dict) else raw
            name = fn.get("name")
            if name:
                return ToolChoice(mode="function", name=str(name))
    return ToolChoice(mode="auto")


def _parse_response_format(raw: Any) -> ResponseFormat | None:
    if not isinstance(raw, dict):
        return None
    rf_type = str(raw.get("type") or "text").lower()
    if rf_type == "json_object":
        return ResponseFormat(type="json_object")
    if rf_type == "json_schema":
        js = raw.get("json_schema")
        if isinstance(js, dict):
            return ResponseFormat(type="json_schema", json_schema=js)
        # Responses-style flat schema fallback
        if isinstance(raw.get("schema"), dict):
            return ResponseFormat(type="json_schema", json_schema={"name": raw.get("name", "output"), "schema": raw["schema"]})
    return ResponseFormat(type="text")


def _parse_tools(raw_tools: Any) -> list[CanonicalTool] | None:
    if not isinstance(raw_tools, list) or not raw_tools:
        return None
    out: list[CanonicalTool] = []
    for t in raw_tools:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "namespace":
            out.append(CanonicalTool(name=str(t.get("name") or ""), description=str(t.get("description") or ""), raw=t))
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        name = fn.get("name")
        if not name:
            continue
        out.append(
            CanonicalTool(
                name=str(name),
                description=str(fn.get("description") or ""),
                parameters=fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {},
                raw=t,
            )
        )
    return out or None


def parse_openai_chat_request(
    body: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    default_reasoning_format: str = "reasoning_content",
) -> CanonicalRequest:
    raw_msgs = body.get("messages")
    if not isinstance(raw_msgs, list):
        raise InvalidRequestError("`messages` must be a list of chat message objects.")

    messages: list[CanonicalMessage] = []
    for m in raw_msgs:
        if not isinstance(m, dict):
            continue
        known = {"role", "content", "name", "tool_call_id", "tool_calls", "reasoning_content", "reasoning"}
        extra = {k: v for k, v in m.items() if k not in known}
        messages.append(
            CanonicalMessage(
                role=str(m.get("role") or "user"),
                content=m.get("content", ""),
                name=m.get("name"),
                tool_call_id=m.get("tool_call_id"),
                tool_calls=m.get("tool_calls"),
                reasoning_content=m.get("reasoning_content") or m.get("reasoning"),
                extra=extra,
            )
        )

    raw_eff = body.get("reasoning_effort")
    if not raw_eff and isinstance(body.get("reasoning"), dict):
        raw_eff = body["reasoning"].get("effort")
    if not raw_eff and isinstance(body.get("chat_template_kwargs"), dict):
        raw_eff = body["chat_template_kwargs"].get("reasoning_effort")

    stream_opts = body.get("stream_options") if isinstance(body.get("stream_options"), dict) else {}
    include_usage = bool(stream_opts.get("include_usage", True))

    req_max = body.get("max_completion_tokens")
    if req_max is None:
        req_max = body.get("max_tokens")
    max_tokens = int(req_max) if req_max is not None else 4096
    if max_tokens <= 0:
        raise InvalidRequestError("`max_tokens` must be positive.")

    raw_lp = body.get("logprobs")
    want_lp = bool(raw_lp)
    top_lp = int(body.get("top_logprobs") or (1 if want_lp else 0))

    sampling = SamplingParams(
        max_tokens=max_tokens,
        temperature=None if body.get("temperature") is None else float(body["temperature"]),
        top_p=None if body.get("top_p") is None else float(body["top_p"]),
        top_k=None if body.get("top_k") is None else int(body["top_k"]),
        min_p=float(body.get("min_p") or 0.0),
        seed=None if body.get("seed") is None else int(body["seed"]),
        stop=_parse_stop(body.get("stop")),
        presence_penalty=float(body.get("presence_penalty") or 0.0),
        frequency_penalty=float(body.get("frequency_penalty") or 0.0),
        repetition_penalty=float(body.get("repetition_penalty") if body.get("repetition_penalty") is not None else 1.0),
        logprobs=want_lp,
        top_logprobs=top_lp,
    )

    session_key = None
    if headers:
        session_key = headers.get("x-krt-session-id")

    return CanonicalRequest(
        protocol="openai_chat",
        requested_model=str(body.get("model") or ""),
        session_key=session_key,
        messages=messages,
        tools=_parse_tools(body.get("tools")),
        tool_choice=_parse_tool_choice(body.get("tool_choice")),
        parallel_tool_calls=bool(body.get("parallel_tool_calls", True)),
        response_format=_parse_response_format(body.get("response_format")),
        reasoning_effort=str(raw_eff) if raw_eff else None,
        chat_template_kwargs=dict(body.get("chat_template_kwargs") or {})
        if isinstance(body.get("chat_template_kwargs"), dict)
        else {},
        sampling=sampling,
        stream=bool(body.get("stream", False)),
        include_usage=include_usage,
        reasoning_format=str(body.get("reasoning_format") or default_reasoning_format),
    )


def _format_usage_dict(usage: UsageTelemetry) -> dict[str, Any]:
    d: dict[str, Any] = {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
        "prompt_tokens_details": {"cached_tokens": usage.cached_tokens},
        "completion_tokens_details": {"reasoning_tokens": usage.reasoning_tokens},
        "prefix_cached_tokens": usage.cached_tokens,
        "prefill_tok_s": round(usage.prefill_tok_s, 1),
        "decode_tok_s": round(usage.decode_tok_s, 2),
        "spec_steps": usage.spec_steps,
        "spec_accepted": usage.spec_accepted,
        "memory_mode": usage.memory_mode,
        "latency_s": round(usage.latency_s, 3),
    }
    if usage.noesis_halo is not None:
        d["noesis_halo"] = usage.noesis_halo
    return d


def _map_openai_finish_reason(reason: str, has_tool_calls: bool) -> str:
    if has_tool_calls or reason == "tool_calls":
        return "tool_calls"
    if reason == "length":
        return "length"
    return "stop"


def render_openai_chat_response(
    events: list[StreamEvent],
    *,
    model_id: str,
    reasoning_format: str = "reasoning_content",
    want_logprobs: bool = False,
) -> dict[str, Any]:
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    lp_entries: list[dict[str, Any]] = []
    finish_evt: FinishEvent | None = None

    for ev in events:
        if isinstance(ev, ReasoningDelta):
            reasoning_parts.append(ev.text)
        elif isinstance(ev, ContentDelta):
            content_parts.append(ev.text)
            if want_logprobs and ev.logprob is not None:
                lp_entries.append(ev.logprob.to_openai_dict())
        elif isinstance(ev, ToolCallEnd):
            tool_calls.append({
                "id": ev.call_id,
                "type": "function",
                "function": {"name": ev.name, "arguments": ev.arguments_json},
            })
        elif isinstance(ev, FinishEvent):
            finish_evt = ev

    reasoning_text = "".join(reasoning_parts).strip() or None
    content_text = "".join(content_parts).strip()

    if reasoning_text and reasoning_format == "think_tag":
        prefix = f"<think>\n{reasoning_text}\n</think>\n"
        content_text = prefix + content_text

    msg_out: dict[str, Any] = {
        "role": "assistant",
        "content": content_text if content_text else (None if tool_calls else ""),
    }
    if reasoning_text:
        if reasoning_format == "reasoning_content":
            msg_out["reasoning_content"] = reasoning_text
        elif reasoning_format == "reasoning":
            msg_out["reasoning"] = reasoning_text
        elif reasoning_format == "both":
            msg_out["reasoning_content"] = reasoning_text
            msg_out["reasoning"] = reasoning_text

    if tool_calls:
        msg_out["tool_calls"] = tool_calls

    reason = finish_evt.reason if finish_evt is not None else "stop"
    usage = finish_evt.usage if finish_evt is not None else UsageTelemetry(0, 0, 0)

    choice: dict[str, Any] = {
        "index": 0,
        "message": msg_out,
        "finish_reason": _map_openai_finish_reason(reason, bool(tool_calls)),
    }
    if want_logprobs:
        choice["logprobs"] = {"content": lp_entries}

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_id,
        "choices": [choice],
        "usage": _format_usage_dict(usage),
    }


class OpenAIChatStreamFormatter:
    """Stateful live SSE formatter for `POST /v1/chat/completions`."""

    def __init__(
        self,
        model_id: str,
        *,
        reasoning_format: str = "reasoning_content",
        include_usage: bool = True,
        want_logprobs: bool = False,
    ):
        self.model_id = model_id
        self.reasoning_format = reasoning_format
        self.include_usage = include_usage
        self.want_logprobs = want_logprobs
        self.cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        self.created = int(time.time())
        self._in_think_tag = False
        self._saw_tool_calls = False

    def _sse(self, obj: dict[str, Any]) -> bytes:
        return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")

    def _chunk(
        self,
        delta: dict[str, Any],
        finish_reason: str | None = None,
        *,
        logprob: TokenLogprob | None = None,
    ) -> bytes:
        choice: dict[str, Any] = {"index": 0, "delta": delta, "finish_reason": finish_reason}
        if self.want_logprobs and logprob is not None:
            choice["logprobs"] = {"content": [logprob.to_openai_dict()]}
        return self._sse({
            "id": self.cid,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model_id,
            "choices": [choice],
        })

    def init_bytes(self) -> bytes:
        return self._chunk({"role": "assistant"})

    def keepalive_bytes(self) -> bytes:
        return b": keepalive\n\n" + self._chunk({})

    def _close_think_tag_if_open(self) -> list[bytes]:
        if self._in_think_tag:
            self._in_think_tag = False
            return [self._chunk({"content": "\n</think>\n"})]
        return []

    def format_event(self, ev: StreamEvent) -> list[bytes]:
        if isinstance(ev, PrefillComplete):
            return []
        if isinstance(ev, ReasoningDelta):
            if not ev.text or self.reasoning_format == "hidden":
                return []
            if self.reasoning_format == "think_tag":
                out: list[bytes] = []
                if not self._in_think_tag:
                    self._in_think_tag = True
                    out.append(self._chunk({"content": "<think>\n"}))
                out.append(self._chunk({"content": ev.text}))
                return out
            if self.reasoning_format == "reasoning":
                return [self._chunk({"reasoning": ev.text})]
            if self.reasoning_format == "both":
                return [self._chunk({"reasoning_content": ev.text, "reasoning": ev.text})]
            return [self._chunk({"reasoning_content": ev.text})]

        if isinstance(ev, ContentDelta):
            if not ev.text:
                return []
            out = self._close_think_tag_if_open()
            out.append(self._chunk({"content": ev.text}, logprob=ev.logprob))
            return out

        if isinstance(ev, ToolCallStart):
            self._saw_tool_calls = True
            out = self._close_think_tag_if_open()
            out.append(
                self._chunk({
                    "tool_calls": [
                        {
                            "index": ev.index,
                            "id": ev.call_id,
                            "type": "function",
                            "function": {"name": ev.name, "arguments": ""},
                        }
                    ]
                })
            )
            return out

        if isinstance(ev, ToolCallArgsDelta):
            if not ev.json_chunk:
                return []
            return [
                self._chunk({
                    "tool_calls": [
                        {
                            "index": ev.index,
                            "function": {"arguments": ev.json_chunk},
                        }
                    ]
                })
            ]

        if isinstance(ev, ToolCallEnd):
            return []

        if isinstance(ev, FinishEvent):
            out = self._close_think_tag_if_open()
            fr = _map_openai_finish_reason(ev.reason, self._saw_tool_calls)
            out.append(self._chunk({}, finish_reason=fr))
            if self.include_usage:
                out.append(
                    self._sse({
                        "id": self.cid,
                        "object": "chat.completion.chunk",
                        "created": self.created,
                        "model": self.model_id,
                        "choices": [],
                        "usage": _format_usage_dict(ev.usage),
                    })
                )
            out.append(b"data: [DONE]\n\n")
            return out

        return []
