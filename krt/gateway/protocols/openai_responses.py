"""OpenAI Responses API adapter (`POST /v1/responses`, `GET/DELETE /v1/responses/{id}`)."""
from __future__ import annotations

import copy
import json
import threading
import time
import uuid
from collections import OrderedDict
from typing import Any

from ..dialects.base import flatten_content_to_text, normalize_tool_call_arguments
from ..types import (
    CanonicalMessage,
    CanonicalRequest,
    CanonicalTool,
    ContentDelta,
    FinishEvent,
    InvalidRequestError,
    PrefillComplete,
    ReasoningDelta,
    ResponseFormat,
    SamplingParams,
    StreamEvent,
    ToolCallArgsDelta,
    ToolCallEnd,
    ToolCallStart,
    ToolChoice,
    UsageTelemetry,
)
from .openai_chat import _parse_stop, _parse_tool_choice, _parse_tools


class ResponseStore:
    """Thread-safe bounded LRU + TTL store supporting `previous_response_id` and GET/DELETE."""

    def __init__(self, max_size: int = 256, ttl_seconds: float = 86400.0):
        self.max_size = max(1, int(max_size))
        self.ttl_seconds = float(ttl_seconds)
        self._lock = threading.Lock()
        self._items: OrderedDict[str, tuple[float, dict[str, Any], list[CanonicalMessage]]] = OrderedDict()

    def _prune_locked(self, now: float) -> None:
        expired = [k for k, (ts, _, _) in self._items.items() if now - ts > self.ttl_seconds]
        for k in expired:
            self._items.pop(k, None)
        while len(self._items) > self.max_size:
            self._items.popitem(last=False)

    def put(self, response_id: str, response_obj: dict[str, Any], history: list[CanonicalMessage]) -> None:
        now = time.time()
        with self._lock:
            self._items[response_id] = (now, copy.deepcopy(response_obj), copy.deepcopy(history))
            self._items.move_to_end(response_id)
            self._prune_locked(now)

    def get(self, response_id: str) -> tuple[dict[str, Any], list[CanonicalMessage]] | None:
        now = time.time()
        with self._lock:
            self._prune_locked(now)
            rec = self._items.get(response_id)
            if rec is None:
                return None
            self._items.move_to_end(response_id)
            return copy.deepcopy(rec[1]), copy.deepcopy(rec[2])

    def delete(self, response_id: str) -> bool:
        with self._lock:
            return self._items.pop(response_id, None) is not None

    def clear(self) -> None:
        with self._lock:
            self._items.clear()


def _parse_responses_text_format(raw_text: Any) -> ResponseFormat | None:
    if not isinstance(raw_text, dict):
        return None
    fmt = raw_text.get("format")
    if not isinstance(fmt, dict):
        return None
    ftype = str(fmt.get("type") or "text").lower()
    if ftype == "json_object":
        return ResponseFormat(type="json_object")
    if ftype == "json_schema":
        schema = fmt.get("schema")
        if isinstance(schema, dict):
            return ResponseFormat(
                type="json_schema",
                json_schema={"name": fmt.get("name", "response"), "schema": schema},
            )
        if isinstance(fmt.get("json_schema"), dict):
            return ResponseFormat(type="json_schema", json_schema=fmt["json_schema"])
    return ResponseFormat(type="text")


def _extract_reasoning_text(item: dict[str, Any]) -> str:
    parts: list[str] = []
    for key in ("summary", "content"):
        val = item.get(key)
        if isinstance(val, str) and val:
            parts.append(val)
        elif isinstance(val, list):
            for sub in val:
                if isinstance(sub, str) and sub:
                    parts.append(sub)
                elif isinstance(sub, dict):
                    t = sub.get("text")
                    if isinstance(t, str) and t:
                        parts.append(t)
    return "\n".join(parts)


def parse_openai_responses_request(
    body: dict[str, Any],
    *,
    response_store: ResponseStore | None = None,
    headers: dict[str, str] | None = None,
) -> CanonicalRequest:
    messages: list[CanonicalMessage] = []
    prev_id = body.get("previous_response_id")
    if prev_id:
        if response_store is None:
            raise InvalidRequestError(f"previous_response_id `{prev_id}` is not supported without a ResponseStore.")
        found = response_store.get(str(prev_id))
        if found is None:
            raise InvalidRequestError(f"Unknown or expired previous_response_id: `{prev_id}`.")
        _, prior_history = found
        messages.extend(prior_history)

    instructions = body.get("instructions")
    if isinstance(instructions, str) and instructions.strip():
        if not messages or messages[0].role not in ("system", "developer"):
            messages.insert(0, CanonicalMessage(role="developer", content=instructions))
        else:
            # Avoid duplicating identical instructions on chained turns
            if instructions.strip() not in flatten_content_to_text(messages[0].content):
                messages.insert(0, CanonicalMessage(role="developer", content=instructions))

    raw_input = body.get("input")
    if raw_input is None:
        raw_input = ""

    if isinstance(raw_input, str):
        messages.append(CanonicalMessage(role="user", content=raw_input))
    elif isinstance(raw_input, list):
        for item in raw_input:
            if isinstance(item, str):
                messages.append(CanonicalMessage(role="user", content=item))
                continue
            if not isinstance(item, dict):
                continue
            itype = str(item.get("type") or "")
            if itype == "function_call":
                cid = str(item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:12]}")
                fname = str(item.get("name") or "")
                args = normalize_tool_call_arguments(item.get("arguments", {}))
                tc_obj = {"id": cid, "type": "function", "function": {"name": fname, "arguments": args}}
                if messages and messages[-1].role == "assistant":
                    messages[-1].tool_calls = list(messages[-1].tool_calls or []) + [tc_obj]
                else:
                    messages.append(CanonicalMessage(role="assistant", content="", tool_calls=[tc_obj]))
            elif itype == "function_call_output":
                cid = str(item.get("call_id") or "")
                out_val = item.get("output")
                out_txt = out_val if isinstance(out_val, str) else json.dumps(out_val, ensure_ascii=False)
                messages.append(CanonicalMessage(role="tool", content=out_txt, tool_call_id=cid))
            elif itype == "reasoning":
                rtxt = _extract_reasoning_text(item)
                if rtxt:
                    if messages and messages[-1].role == "assistant" and not messages[-1].content and not messages[-1].tool_calls:
                        prev_r = messages[-1].reasoning_content or ""
                        messages[-1].reasoning_content = (prev_r + "\n" + rtxt).strip()
                    else:
                        messages.append(CanonicalMessage(role="assistant", content="", reasoning_content=rtxt))
            else:
                # Standard message item (`type: "message"` or bare `{role, content}`)
                role = str(item.get("role") or "user")
                content = item.get("content", "")
                if isinstance(content, list):
                    # Convert Responses parts (`input_text`/`output_text`) to clean text if no media
                    content = flatten_content_to_text(content)
                if role == "assistant" and messages and messages[-1].role == "assistant" and not messages[-1].content and not messages[-1].tool_calls:
                    messages[-1].content = content
                else:
                    messages.append(CanonicalMessage(role=role, content=content))
    else:
        raise InvalidRequestError("`input` must be a string or list of response input items.")

    reasoning_obj = body.get("reasoning") if isinstance(body.get("reasoning"), dict) else {}
    raw_eff = reasoning_obj.get("effort") or body.get("reasoning_effort")

    req_max = body.get("max_output_tokens")
    if req_max is None:
        req_max = body.get("max_tokens")
    max_tokens = int(req_max) if req_max is not None else 4096
    if max_tokens <= 0:
        raise InvalidRequestError("`max_output_tokens` must be positive.")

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
    )

    session_key = str(prev_id) if prev_id else (headers.get("x-krt-session-id") if headers else None)

    return CanonicalRequest(
        protocol="openai_responses",
        requested_model=str(body.get("model") or ""),
        session_key=session_key,
        messages=messages,
        tools=_parse_tools(body.get("tools")),
        tool_choice=_parse_tool_choice(body.get("tool_choice")),
        parallel_tool_calls=bool(body.get("parallel_tool_calls", True)),
        response_format=_parse_responses_text_format(body.get("text")),
        reasoning_effort=str(raw_eff) if raw_eff else None,
        sampling=sampling,
        stream=bool(body.get("stream", False)),
        metadata={
            "store": bool(body.get("store", True)),
            "previous_response_id": str(prev_id) if prev_id else None,
            "instructions": instructions if isinstance(instructions, str) else None,
        },
    )


def _responses_usage(usage: UsageTelemetry) -> dict[str, Any]:
    return {
        "input_tokens": usage.prompt_tokens,
        "output_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
        "input_tokens_details": {"cached_tokens": usage.cached_tokens},
        "output_tokens_details": {"reasoning_tokens": usage.reasoning_tokens},
    }


def _build_assistant_turn_message(
    reasoning_text: str | None,
    content_text: str,
    tool_calls: list[dict[str, Any]],
) -> CanonicalMessage:
    tcs_norm = [
        {
            "id": tc["call_id"],
            "type": "function",
            "function": {"name": tc["name"], "arguments": normalize_tool_call_arguments(tc["arguments"])},
        }
        for tc in tool_calls
    ]
    return CanonicalMessage(
        role="assistant",
        content=content_text,
        tool_calls=tcs_norm or None,
        reasoning_content=reasoning_text or None,
    )


def render_openai_responses_response(
    events: list[StreamEvent],
    *,
    req: CanonicalRequest,
    model_id: str,
    response_store: ResponseStore | None = None,
) -> dict[str, Any]:
    resp_id = f"resp_{uuid.uuid4().hex[:20]}"
    created_at = int(time.time())

    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    finish_evt: FinishEvent | None = None

    for ev in events:
        if isinstance(ev, ReasoningDelta):
            reasoning_parts.append(ev.text)
        elif isinstance(ev, ContentDelta):
            content_parts.append(ev.text)
        elif isinstance(ev, ToolCallEnd):
            tool_calls.append({
                "id": f"fc_{uuid.uuid4().hex[:16]}",
                "type": "function_call",
                "status": "completed",
                "call_id": ev.call_id,
                "name": ev.name,
                "arguments": ev.arguments_json,
            })
        elif isinstance(ev, FinishEvent):
            finish_evt = ev

    reasoning_text = "".join(reasoning_parts).strip()
    content_text = "".join(content_parts).strip()
    reason = finish_evt.reason if finish_evt is not None else "stop"
    usage = finish_evt.usage if finish_evt is not None else UsageTelemetry(0, 0, 0)
    status = "incomplete" if reason == "length" else "completed"

    output_items: list[dict[str, Any]] = []
    if reasoning_text:
        output_items.append({
            "id": f"rs_{uuid.uuid4().hex[:16]}",
            "type": "reasoning",
            "status": "completed",
            "summary": [{"type": "summary_text", "text": reasoning_text}],
        })
    if content_text or not tool_calls:
        output_items.append({
            "id": f"msg_{uuid.uuid4().hex[:16]}",
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": content_text, "annotations": []}],
        })
    output_items.extend(tool_calls)

    resp_obj: dict[str, Any] = {
        "id": resp_id,
        "object": "response",
        "created_at": created_at,
        "status": status,
        "model": model_id,
        "output": output_items,
        "output_text": content_text,
        "usage": _responses_usage(usage),
        "previous_response_id": req.metadata.get("previous_response_id"),
    }
    if status == "incomplete":
        resp_obj["incomplete_details"] = {"reason": "max_output_tokens"}

    if response_store is not None and req.metadata.get("store", True):
        new_history = list(req.messages) + [_build_assistant_turn_message(reasoning_text or None, content_text, tool_calls)]
        response_store.put(resp_id, resp_obj, new_history)

    return resp_obj


class OpenAIResponsesStreamFormatter:
    """Stateful live named-SSE formatter for `POST /v1/responses`."""

    def __init__(
        self,
        *,
        req: CanonicalRequest,
        model_id: str,
        response_store: ResponseStore | None = None,
    ):
        self.req = req
        self.model_id = model_id
        self.response_store = response_store
        self.resp_id = f"resp_{uuid.uuid4().hex[:20]}"
        self.created_at = int(time.time())
        self._seq = 0
        self._output_index = -1

        self._rs_item_id: str | None = None
        self._rs_output_index: int | None = None
        self._rs_parts: list[str] = []

        self._msg_item_id: str | None = None
        self._msg_output_index: int | None = None
        self._msg_parts: list[str] = []

        self._fc_active: dict[int, dict[str, Any]] = {}
        self._completed_items: list[dict[str, Any]] = []
        self._completed_tool_calls: list[dict[str, Any]] = []

    def _emit(self, event_name: str, payload: dict[str, Any]) -> bytes:
        data = dict(payload)
        data["type"] = event_name
        data["sequence_number"] = self._seq
        self._seq += 1
        return f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")

    def _base_response(self, status: str, output: list[dict[str, Any]] | None = None, usage: dict[str, Any] | None = None) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": self.resp_id,
            "object": "response",
            "created_at": self.created_at,
            "status": status,
            "model": self.model_id,
            "output": output if output is not None else [],
            "output_text": "".join(self._msg_parts),
            "previous_response_id": self.req.metadata.get("previous_response_id"),
        }
        if usage is not None:
            d["usage"] = usage
        return d

    def init_bytes(self) -> bytes:
        return (
            self._emit("response.created", {"response": self._base_response("in_progress")})
            + self._emit("response.in_progress", {"response": self._base_response("in_progress")})
        )

    def keepalive_bytes(self) -> bytes:
        return b": keepalive\n\n"

    def _close_reasoning_if_open(self) -> list[bytes]:
        if self._rs_item_id is None or self._rs_output_index is None:
            return []
        full_rs = "".join(self._rs_parts)
        item = {
            "id": self._rs_item_id,
            "type": "reasoning",
            "status": "completed",
            "summary": [{"type": "summary_text", "text": full_rs}],
        }
        idx = self._rs_output_index
        self._completed_items.append(item)
        self._rs_item_id = None
        self._rs_output_index = None
        return [
            self._emit("response.reasoning_summary_text.done", {"item_id": item["id"], "output_index": idx, "summary_index": 0, "text": full_rs}),
            self._emit("response.reasoning_summary_part.done", {"item_id": item["id"], "output_index": idx, "summary_index": 0, "part": {"type": "summary_text", "text": full_rs}}),
            self._emit("response.output_item.done", {"output_index": idx, "item": item}),
        ]

    def _close_message_if_open(self) -> list[bytes]:
        if self._msg_item_id is None or self._msg_output_index is None:
            return []
        full_txt = "".join(self._msg_parts)
        item = {
            "id": self._msg_item_id,
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": full_txt, "annotations": []}],
        }
        idx = self._msg_output_index
        self._completed_items.append(item)
        self._msg_item_id = None
        self._msg_output_index = None
        return [
            self._emit("response.output_text.done", {"item_id": item["id"], "output_index": idx, "content_index": 0, "text": full_txt}),
            self._emit("response.content_part.done", {"item_id": item["id"], "output_index": idx, "content_index": 0, "part": {"type": "output_text", "text": full_txt, "annotations": []}}),
            self._emit("response.output_item.done", {"output_index": idx, "item": item}),
        ]

    def format_event(self, ev: StreamEvent) -> list[bytes]:
        if isinstance(ev, PrefillComplete):
            return []

        if isinstance(ev, ReasoningDelta):
            if not ev.text:
                return []
            out: list[bytes] = []
            if self._rs_item_id is None:
                self._output_index += 1
                self._rs_output_index = self._output_index
                self._rs_item_id = f"rs_{uuid.uuid4().hex[:16]}"
                out.append(
                    self._emit(
                        "response.output_item.added",
                        {
                            "output_index": self._rs_output_index,
                            "item": {"id": self._rs_item_id, "type": "reasoning", "status": "in_progress", "summary": []},
                        },
                    )
                )
                out.append(
                    self._emit(
                        "response.reasoning_summary_part.added",
                        {
                            "item_id": self._rs_item_id,
                            "output_index": self._rs_output_index,
                            "summary_index": 0,
                            "part": {"type": "summary_text", "text": ""},
                        },
                    )
                )
            self._rs_parts.append(ev.text)
            out.append(
                self._emit(
                    "response.reasoning_summary_text.delta",
                    {
                        "item_id": self._rs_item_id,
                        "output_index": self._rs_output_index,
                        "summary_index": 0,
                        "delta": ev.text,
                    },
                )
            )
            return out

        if isinstance(ev, ContentDelta):
            if not ev.text:
                return []
            out = self._close_reasoning_if_open()
            if self._msg_item_id is None:
                self._output_index += 1
                self._msg_output_index = self._output_index
                self._msg_item_id = f"msg_{uuid.uuid4().hex[:16]}"
                out.append(
                    self._emit(
                        "response.output_item.added",
                        {
                            "output_index": self._msg_output_index,
                            "item": {"id": self._msg_item_id, "type": "message", "status": "in_progress", "role": "assistant", "content": []},
                        },
                    )
                )
                out.append(
                    self._emit(
                        "response.content_part.added",
                        {
                            "item_id": self._msg_item_id,
                            "output_index": self._msg_output_index,
                            "content_index": 0,
                            "part": {"type": "output_text", "text": "", "annotations": []},
                        },
                    )
                )
            self._msg_parts.append(ev.text)
            out.append(
                self._emit(
                    "response.output_text.delta",
                    {
                        "item_id": self._msg_item_id,
                        "output_index": self._msg_output_index,
                        "content_index": 0,
                        "delta": ev.text,
                    },
                )
            )
            return out

        if isinstance(ev, ToolCallStart):
            out = self._close_reasoning_if_open() + self._close_message_if_open()
            self._output_index += 1
            fc_id = f"fc_{uuid.uuid4().hex[:16]}"
            rec = {
                "item_id": fc_id,
                "output_index": self._output_index,
                "call_id": ev.call_id,
                "name": ev.name,
                "args": [],
            }
            self._fc_active[ev.index] = rec
            out.append(
                self._emit(
                    "response.output_item.added",
                    {
                        "output_index": rec["output_index"],
                        "item": {
                            "id": fc_id,
                            "type": "function_call",
                            "status": "in_progress",
                            "call_id": ev.call_id,
                            "name": ev.name,
                            "arguments": "",
                        },
                    },
                )
            )
            return out

        if isinstance(ev, ToolCallArgsDelta):
            rec = self._fc_active.get(ev.index)
            if rec is None or not ev.json_chunk:
                return []
            rec["args"].append(ev.json_chunk)
            return [
                self._emit(
                    "response.function_call_arguments.delta",
                    {
                        "item_id": rec["item_id"],
                        "output_index": rec["output_index"],
                        "delta": ev.json_chunk,
                    },
                )
            ]

        if isinstance(ev, ToolCallEnd):
            rec = self._fc_active.pop(ev.index, None)
            if rec is None:
                return []
            item = {
                "id": rec["item_id"],
                "type": "function_call",
                "status": "completed",
                "call_id": ev.call_id,
                "name": ev.name,
                "arguments": ev.arguments_json,
            }
            self._completed_items.append(item)
            self._completed_tool_calls.append(item)
            return [
                self._emit(
                    "response.function_call_arguments.done",
                    {
                        "item_id": rec["item_id"],
                        "output_index": rec["output_index"],
                        "arguments": ev.arguments_json,
                    },
                ),
                self._emit(
                    "response.output_item.done",
                    {"output_index": rec["output_index"], "item": item},
                ),
            ]

        if isinstance(ev, FinishEvent):
            out = self._close_reasoning_if_open() + self._close_message_if_open()
            status = "incomplete" if ev.reason == "length" else "completed"
            usage_d = _responses_usage(ev.usage)
            final_resp = self._base_response(status, output=list(self._completed_items), usage=usage_d)
            if status == "incomplete":
                final_resp["incomplete_details"] = {"reason": "max_output_tokens"}
            if self.response_store is not None and self.req.metadata.get("store", True):
                rs_text = "".join(self._rs_parts).strip() or None
                msg_text = "".join(self._msg_parts).strip()
                new_history = list(self.req.messages) + [
                    _build_assistant_turn_message(rs_text, msg_text, self._completed_tool_calls)
                ]
                self.response_store.put(self.resp_id, final_resp, new_history)
            evt_name = "response.incomplete" if status == "incomplete" else "response.completed"
            out.append(self._emit(evt_name, {"response": final_resp}))
            return out

        return []
