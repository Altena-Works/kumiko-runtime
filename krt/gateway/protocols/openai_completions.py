"""Legacy OpenAI Completions adapter (`POST /v1/completions`) for `lm-eval-harness` & FIM."""
from __future__ import annotations

import json
import time
import uuid
from typing import Any

from ..types import (
    CanonicalRequest,
    ContentDelta,
    FinishEvent,
    InvalidRequestError,
    PrefillComplete,
    SamplingParams,
    StreamEvent,
    TokenLogprob,
    UsageTelemetry,
)
from .openai_chat import _format_usage_dict, _parse_stop


def parse_openai_completions_request(
    body: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
) -> CanonicalRequest:
    raw_prompt = body.get("prompt")
    if raw_prompt is None:
        raw_prompt = ""
    if isinstance(raw_prompt, list):
        if not raw_prompt:
            raw_prompt = ""
        elif all(isinstance(x, int) for x in raw_prompt):
            raw_prompt = [int(x) for x in raw_prompt]
        elif len(raw_prompt) == 1 and isinstance(raw_prompt[0], str):
            raw_prompt = raw_prompt[0]
        else:
            raise InvalidRequestError("Batch prompts in `/v1/completions` are not yet supported; pass a single string or token-ID list.")
    elif not isinstance(raw_prompt, str):
        raise InvalidRequestError("`prompt` must be a string or list of token IDs.")

    max_tokens = int(body.get("max_tokens") if body.get("max_tokens") is not None else 256)
    if max_tokens < 0:
        raise InvalidRequestError("`max_tokens` must be >= 0.")

    raw_lp = body.get("logprobs")
    want_lp = raw_lp is not None and raw_lp is not False and int(raw_lp) > 0
    top_lp = int(raw_lp) if want_lp else 0

    sampling = SamplingParams(
        max_tokens=max(1, max_tokens),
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

    return CanonicalRequest(
        protocol="openai_completions",
        requested_model=str(body.get("model") or ""),
        session_key=headers.get("x-krt-session-id") if headers else None,
        raw_prompt=raw_prompt,
        echo=bool(body.get("echo", False)),
        sampling=sampling,
        stream=bool(body.get("stream", False)),
        include_usage=bool((body.get("stream_options") or {}).get("include_usage", True))
        if isinstance(body.get("stream_options"), dict)
        else True,
        metadata={"requested_max_tokens": max_tokens},
    )


def _build_legacy_logprobs(lp_entries: list[TokenLogprob], offset_base: int = 0) -> dict[str, Any]:
    tokens: list[str] = []
    token_logprobs: list[float] = []
    top_logprobs: list[dict[str, float]] = []
    text_offset: list[int] = []
    pos = offset_base
    for e in lp_entries:
        tokens.append(e.token)
        token_logprobs.append(e.logprob)
        top_map = {item["token"]: item["logprob"] for item in e.top_logprobs} if e.top_logprobs else {e.token: e.logprob}
        top_logprobs.append(top_map)
        text_offset.append(pos)
        pos += len(e.token)
    return {
        "tokens": tokens,
        "token_logprobs": token_logprobs,
        "top_logprobs": top_logprobs,
        "text_offset": text_offset,
    }


def render_openai_completions_response(
    events: list[StreamEvent],
    *,
    model_id: str,
    echo_text: str = "",
    want_logprobs: bool = False,
) -> dict[str, Any]:
    parts: list[str] = []
    lp_entries: list[TokenLogprob] = []
    finish_evt: FinishEvent | None = None

    for ev in events:
        if isinstance(ev, ContentDelta):
            parts.append(ev.text)
            if want_logprobs and ev.logprob is not None:
                lp_entries.append(ev.logprob)
        elif isinstance(ev, FinishEvent):
            finish_evt = ev

    gen_text = "".join(parts)
    full_text = f"{echo_text}{gen_text}" if echo_text else gen_text
    reason = finish_evt.reason if finish_evt is not None else "stop"
    usage = finish_evt.usage if finish_evt is not None else UsageTelemetry(0, 0, 0)
    fr = "length" if reason == "length" else "stop"

    choice: dict[str, Any] = {
        "index": 0,
        "text": full_text,
        "logprobs": _build_legacy_logprobs(lp_entries, offset_base=len(echo_text)) if want_logprobs else None,
        "finish_reason": fr,
    }
    return {
        "id": f"cmpl-{uuid.uuid4().hex[:16]}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": model_id,
        "choices": [choice],
        "usage": _format_usage_dict(usage),
    }


class OpenAICompletionsStreamFormatter:
    """Stateful live SSE formatter for `POST /v1/completions`."""

    def __init__(
        self,
        model_id: str,
        *,
        echo_text: str = "",
        include_usage: bool = True,
        want_logprobs: bool = False,
    ):
        self.model_id = model_id
        self.echo_text = echo_text
        self.include_usage = include_usage
        self.want_logprobs = want_logprobs
        self.cid = f"cmpl-{uuid.uuid4().hex[:16]}"
        self.created = int(time.time())
        self._offset = len(echo_text)

    def _sse(self, obj: dict[str, Any]) -> bytes:
        return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")

    def init_bytes(self) -> bytes:
        if not self.echo_text:
            return b""
        return self._sse({
            "id": self.cid,
            "object": "text_completion",
            "created": self.created,
            "model": self.model_id,
            "choices": [{"index": 0, "text": self.echo_text, "logprobs": None, "finish_reason": None}],
        })

    def keepalive_bytes(self) -> bytes:
        return b": keepalive\n\n"

    def format_event(self, ev: StreamEvent) -> list[bytes]:
        if isinstance(ev, PrefillComplete):
            return []
        if isinstance(ev, ContentDelta):
            if not ev.text:
                return []
            lp = (
                _build_legacy_logprobs([ev.logprob], offset_base=self._offset)
                if (self.want_logprobs and ev.logprob is not None)
                else None
            )
            self._offset += len(ev.text)
            return [
                self._sse({
                    "id": self.cid,
                    "object": "text_completion",
                    "created": self.created,
                    "model": self.model_id,
                    "choices": [{"index": 0, "text": ev.text, "logprobs": lp, "finish_reason": None}],
                })
            ]
        if isinstance(ev, FinishEvent):
            fr = "length" if ev.reason == "length" else "stop"
            out = [
                self._sse({
                    "id": self.cid,
                    "object": "text_completion",
                    "created": self.created,
                    "model": self.model_id,
                    "choices": [{"index": 0, "text": "", "logprobs": None, "finish_reason": fr}],
                })
            ]
            if self.include_usage:
                out.append(
                    self._sse({
                        "id": self.cid,
                        "object": "text_completion",
                        "created": self.created,
                        "model": self.model_id,
                        "choices": [],
                        "usage": _format_usage_dict(ev.usage),
                    })
                )
            out.append(b"data: [DONE]\n\n")
            return out
        return []
