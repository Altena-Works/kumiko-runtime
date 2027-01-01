"""Qwen2.5/3 & Hermes dialect (`<think>...</think>`, `<tool_call>{...}</tool_call>`)."""
from __future__ import annotations

import json
import uuid
from typing import Any

from ..types import (
    CanonicalRequest,
    ContentDelta,
    ReasoningDelta,
    StreamEvent,
    TokenLogprob,
    ToolCallArgsDelta,
    ToolCallEnd,
    ToolCallStart,
)
from .base import (
    IncrementalParser,
    IncrementalTokenDecoder,
    MessageNormalizer,
    ModelDialect,
    StopSequenceFilter,
)
from .muse_atem import RawCompletionParser, _suffix_prefix_overlap

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
_TC_OPEN = "<tool_call>"
_TC_CLOSE = "</tool_call>"


class IncrementalHermesParser(IncrementalParser):
    """Online streaming parser for `<think>...</think>` reasoning and `<tool_call>{...}</tool_call>`."""

    def __init__(
        self,
        tok: Any,
        *,
        stop_sequences: list[str] | None = None,
    ):
        self.tok = tok
        self.decoder = IncrementalTokenDecoder(tok, skip_special_tokens=True)
        self.stop_filter = StopSequenceFilter(stop_sequences)
        self.stop_triggered = False
        self.matched_stop = None
        self.truncated_tool_block = False
        self.tool_call_count = 0
        self.reasoning_token_count = 0

        self._mode = "PUBLIC"  # PUBLIC | THINK | TOOL_CALL
        self._buf = ""
        self._finished = False

    def _emit_public(self, text: str, logprob: TokenLogprob | None = None) -> list[StreamEvent]:
        if not text or self.stop_triggered:
            return []
        emit, hit = self.stop_filter.feed(text)
        events: list[StreamEvent] = []
        if emit:
            events.append(ContentDelta(text=emit, logprob=logprob))
        if hit:
            self.stop_triggered = True
            self.matched_stop = self.stop_filter.matched
        return events

    def _parse_tool_json(self, raw: str) -> list[StreamEvent]:
        s = raw.strip()
        if not s:
            return []
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            self.truncated_tool_block = True
            return []
        items = obj if isinstance(obj, list) else [obj]
        events: list[StreamEvent] = []
        for item in items:
            if not isinstance(item, dict) or not item.get("name"):
                continue
            fname = str(item["name"])
            args = item.get("arguments", {})
            if isinstance(args, str):
                try:
                    parsed = json.loads(args)
                    args = parsed if isinstance(parsed, dict) else {"value": parsed}
                except json.JSONDecodeError:
                    args = {"_raw_arguments": args}
            elif not isinstance(args, dict):
                args = {}
            args_json = json.dumps(args, ensure_ascii=False)
            idx = self.tool_call_count
            self.tool_call_count += 1
            call_id = f"call_{uuid.uuid4().hex[:12]}"
            events.append(ToolCallStart(index=idx, call_id=call_id, name=fname))
            events.append(ToolCallArgsDelta(index=idx, call_id=call_id, json_chunk=args_json))
            events.append(
                ToolCallEnd(index=idx, call_id=call_id, name=fname, arguments=args, arguments_json=args_json)
            )
        return events

    def _drain(self, *, flush_all: bool = False, logprob: TokenLogprob | None = None) -> list[StreamEvent]:
        events: list[StreamEvent] = []
        while not self.stop_triggered:
            if self._mode == "PUBLIC":
                idx_th = self._buf.find(_THINK_OPEN)
                idx_tc = self._buf.find(_TC_OPEN)
                candidates = [(i, tag) for i, tag in ((idx_th, "THINK"), (idx_tc, "TOOL_CALL")) if i >= 0]
                if candidates:
                    idx, target = min(candidates, key=lambda x: x[0])
                    before = self._buf[:idx]
                    marker = _THINK_OPEN if target == "THINK" else _TC_OPEN
                    self._buf = self._buf[idx + len(marker) :]
                    if before:
                        events.extend(self._emit_public(before, logprob=logprob))
                        if self.stop_triggered:
                            break
                    self._mode = target
                    continue
                if flush_all:
                    if self._buf:
                        text = self._buf
                        self._buf = ""
                        events.extend(self._emit_public(text, logprob=logprob))
                    break
                hold = max(
                    _suffix_prefix_overlap(self._buf, _THINK_OPEN),
                    _suffix_prefix_overlap(self._buf, _TC_OPEN),
                )
                if hold == 0:
                    if self._buf:
                        text = self._buf
                        self._buf = ""
                        events.extend(self._emit_public(text, logprob=logprob))
                elif len(self._buf) > hold:
                    text = self._buf[:-hold]
                    self._buf = self._buf[-hold:]
                    events.extend(self._emit_public(text, logprob=logprob))
                break
            elif self._mode == "THINK":
                idx = self._buf.find(_THINK_CLOSE)
                if idx >= 0:
                    part = self._buf[:idx]
                    self._buf = self._buf[idx + len(_THINK_CLOSE) :]
                    if part:
                        events.append(ReasoningDelta(text=part))
                    self._mode = "PUBLIC"
                    continue
                if flush_all:
                    if self._buf:
                        events.append(ReasoningDelta(text=self._buf))
                        self._buf = ""
                    self._mode = "PUBLIC"
                    break
                hold = _suffix_prefix_overlap(self._buf, _THINK_CLOSE)
                if hold == 0:
                    if self._buf:
                        events.append(ReasoningDelta(text=self._buf))
                        self._buf = ""
                elif len(self._buf) > hold:
                    events.append(ReasoningDelta(text=self._buf[:-hold]))
                    self._buf = self._buf[-hold:]
                break
            else:  # TOOL_CALL
                idx = self._buf.find(_TC_CLOSE)
                if idx >= 0:
                    payload = self._buf[:idx]
                    self._buf = self._buf[idx + len(_TC_CLOSE) :]
                    events.extend(self._parse_tool_json(payload))
                    self._mode = "PUBLIC"
                    continue
                if flush_all:
                    if self._buf.strip():
                        parsed = self._parse_tool_json(self._buf)
                        if parsed:
                            events.extend(parsed)
                        else:
                            self.truncated_tool_block = True
                    self._buf = ""
                    self._mode = "PUBLIC"
                break
        return events

    def feed_token(self, token_id: int, logprob: TokenLogprob | None = None) -> list[StreamEvent]:
        if self._finished or self.stop_triggered:
            return []
        if self._mode == "THINK":
            self.reasoning_token_count += 1
        chunk = self.decoder.push(token_id)
        if not chunk:
            return []
        self._buf += chunk
        return self._drain(flush_all=False, logprob=logprob)

    def finish(self) -> list[StreamEvent]:
        if self._finished:
            return []
        self._finished = True
        events: list[StreamEvent] = []
        rem = self.decoder.finish()
        if rem:
            self._buf += rem
        events.extend(self._drain(flush_all=True))
        if not self.stop_triggered:
            tail = self.stop_filter.flush()
            if tail:
                events.append(ContentDelta(text=tail))
        return events


class HermesQwenDialect(ModelDialect):
    """Dialect for Qwen2.5/3, Hermes, and generic `<think>`/`<tool_call>` checkpoints."""

    name = "hermes_qwen"

    def render_prompt(
        self,
        req: CanonicalRequest,
        tok: Any,
        *,
        default_reasoning_effort: str = "medium",
    ) -> tuple[str, list[int], str, list[dict[str, Any]] | None, list[dict[str, Any]]]:
        effort = req.reasoning_effort or default_reasoning_effort
        msgs, tools_openai = MessageNormalizer.normalize(
            req.messages,
            tools=req.tools,
            tool_choice=req.tool_choice,
            parallel_tool_calls=req.parallel_tool_calls,
            response_format=req.response_format,
        )
        kwargs: dict[str, Any] = dict(req.chat_template_kwargs)
        try:
            prompt_str = tok.apply_chat_template(
                msgs,
                tools=tools_openai,
                tokenize=False,
                add_generation_prompt=True,
                **kwargs,
            )
        except TypeError:
            prompt_str = tok.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
            )
        prompt_ids = tok.encode(prompt_str, add_special_tokens=False)
        return prompt_str, prompt_ids, effort, tools_openai, msgs

    def create_parser(
        self,
        tok: Any,
        *,
        tools_openai: list[dict[str, Any]] | None = None,
        stop_sequences: list[str] | None = None,
        raw_mode: bool = False,
    ) -> IncrementalParser:
        if raw_mode:
            return RawCompletionParser(tok, stop_sequences=stop_sequences)
        return IncrementalHermesParser(tok, stop_sequences=stop_sequences)
