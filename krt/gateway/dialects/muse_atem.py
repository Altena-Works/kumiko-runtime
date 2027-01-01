"""Muse-Glimmer dialect (`<|message|>`, `<|eom|>`, `to=self`, `<atem:function_calls>`) + online parser."""
from __future__ import annotations

import json
import re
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
    extract_tool_schema_types,
)

_RE_FUNC_CALLS = re.compile(r"<atem:function_calls>(.*?)</atem:function_calls>", flags=re.DOTALL)
_RE_INVOKE = re.compile(r'<atem:invoke\s+name="([^"]+)"\s*>(.*?)</atem:invoke>', flags=re.DOTALL)
_RE_PARAM = re.compile(r'<atem:parameter\s+name="([^"]+)"\s*>(.*?)</atem:parameter>', flags=re.DOTALL)

_OPEN_FC = "<atem:function_calls>"
_CLOSE_FC = "</atem:function_calls>"

_EFFORT_MAP = {
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "xhigh",
}


def unescape_xml_attr(val: str) -> str:
    return (
        val.replace("&quot;", '"')
        .replace("&#39;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
    )


def coerce_atem_param(raw_val: str, expected_type: str | None) -> Any:
    if expected_type == "string":
        return raw_val
    s = raw_val.strip()
    if expected_type == "integer":
        try:
            return int(s)
        except ValueError:
            return raw_val
    if expected_type == "number":
        try:
            return float(s)
        except ValueError:
            return raw_val
    if expected_type == "boolean":
        if s.lower() == "true":
            return True
        if s.lower() == "false":
            return False
        return raw_val
    if s and s[0] in "[{":
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            pass
    return raw_val


def _suffix_prefix_overlap(text: str, marker: str) -> int:
    """Return length of longest non-empty suffix of `text` that is a proper prefix of `marker`."""
    max_k = min(len(marker) - 1, len(text))
    for k in range(max_k, 0, -1):
        if text.endswith(marker[:k]):
            return k
    return 0


class RawCompletionParser(IncrementalParser):
    """Streaming parser for raw `/v1/completions` (no chat/tool markup parsing)."""

    def __init__(self, tok: Any, *, stop_sequences: list[str] | None = None):
        self.tok = tok
        self.decoder = IncrementalTokenDecoder(tok, skip_special_tokens=False)
        self.stop_filter = StopSequenceFilter(stop_sequences)
        self.stop_triggered = False
        self.matched_stop = None
        self.truncated_tool_block = False
        self.tool_call_count = 0
        self.reasoning_token_count = 0
        self._finished = False

    def feed_token(self, token_id: int, logprob: TokenLogprob | None = None) -> list[StreamEvent]:
        if self._finished or self.stop_triggered:
            return []
        chunk = self.decoder.push(token_id)
        if not chunk:
            return []
        emit, hit = self.stop_filter.feed(chunk)
        events: list[StreamEvent] = []
        if emit:
            events.append(ContentDelta(text=emit, logprob=logprob))
        if hit:
            self.stop_triggered = True
            self.matched_stop = self.stop_filter.matched
        return events

    def finish(self) -> list[StreamEvent]:
        if self._finished:
            return []
        self._finished = True
        events: list[StreamEvent] = []
        rem = self.decoder.finish()
        if rem and not self.stop_triggered:
            emit, hit = self.stop_filter.feed(rem)
            if emit:
                events.append(ContentDelta(text=emit))
            if hit:
                self.stop_triggered = True
                self.matched_stop = self.stop_filter.matched
        if not self.stop_triggered:
            tail = self.stop_filter.flush()
            if tail:
                events.append(ContentDelta(text=tail))
        return events


class IncrementalMuseParser(IncrementalParser):
    """
    True token-by-token online streaming parser for Muse-Glimmer output.
    States:
      - `IN_HEADER`: accumulating recipient header tokens until `<|message|>`
      - `IN_SELF`: streaming private reasoning (`ReasoningDelta`); stop sequences disabled
      - `IN_COMMENTARY` / `IN_PUBLIC`: streaming visible text (`ContentDelta`) with zero-leak
        `<atem:function_calls>` holdback, immediate per-invoke tool-call emission, and
        public-only stop-sequence detection.
    """

    def __init__(
        self,
        tok: Any,
        *,
        tools_openai: list[dict[str, Any]] | None = None,
        stop_sequences: list[str] | None = None,
    ):
        self.tok = tok
        self.eom_id = self._safe_token_id("<|eom|>")
        self.msg_id = self._safe_token_id("<|message|>")
        eot_tok = self._safe_token_id("<|eot|>")
        eos_tok = getattr(tok, "eos_token_id", None)
        self.eot_ids: set[int] = {200001, 200008}
        if eot_tok is not None and eot_tok >= 0:
            self.eot_ids.add(int(eot_tok))
        if isinstance(eos_tok, int) and eos_tok >= 0:
            self.eot_ids.add(int(eos_tok))

        self.schema_types = extract_tool_schema_types(tools_openai)
        self.stop_filter = StopSequenceFilter(stop_sequences)
        self.stop_triggered = False
        self.matched_stop = None
        self.truncated_tool_block = False
        self.tool_call_count = 0
        self.reasoning_token_count = 0

        self._state: str = "IN_HEADER"
        self._header_ids: list[int] = []
        self._decoder = IncrementalTokenDecoder(tok, skip_special_tokens=True)
        self._emitted_any_reasoning = False
        self._emitted_any_public = False
        self._segment_emitted_reasoning = False
        self._segment_emitted_public = False

        self._public_buf = ""
        self._in_func_calls = False
        self._fc_buf = ""
        self._finished = False

    def _safe_token_id(self, token: str) -> int | None:
        try:
            tid = self.tok.convert_tokens_to_ids(token)
            if isinstance(tid, int) and tid >= 0:
                return tid
        except Exception:
            pass
        return None

    def _emit_public_text(self, text: str, logprob: TokenLogprob | None = None) -> list[StreamEvent]:
        if not text or self.stop_triggered:
            return []
        emit, hit = self.stop_filter.feed(text)
        events: list[StreamEvent] = []
        if emit:
            if not self._segment_emitted_public and self._emitted_any_public:
                if not emit.startswith("\n"):
                    emit = "\n" + emit
            events.append(ContentDelta(text=emit, logprob=logprob))
            self._segment_emitted_public = True
            self._emitted_any_public = True
        if hit:
            self.stop_triggered = True
            self.matched_stop = self.stop_filter.matched
        return events

    def _parse_and_emit_invoke(self, fname_raw: str, body: str) -> list[StreamEvent]:
        fname = unescape_xml_attr(fname_raw.strip())
        ftypes = self.schema_types.get(fname, {})
        args: dict[str, Any] = {}
        for pm in _RE_PARAM.finditer(body):
            pname = unescape_xml_attr(pm.group(1).strip())
            args[pname] = coerce_atem_param(pm.group(2), ftypes.get(pname))
        args_json = json.dumps(args, ensure_ascii=False)
        idx = self.tool_call_count
        self.tool_call_count += 1
        call_id = f"call_{uuid.uuid4().hex[:12]}"
        return [
            ToolCallStart(index=idx, call_id=call_id, name=fname),
            ToolCallArgsDelta(index=idx, call_id=call_id, json_chunk=args_json),
            ToolCallEnd(index=idx, call_id=call_id, name=fname, arguments=args, arguments_json=args_json),
        ]

    def _drain_public_buffer(self, *, flush_all: bool = False, logprob: TokenLogprob | None = None) -> list[StreamEvent]:
        events: list[StreamEvent] = []
        while not self.stop_triggered:
            if not self._in_func_calls:
                open_idx = self._public_buf.find(_OPEN_FC)
                if open_idx >= 0:
                    before = self._public_buf[:open_idx]
                    after = self._public_buf[open_idx + len(_OPEN_FC) :]
                    self._public_buf = ""
                    if before:
                        events.extend(self._emit_public_text(before, logprob=logprob))
                        if self.stop_triggered:
                            break
                    self._in_func_calls = True
                    self._fc_buf = after
                    continue
                if flush_all:
                    if self._public_buf:
                        text = self._public_buf
                        self._public_buf = ""
                        events.extend(self._emit_public_text(text, logprob=logprob))
                    break
                hold = _suffix_prefix_overlap(self._public_buf, _OPEN_FC)
                if hold == 0:
                    if self._public_buf:
                        text = self._public_buf
                        self._public_buf = ""
                        events.extend(self._emit_public_text(text, logprob=logprob))
                elif len(self._public_buf) > hold:
                    text = self._public_buf[:-hold]
                    self._public_buf = self._public_buf[-hold:]
                    events.extend(self._emit_public_text(text, logprob=logprob))
                break
            else:
                # Inside <atem:function_calls>: emit any complete <atem:invoke> blocks immediately
                consumed_any = False
                while True:
                    m = _RE_INVOKE.search(self._fc_buf)
                    if m is None:
                        break
                    close_fc_idx = self._fc_buf.find(_CLOSE_FC)
                    if close_fc_idx >= 0 and close_fc_idx < m.start():
                        break
                    events.extend(self._parse_and_emit_invoke(m.group(1), m.group(2)))
                    self._fc_buf = self._fc_buf[m.end() :]
                    consumed_any = True

                close_idx = self._fc_buf.find(_CLOSE_FC)
                if close_idx >= 0:
                    after = self._fc_buf[close_idx + len(_CLOSE_FC) :]
                    self._fc_buf = ""
                    self._in_func_calls = False
                    if after:
                        self._public_buf += after
                        continue
                    break

                if flush_all:
                    leftover = self._fc_buf.strip()
                    self._fc_buf = ""
                    self._in_func_calls = False
                    if leftover:
                        self.truncated_tool_block = True
                        # Surface non-tag recovery text only if no XML tag started cleanly
                        if not leftover.startswith("<atem:"):
                            events.extend(self._emit_public_text(leftover))
                    break

                if not consumed_any:
                    break
        return events

    def _close_current_segment(self) -> list[StreamEvent]:
        events: list[StreamEvent] = []
        if self._state == "IN_HEADER":
            if self._header_ids:
                # Segment had no `<|message|>` token -> treat as public body (matches legacy parser)
                raw = self.tok.decode(self._header_ids, skip_special_tokens=True)
                self._header_ids.clear()
                if raw:
                    self._public_buf += raw
                    events.extend(self._drain_public_buffer(flush_all=True))
        elif self._state == "IN_SELF":
            rem = self._decoder.finish()
            if rem:
                if not self._segment_emitted_reasoning and self._emitted_any_reasoning:
                    rem = "\n" + rem
                events.append(ReasoningDelta(text=rem))
                self._segment_emitted_reasoning = True
                self._emitted_any_reasoning = True
            self._decoder.reset()
        else:
            rem = self._decoder.finish()
            if rem:
                if self._in_func_calls:
                    self._fc_buf += rem
                else:
                    self._public_buf += rem
            events.extend(self._drain_public_buffer(flush_all=True))
            if not self.stop_triggered:
                tail = self.stop_filter.flush()
                if tail:
                    if not self._segment_emitted_public and self._emitted_any_public and not tail.startswith("\n"):
                        tail = "\n" + tail
                    events.append(ContentDelta(text=tail))
                    self._segment_emitted_public = True
                    self._emitted_any_public = True
            self._decoder.reset()

        self._state = "IN_HEADER"
        self._header_ids.clear()
        self._segment_emitted_reasoning = False
        self._segment_emitted_public = False
        return events

    def feed_token(self, token_id: int, logprob: TokenLogprob | None = None) -> list[StreamEvent]:
        if self._finished or self.stop_triggered:
            return []

        if self.eom_id is not None and token_id == self.eom_id:
            return self._close_current_segment()
        if token_id in self.eot_ids:
            events = self._close_current_segment()
            self._finished = True
            return events

        if self._state == "IN_HEADER":
            if self.msg_id is not None and token_id == self.msg_id:
                hdr = self.tok.decode(self._header_ids, skip_special_tokens=True).strip().lower()
                self._header_ids.clear()
                self._decoder.reset()
                if "to=self" in hdr:
                    self._state = "IN_SELF"
                elif "to=commentary" in hdr:
                    self._state = "IN_COMMENTARY"
                else:
                    self._state = "IN_PUBLIC"
                return []
            self._header_ids.append(token_id)
            return []

        if self._state == "IN_SELF":
            self.reasoning_token_count += 1
            delta = self._decoder.push(token_id)
            if not delta:
                return []
            if not self._segment_emitted_reasoning and self._emitted_any_reasoning:
                delta = "\n" + delta
            self._segment_emitted_reasoning = True
            self._emitted_any_reasoning = True
            return [ReasoningDelta(text=delta)]

        # IN_PUBLIC or IN_COMMENTARY
        delta = self._decoder.push(token_id)
        if not delta:
            return []
        if self._in_func_calls:
            self._fc_buf += delta
        else:
            self._public_buf += delta
        return self._drain_public_buffer(flush_all=False, logprob=logprob)

    def finish(self) -> list[StreamEvent]:
        if self._finished:
            return []
        events = self._close_current_segment()
        self._finished = True
        return events


class MuseAtemDialect(ModelDialect):
    """Dialect for Meta Muse-Glimmer (`chat_template.jinja` + `<atem:function_calls>`)."""

    name = "muse_atem"

    def extra_eos_ids(self, tok: Any) -> set[int]:
        out = {200001, 200008}
        try:
            eot = tok.convert_tokens_to_ids("<|eot|>")
            if isinstance(eot, int) and eot >= 0:
                out.add(int(eot))
        except Exception:
            pass
        return out

    def render_prompt(
        self,
        req: CanonicalRequest,
        tok: Any,
        *,
        default_reasoning_effort: str = "medium",
    ) -> tuple[str, list[int], str, list[dict[str, Any]] | None, list[dict[str, Any]]]:
        raw_eff = req.reasoning_effort or req.chat_template_kwargs.get("reasoning_effort")
        effort = (
            _EFFORT_MAP.get(str(raw_eff).lower(), default_reasoning_effort)
            if raw_eff
            else default_reasoning_effort
        )
        msgs, tools_openai = MessageNormalizer.normalize(
            req.messages,
            tools=req.tools,
            tool_choice=req.tool_choice,
            parallel_tool_calls=req.parallel_tool_calls,
            response_format=req.response_format,
        )

        tpl_kwargs: dict[str, Any] = dict(req.chat_template_kwargs)
        tpl_kwargs["reasoning_effort"] = effort
        rf_dict = req.response_format.to_template_dict() if req.response_format is not None else None
        if rf_dict is not None:
            tpl_kwargs["response_format"] = rf_dict

        try:
            prompt_str = tok.apply_chat_template(
                msgs,
                tools=tools_openai,
                tokenize=False,
                add_generation_prompt=True,
                **tpl_kwargs,
            )
        except TypeError:
            # Fallback for minimal/custom tokenizers that reject extra kwargs
            prompt_str = tok.apply_chat_template(
                msgs,
                tools=tools_openai,
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort=effort,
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
        return IncrementalMuseParser(tok, tools_openai=tools_openai, stop_sequences=stop_sequences)
