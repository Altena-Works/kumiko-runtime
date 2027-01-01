"""Dialect base classes, message normalization, UTF-8 incremental decoder, and stop-sequence filter."""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any

from ..types import (
    CanonicalMessage,
    CanonicalRequest,
    CanonicalTool,
    ResponseFormat,
    StreamEvent,
    TokenLogprob,
    ToolChoice,
)


def flatten_content_to_text(content: Any) -> str:
    """Flatten OpenAI/Anthropic/Responses multipart content arrays into plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                ptype = str(item.get("type") or "")
                if ptype in ("text", "input_text", "output_text", ""):
                    txt = item.get("text")
                    if txt is None and "content" in item and isinstance(item["content"], str):
                        txt = item["content"]
                    if isinstance(txt, str):
                        parts.append(txt)
                elif ptype in ("tool_result",):
                    parts.append(flatten_content_to_text(item.get("content")))
                elif ptype in ("image", "input_image", "image_url", "video", "input_video", "video_url"):
                    # Leave marker empty when flattening to plain text; multimodal chat_template handles raw parts
                    continue
        return "\n".join(p for p in parts if p)
    return str(content)


def normalize_tool_call_arguments(args: Any) -> dict[str, Any]:
    """Ensure tool_call.function.arguments is always a dict for strict Jinja templates."""
    if isinstance(args, dict):
        return args
    if isinstance(args, str):
        s = args.strip()
        if not s:
            return {}
        try:
            parsed = json.loads(s)
            return parsed if isinstance(parsed, dict) else {"value": parsed}
        except json.JSONDecodeError:
            return {"_raw_arguments": args}
    return {}


def extract_tool_schema_types(tools_openai: list[dict[str, Any]] | None) -> dict[str, dict[str, str]]:
    """Extract parameter JSON-schema types per function name for coercion."""
    schema_types: dict[str, dict[str, str]] = {}
    for t in tools_openai or []:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "namespace":
            ns_name = str(t.get("name") or "")
            for m in t.get("tools") or []:
                mfn = (m.get("function") if isinstance(m, dict) and isinstance(m.get("function"), dict) else m) or {}
                mname = mfn.get("name")
                if not mname:
                    continue
                full_name = f"{ns_name}.{mname}" if ns_name else str(mname)
                props = (mfn.get("parameters") or {}).get("properties") or {}
                schema_types[full_name] = {
                    k: str(v.get("type"))
                    for k, v in props.items()
                    if isinstance(v, dict) and isinstance(v.get("type"), str)
                }
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        fname = fn.get("name")
        props = (fn.get("parameters") or {}).get("properties") or {}
        if fname:
            schema_types[str(fname)] = {
                k: str(v.get("type"))
                for k, v in props.items()
                if isinstance(v, dict) and isinstance(v.get("type"), str)
            }
    return schema_types


class MessageNormalizer:
    """
    Repairs cross-harness message edge cases before calling `tok.apply_chat_template`:
      - Orphaned `tool` messages missing `name` or whose `tool_call_id` was compacted out
        (prevents `Muse-Glimmer/chat_template.jinja` L243 TemplateError).
      - Multipart `system` / `developer` / `tool` content arrays flattened cleanly.
      - Coalesces leading consecutive `system`/`developer` messages into a single leading
        system block so templates that only inspect `messages[0]` preserve all instructions.
      - Normalizes `tool_calls[*].function.arguments` strings into dicts.
      - Applies `tool_choice` (`none` / `auto` / `required` / named function),
        `parallel_tool_calls=False`, and `response_format` (`json_object` directive).
    """

    @staticmethod
    def normalize(
        messages: list[CanonicalMessage],
        tools: list[CanonicalTool] | None = None,
        tool_choice: ToolChoice | None = None,
        parallel_tool_calls: bool = True,
        response_format: ResponseFormat | None = None,
        *,
        preserve_user_multipart: bool = True,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
        tc_policy = tool_choice or ToolChoice()

        # 1. Resolve effective tools according to tool_choice
        effective_tools: list[dict[str, Any]] | None = None
        if tools and tc_policy.mode != "none":
            if tc_policy.mode == "function" and tc_policy.name:
                filtered = [t.to_openai_dict() for t in tools if t.name == tc_policy.name]
                effective_tools = filtered if filtered else [t.to_openai_dict() for t in tools]
            else:
                effective_tools = [t.to_openai_dict() for t in tools]

        # 2. First pass: collect known tool_call_id -> function_name mapping
        id_to_name: dict[str, str] = {}
        for m in messages:
            if m.tool_calls:
                for tc in m.tool_calls:
                    cid = tc.get("id")
                    fn = tc.get("function") or {}
                    fname = fn.get("name")
                    if cid and fname:
                        id_to_name[str(cid)] = str(fname)

        # 3. Normalize every message
        raw_out: list[dict[str, Any]] = []
        for m in messages:
            nm = m.to_template_dict()
            role = str(nm.get("role") or "user")
            nm["role"] = role

            if role in ("system", "developer", "tool"):
                nm["content"] = flatten_content_to_text(nm.get("content"))
            elif role == "user":
                if not preserve_user_multipart or not isinstance(nm.get("content"), list):
                    nm["content"] = flatten_content_to_text(nm.get("content"))
                else:
                    # Keep image/video parts intact, normalize text parts
                    has_media = any(
                        isinstance(p, dict)
                        and str(p.get("type") or "")
                        in ("image", "input_image", "image_url", "video", "input_video", "video_url")
                        for p in nm["content"]
                    )
                    if not has_media:
                        nm["content"] = flatten_content_to_text(nm["content"])
            elif role == "assistant":
                if nm.get("content") is None:
                    nm["content"] = ""
                elif isinstance(nm.get("content"), list):
                    nm["content"] = flatten_content_to_text(nm["content"])
                if nm.get("tool_calls"):
                    norm_tcs = []
                    for tc in nm["tool_calls"]:
                        tc_copy = dict(tc)
                        fn = dict(tc_copy.get("function") or {})
                        fn["arguments"] = normalize_tool_call_arguments(fn.get("arguments", {}))
                        tc_copy["function"] = fn
                        norm_tcs.append(tc_copy)
                    nm["tool_calls"] = norm_tcs

            if role == "tool":
                tname = nm.get("name")
                if not tname:
                    tcid = nm.get("tool_call_id")
                    if tcid and str(tcid) in id_to_name:
                        tname = id_to_name[str(tcid)]
                    elif tcid:
                        tname = str(tcid)
                    else:
                        tname = "tool"
                nm["name"] = str(tname)

            raw_out.append(nm)

        # 4. Coalesce leading system/developer messages into one leading message
        leading_sys: list[str] = []
        idx = 0
        while idx < len(raw_out) and raw_out[idx]["role"] in ("system", "developer"):
            txt = str(raw_out[idx].get("content") or "").strip()
            if txt:
                leading_sys.append(txt)
            idx += 1
        rest = raw_out[idx:]

        # 5. Append policy directives (tool_choice / parallel_tool_calls / json_object)
        directives: list[str] = []
        if effective_tools:
            if tc_policy.mode == "required":
                directives.append(
                    "You MUST invoke at least one of the available tools to respond to the latest user message."
                )
            elif tc_policy.mode == "function" and tc_policy.name:
                directives.append(
                    f"You MUST invoke the tool `{tc_policy.name}` to respond to the latest user message."
                )
            if not parallel_tool_calls:
                directives.append("Invoke at most ONE tool call in this assistant turn (do not make parallel tool calls).")
        if response_format is not None and response_format.type == "json_object":
            directives.append(
                "Your final response to the user MUST be a single valid JSON object with no surrounding markdown fences or commentary."
            )

        if directives:
            leading_sys.extend(directives)

        final_msgs: list[dict[str, Any]] = []
        if leading_sys:
            final_msgs.append({"role": "system", "content": "\n\n".join(leading_sys)})
        final_msgs.extend(rest)
        if not final_msgs:
            final_msgs.append({"role": "user", "content": ""})

        return final_msgs, effective_tools


class IncrementalTokenDecoder:
    """
    UTF-8 safe incremental token-ID decoder using cumulative slice diff.
    Never emits split multibyte UTF-8 replacement characters (`\\ufffd`) mid-sequence;
    flushes any genuinely invalid bytes only on `finish()`.
    """

    def __init__(self, tok: Any, *, skip_special_tokens: bool = True):
        self.tok = tok
        self.skip_special_tokens = skip_special_tokens
        self._ids: list[int] = []
        self._emitted_len: int = 0

    def reset(self) -> None:
        self._ids.clear()
        self._emitted_len = 0

    def push(self, token_id: int) -> str:
        self._ids.append(token_id)
        decoded = self.tok.decode(self._ids, skip_special_tokens=self.skip_special_tokens)
        if len(decoded) <= self._emitted_len:
            return ""
        tail = decoded[self._emitted_len :]
        # Hold back trailing replacement char(s) from incomplete UTF-8 sequence
        trim = len(tail)
        while trim > 0 and tail[trim - 1] == "\ufffd":
            trim -= 1
        if trim == 0:
            return ""
        emit = tail[:trim]
        self._emitted_len += trim
        return emit

    def finish(self) -> str:
        if not self._ids:
            return ""
        decoded = self.tok.decode(self._ids, skip_special_tokens=self.skip_special_tokens)
        rem = decoded[self._emitted_len :]
        self._emitted_len = len(decoded)
        return rem


class StopSequenceFilter:
    """
    Streaming stop-sequence detector with exact minimal rolling holdback.
    Only holds back the longest suffix that could be a proper prefix of any stop string.
    """

    def __init__(self, stop_sequences: list[str] | None = None):
        self.stops = [s for s in (stop_sequences or []) if s]
        self._buf = ""
        self.matched: str | None = None

    @property
    def active(self) -> bool:
        return bool(self.stops)

    def feed(self, text: str) -> tuple[str, bool]:
        """Returns `(safe_text_to_emit, stop_triggered)`."""
        if not text:
            return "", False
        if not self.stops:
            return text, False
        self._buf += text

        # Check for earliest match across all stop sequences
        best_idx = -1
        best_stop: str | None = None
        for st in self.stops:
            idx = self._buf.find(st)
            if idx >= 0 and (best_idx < 0 or idx < best_idx):
                best_idx = idx
                best_stop = st
        if best_idx >= 0 and best_stop is not None:
            emit = self._buf[:best_idx]
            self._buf = ""
            self.matched = best_stop
            return emit, True

        # Compute minimal suffix length that is a proper prefix of any stop sequence
        hold = 0
        buf_len = len(self._buf)
        for st in self.stops:
            max_k = min(len(st) - 1, buf_len)
            for k in range(max_k, hold, -1):
                if self._buf.endswith(st[:k]):
                    hold = k
                    break
        if hold == 0:
            emit = self._buf
            self._buf = ""
            return emit, False
        emit = self._buf[:-hold]
        self._buf = self._buf[-hold:]
        return emit, False

    def flush(self) -> str:
        emit = self._buf
        self._buf = ""
        return emit


class IncrementalParser(ABC):
    """Stateful online parser turning generated token IDs into typed `StreamEvent`s."""

    stop_triggered: bool = False
    matched_stop: str | None = None
    truncated_tool_block: bool = False
    tool_call_count: int = 0
    reasoning_token_count: int = 0

    @abstractmethod
    def feed_token(self, token_id: int, logprob: TokenLogprob | None = None) -> list[StreamEvent]:
        """Consume one generated token ID and return zero or more live StreamEvents."""

    @abstractmethod
    def finish(self) -> list[StreamEvent]:
        """Flush buffered state at EOS/max_tokens/stop and return remaining StreamEvents."""


class ModelDialect(ABC):
    """Model-family plugin encapsulating prompt rendering, stop IDs, and stream parsing."""

    name: str = "generic_chat"

    @abstractmethod
    def render_prompt(
        self,
        req: CanonicalRequest,
        tok: Any,
        *,
        default_reasoning_effort: str = "medium",
    ) -> tuple[str, list[int], str, list[dict[str, Any]] | None, list[dict[str, Any]]]:
        """Returns `(prompt_str, prompt_ids, effort, effective_tools_openai, normalized_msgs)`."""

    @abstractmethod
    def create_parser(
        self,
        tok: Any,
        *,
        tools_openai: list[dict[str, Any]] | None = None,
        stop_sequences: list[str] | None = None,
        raw_mode: bool = False,
    ) -> IncrementalParser:
        """Create a fresh online streaming parser for one generation request."""

    def extra_eos_ids(self, tok: Any) -> set[int]:
        return set()
