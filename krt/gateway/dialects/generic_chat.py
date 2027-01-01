"""Generic HuggingFace chat-template dialect with optional `<think>` support."""
from __future__ import annotations

from typing import Any

from ..types import CanonicalRequest
from .base import IncrementalParser, MessageNormalizer, ModelDialect
from .hermes_qwen import IncrementalHermesParser
from .muse_atem import RawCompletionParser


class GenericChatDialect(ModelDialect):
    """Fallback dialect for arbitrary HF chat models."""

    name = "generic_chat"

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
        if hasattr(tok, "apply_chat_template"):
            kwargs = dict(req.chat_template_kwargs)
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
        else:
            lines = [f"{m['role']}: {m.get('content', '')}" for m in msgs]
            lines.append("assistant:")
            prompt_str = "\n".join(lines)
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
