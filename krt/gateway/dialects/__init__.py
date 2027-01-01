"""Model dialect registry and auto-detection."""
from __future__ import annotations

from typing import Any

from .base import IncrementalParser, IncrementalTokenDecoder, MessageNormalizer, ModelDialect, StopSequenceFilter
from .generic_chat import GenericChatDialect
from .hermes_qwen import HermesQwenDialect, IncrementalHermesParser
from .muse_atem import IncrementalMuseParser, MuseAtemDialect, RawCompletionParser, coerce_atem_param, unescape_xml_attr


def _has_special_token(tok: Any, token: str) -> bool:
    if tok is None or not hasattr(tok, "convert_tokens_to_ids"):
        return False
    try:
        tid = tok.convert_tokens_to_ids(token)
        unk = getattr(tok, "unk_token_id", None)
        return isinstance(tid, int) and tid >= 0 and (unk is None or tid != unk)
    except Exception:
        return False


def resolve_dialect(dialect_name: str, tok: Any = None) -> ModelDialect:
    name = (dialect_name or "auto").strip().lower()
    if name == "muse_atem":
        return MuseAtemDialect()
    if name == "hermes_qwen":
        return HermesQwenDialect()
    if name == "generic_chat":
        return GenericChatDialect()
    if name != "auto":
        raise ValueError(f"Unsupported dialect={dialect_name!r}; expected auto|muse_atem|hermes_qwen|generic_chat")

    # Auto-detect from tokenizer special tokens / chat_template
    if _has_special_token(tok, "<|eom|>") and _has_special_token(tok, "<|message|>"):
        return MuseAtemDialect()
    tpl = str(getattr(tok, "chat_template", "") or "")
    if "<atem:function_calls>" in tpl or "<|message|>" in tpl:
        return MuseAtemDialect()
    if _has_special_token(tok, "<tool_call>") or "<tool_call>" in tpl or "<think>" in tpl:
        return HermesQwenDialect()
    return GenericChatDialect()


__all__ = [
    "GenericChatDialect",
    "HermesQwenDialect",
    "IncrementalHermesParser",
    "IncrementalMuseParser",
    "IncrementalParser",
    "IncrementalTokenDecoder",
    "MessageNormalizer",
    "ModelDialect",
    "MuseAtemDialect",
    "RawCompletionParser",
    "StopSequenceFilter",
    "coerce_atem_param",
    "resolve_dialect",
    "unescape_xml_attr",
]
