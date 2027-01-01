"""Admin/metadata helpers and `--print-client-config <harness>` snippet generator."""
from __future__ import annotations

import json
import time
from typing import Any


SUPPORTED_CLIENT_HARNESSES = (
    "claude-code",
    "codex",
    "pi",
    "opencode",
    "cline",
    "aider",
    "openhands",
    "lm-eval",
)


def build_model_card(
    model_id: str,
    *,
    max_seq: int,
    dialect_name: str,
    memory_mode: str,
    owned_by: str = "kumiko-runtime",
) -> dict[str, Any]:
    return {
        "id": model_id,
        "object": "model",
        "created": int(time.time()),
        "owned_by": owned_by,
        "max_model_len": int(max_seq),
        "context_window": int(max_seq),
        "capabilities": {
            "chat_completions": True,
            "responses": True,
            "anthropic_messages": True,
            "completions": True,
            "tools": True,
            "reasoning": True,
            "streaming": True,
            "logprobs": True,
        },
        "kumiko": {
            "dialect": dialect_name,
            "memory_mode": memory_mode,
        },
    }


def render_client_config(
    harness: str,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    model_id: str = "pclq-model",
    api_key: str | None = None,
) -> str:
    h = harness.strip().lower()
    base_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    base_root = f"http://{base_host}:{int(port)}"
    base_v1 = f"{base_root}/v1"
    key = api_key or "krt-local"

    if h == "claude-code":
        return (
            "# Claude Code -> Kumiko Runtime v5 (Anthropic Messages API)\n"
            f"export ANTHROPIC_BASE_URL={base_root}\n"
            f"export ANTHROPIC_AUTH_TOKEN={key}\n"
            f"export ANTHROPIC_MODEL={model_id}\n"
            f"export ANTHROPIC_SMALL_FAST_MODEL={model_id}\n"
            "claude\n"
        )
    if h == "codex":
        return (
            "# OpenAI Codex CLI -> Kumiko Runtime v5 (OpenAI Responses API)\n"
            f"export OPENAI_BASE_URL={base_v1}\n"
            f"export OPENAI_API_KEY={key}\n"
            f"codex -m {model_id}\n"
        )
    if h == "pi":
        return (
            "# Pi (@mariozechner/pi-ai / Harbor --agent pi) -> Kumiko Runtime v5\n"
            f"export OPENAI_BASE_URL={base_v1}\n"
            f"export OPENAI_API_KEY={key}\n"
            f"# Harbor example:\n"
            f"# harbor run --agent pi --model openai/{model_id} --agent-kwarg api_format=openai_chat_completions\n"
        )
    if h == "opencode":
        cfg = {
            "$schema": "https://opencode.ai/config.json",
            "provider": {
                "kumiko": {
                    "npm": "@ai-sdk/openai-compatible",
                    "name": "Kumiko Runtime",
                    "options": {"baseURL": base_v1, "apiKey": key},
                    "models": {model_id: {"name": model_id}},
                }
            },
            "model": f"kumiko/{model_id}",
        }
        return "# OpenCode (opencode.json) -> Kumiko Runtime v5\n" + json.dumps(cfg, indent=2) + "\n"
    if h == "cline":
        cfg = {
            "apiProvider": "openai",
            "openAiBaseUrl": base_v1,
            "openAiApiKey": key,
            "openAiModelId": model_id,
        }
        return "# Cline / Roo Code (OpenAI-Compatible Provider) -> Kumiko Runtime v5\n" + json.dumps(cfg, indent=2) + "\n"
    if h == "aider":
        return (
            "# Aider -> Kumiko Runtime v5\n"
            f"export OPENAI_API_BASE={base_v1}\n"
            f"export OPENAI_API_KEY={key}\n"
            f"aider --model openai/{model_id}\n"
        )
    if h == "openhands":
        return (
            "# OpenHands -> Kumiko Runtime v5\n"
            f"export LLM_BASE_URL={base_v1}\n"
            f"export LLM_API_KEY={key}\n"
            f"export LLM_MODEL=openai/{model_id}\n"
        )
    if h == "lm-eval":
        return (
            "# lm-eval-harness -> Kumiko Runtime v5 (/v1/completions + logprobs)\n"
            f"lm_eval --model local-completions \\\n"
            f"  --model_args model={model_id},base_url={base_v1}/completions,num_concurrent=1,tokenized_requests=False \\\n"
            f"  --tasks gsm8k\n"
        )
    raise ValueError(f"Unsupported harness={harness!r}; choose from {', '.join(SUPPORTED_CLIENT_HARNESSES)}")
