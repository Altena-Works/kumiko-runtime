"""Canonical Internal Representation (IR), Stream Events, and Gateway Errors."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Union

ProtocolName = Literal[
    "openai_chat",
    "openai_responses",
    "anthropic_messages",
    "openai_completions",
]

ReasoningFormat = Literal[
    "reasoning_content",
    "reasoning",
    "both",
    "think_tag",
    "hidden",
]

FinishReason = Literal[
    "stop",
    "tool_calls",
    "length",
    "stop_sequence",
    "cancelled",
]


class GatewayError(ValueError):
    """Base error raised by gateway translation or execution layers."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 400,
        error_type: str = "invalid_request_error",
        error_code: str | None = None,
    ):
        super().__init__(message)
        self.message = message
        self.status_code = int(status_code)
        self.error_type = error_type
        self.error_code = error_code


class ContextLengthExceededError(GatewayError):
    """Raised when prompt tokens exceed max_seq or leave insufficient output headroom."""

    def __init__(
        self,
        message: str,
        *,
        prompt_tokens: int = 0,
        max_seq: int = 0,
        min_headroom: int = 0,
    ):
        super().__init__(
            message,
            status_code=400,
            error_type="invalid_request_error",
            error_code="context_length_exceeded",
        )
        self.prompt_tokens = int(prompt_tokens)
        self.max_seq = int(max_seq)
        self.min_headroom = int(min_headroom)


class InvalidRequestError(GatewayError):
    def __init__(self, message: str, *, error_code: str | None = None):
        super().__init__(message, status_code=400, error_type="invalid_request_error", error_code=error_code)


class AuthenticationError(GatewayError):
    def __init__(self, message: str = "Invalid or missing API key"):
        super().__init__(message, status_code=401, error_type="authentication_error", error_code="invalid_api_key")


class NotFoundError(GatewayError):
    def __init__(self, message: str = "Resource not found"):
        super().__init__(message, status_code=404, error_type="not_found_error", error_code="not_found")


class ModelNotFoundError(GatewayError):
    def __init__(self, model: str):
        super().__init__(
            f"The model `{model}` does not exist on this server.",
            status_code=404,
            error_type="invalid_request_error",
            error_code="model_not_found",
        )


@dataclass
class ToolChoice:
    mode: Literal["auto", "none", "required", "function"] = "auto"
    name: str | None = None


@dataclass
class ResponseFormat:
    type: Literal["text", "json_object", "json_schema"] = "text"
    json_schema: dict[str, Any] | None = None

    def to_template_dict(self) -> dict[str, Any] | None:
        if self.type == "json_schema" and isinstance(self.json_schema, dict):
            return {"type": "json_schema", "json_schema": self.json_schema}
        return None


@dataclass
class CanonicalTool:
    name: str
    description: str = ""
    parameters: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] | None = None

    def to_openai_dict(self) -> dict[str, Any]:
        if isinstance(self.raw, dict) and self.raw.get("type") == "namespace":
            return self.raw
        fn: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters if isinstance(self.parameters, dict) else {},
        }
        return {"type": "function", "function": fn}


@dataclass
class CanonicalMessage:
    role: str
    content: Any = ""
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    reasoning_content: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_template_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.name:
            d["name"] = self.name
        if self.tool_call_id:
            d["tool_call_id"] = self.tool_call_id
        if self.tool_calls:
            d["tool_calls"] = self.tool_calls
        if self.reasoning_content:
            d["reasoning_content"] = self.reasoning_content
        for k, v in self.extra.items():
            if k not in d:
                d[k] = v
        return d


@dataclass
class SamplingParams:
    max_tokens: int = 4096
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float = 0.0
    seed: int | None = None
    stop: list[str] = field(default_factory=list)
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    repetition_penalty: float = 1.0
    logprobs: bool = False
    top_logprobs: int = 0


@dataclass
class CanonicalRequest:
    protocol: ProtocolName
    requested_model: str = ""
    session_key: str | None = None
    messages: list[CanonicalMessage] = field(default_factory=list)
    tools: list[CanonicalTool] | None = None
    tool_choice: ToolChoice = field(default_factory=ToolChoice)
    parallel_tool_calls: bool = True
    response_format: ResponseFormat | None = None
    reasoning_effort: str | None = None
    chat_template_kwargs: dict[str, Any] = field(default_factory=dict)
    raw_prompt: str | list[int] | None = None
    echo: bool = False
    sampling: SamplingParams = field(default_factory=SamplingParams)
    stream: bool = False
    include_usage: bool = True
    reasoning_format: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PreparedPrompt:
    prompt_ids: list[int]
    n_prompt: int
    effort: str
    tools_openai: list[dict[str, Any]] | None
    messages_normalized: list[dict[str, Any]]
    raw_mode: bool = False
    echo_text: str = ""


@dataclass
class TokenLogprob:
    token: str
    token_id: int
    logprob: float
    bytes: list[int]
    top_logprobs: list[dict[str, Any]] = field(default_factory=list)

    def to_openai_dict(self) -> dict[str, Any]:
        return {
            "token": self.token,
            "logprob": self.logprob,
            "bytes": self.bytes,
            "top_logprobs": self.top_logprobs,
        }


@dataclass
class UsageTelemetry:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    prefill_tok_s: float = 0.0
    decode_tok_s: float = 0.0
    spec_steps: int = 0
    spec_accepted: int = 0
    memory_mode: str = "full"
    latency_s: float = 0.0
    truncated_tool_block: bool = False
    noesis_halo: dict[str, Any] | None = None


@dataclass
class PrefillComplete:
    prompt_tokens: int
    cached_tokens: int
    prefill_ms: float


@dataclass
class ReasoningDelta:
    text: str


@dataclass
class ContentDelta:
    text: str
    logprob: TokenLogprob | None = None


@dataclass
class ToolCallStart:
    index: int
    call_id: str
    name: str


@dataclass
class ToolCallArgsDelta:
    index: int
    call_id: str
    json_chunk: str


@dataclass
class ToolCallEnd:
    index: int
    call_id: str
    name: str
    arguments: dict[str, Any]
    arguments_json: str


@dataclass
class FinishEvent:
    reason: FinishReason
    stop_sequence: str | None
    usage: UsageTelemetry


StreamEvent = Union[
    PrefillComplete,
    ReasoningDelta,
    ContentDelta,
    ToolCallStart,
    ToolCallArgsDelta,
    ToolCallEnd,
    FinishEvent,
]


@dataclass
class GatewayConfig:
    dialect: str = "auto"
    reasoning_format: ReasoningFormat = "reasoning_content"
    min_output_headroom: int = 128
    prefix_pool: str = "auto"
    ephemeral_side_threshold: int = 512
    accept_any_model: bool = True
    model_aliases: list[str] = field(default_factory=list)
    api_key: str | None = None
    cors_origins: str | None = None
    response_store_size: int = 256
    keepalive_interval_s: float = 2.0
