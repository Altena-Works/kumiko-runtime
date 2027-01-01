"""Multi-protocol wire adapters for Kumiko Runtime v5 Gateway."""
from .admin_meta import render_client_config
from .anthropic_messages import (
    AnthropicStreamFormatter,
    format_anthropic_error,
    parse_anthropic_messages_request,
    render_anthropic_messages_response,
)
from .openai_chat import (
    OpenAIChatStreamFormatter,
    format_openai_error,
    parse_openai_chat_request,
    render_openai_chat_response,
)
from .openai_completions import (
    OpenAICompletionsStreamFormatter,
    parse_openai_completions_request,
    render_openai_completions_response,
)
from .openai_responses import (
    OpenAIResponsesStreamFormatter,
    ResponseStore,
    parse_openai_responses_request,
    render_openai_responses_response,
)

__all__ = [
    "AnthropicStreamFormatter",
    "OpenAIChatStreamFormatter",
    "OpenAICompletionsStreamFormatter",
    "OpenAIResponsesStreamFormatter",
    "ResponseStore",
    "format_anthropic_error",
    "format_openai_error",
    "parse_anthropic_messages_request",
    "parse_openai_chat_request",
    "parse_openai_completions_request",
    "parse_openai_responses_request",
    "render_anthropic_messages_response",
    "render_client_config",
    "render_openai_chat_response",
    "render_openai_completions_response",
    "render_openai_responses_response",
]
