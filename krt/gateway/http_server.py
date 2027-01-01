"""
Layer 1 HTTP/1.1 & True Live Chunked SSE Transport Server (`krt/gateway/http_server.py`).
Supports:
  - Simultaneous multi-protocol routing on one port (`/v1/chat/completions`,
    `/v1/responses`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/completions`,
    `/v1/models[/{id}]`, `/health[z]`, `/tokenize`, `/detokenize`, `/v1/reset_cache`,
    `/v1/noesis_halo/*`)
  - CORS `OPTIONS` preflight, optional Bearer / `x-api-key` auth
  - `Content-Encoding: gzip` / `deflate` & `Transfer-Encoding: chunked` request decoding
  - Clean pre-stream HTTP 400 validation (context overflow before SSE headers)
  - Token-by-token live chunked SSE flush + prefill keepalive + immediate disconnect cancel
"""
from __future__ import annotations

import gzip
import json
import select
import threading
import traceback
import urllib.parse
import zlib
from http.server import BaseHTTPRequestHandler
from typing import Any

from .protocols.admin_meta import build_model_card
from .protocols.anthropic_messages import (
    AnthropicStreamFormatter,
    format_anthropic_error,
    parse_anthropic_messages_request,
    render_anthropic_messages_response,
)
from .protocols.openai_chat import (
    OpenAIChatStreamFormatter,
    format_openai_error,
    parse_openai_chat_request,
    render_openai_chat_response,
)
from .protocols.openai_completions import (
    OpenAICompletionsStreamFormatter,
    parse_openai_completions_request,
    render_openai_completions_response,
)
from .protocols.openai_responses import (
    OpenAIResponsesStreamFormatter,
    ResponseStore,
    parse_openai_responses_request,
    render_openai_responses_response,
)
from .types import (
    AuthenticationError,
    GatewayConfig,
    GatewayError,
    InvalidRequestError,
    ModelNotFoundError,
    NotFoundError,
)


def _is_loopback_host(host: str) -> bool:
    return host in ("127.0.0.1", "localhost", "::1")


def _decode_chunked_body(rfile) -> bytes:
    out = bytearray()
    while True:
        size_line = rfile.readline()
        if not size_line:
            break
        semi = size_line.find(b";")
        if semi >= 0:
            size_line = size_line[:semi]
        chunk_len = int(size_line.strip(), 16)
        if chunk_len == 0:
            # Consume trailing headers until blank line
            while True:
                line = rfile.readline()
                if not line or line in (b"\r\n", b"\n"):
                    break
            break
        chunk = rfile.read(chunk_len)
        out.extend(chunk)
        # Consume trailing CRLF after chunk payload
        rfile.readline()
    return bytes(out)


def _is_socket_closed(sock) -> bool:
    """Non-blocking peek to detect client disconnect (FIN or RST) before next write."""
    if sock is None:
        return False
    try:
        r, _, x = select.select([sock], [], [sock], 0.0)
        if x:
            return True
        if not r:
            return False
        import socket
        data = sock.recv(1, socket.MSG_PEEK)
        return len(data) == 0
    except OSError:
        return True
    except Exception:
        return False


def create_gateway_handler(
    engine: Any,
    config: GatewayConfig | None = None,
    *,
    bind_host: str = "127.0.0.1",
    response_store: ResponseStore | None = None,
):
    cfg = config or GatewayConfig()
    store = response_store if response_store is not None else ResponseStore(max_size=cfg.response_store_size)
    default_cors = "*" if _is_loopback_host(bind_host) else None
    cors_origin = cfg.cors_origins if cfg.cors_origins is not None else default_cors

    allowed_models: set[str] = {engine.model_id}
    for alias in cfg.model_aliases:
        if alias:
            allowed_models.add(alias)

    def _model_is_allowed(req_model: str) -> bool:
        if cfg.accept_any_model or not req_model:
            return True
        if req_model in allowed_models:
            return True
        if "/" in req_model and req_model.split("/", 1)[1] in allowed_models:
            return True
        return False

    class GatewayHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *a):
            pass

        def _normalized_headers(self) -> dict[str, str]:
            return {k.lower(): v for k, v in self.headers.items()}

        def _add_cors_headers(self) -> None:
            if cors_origin:
                self.send_header("Access-Control-Allow-Origin", cors_origin)
                self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
                self.send_header(
                    "Access-Control-Allow-Headers",
                    "Authorization, Content-Type, Content-Encoding, x-api-key, anthropic-version, anthropic-beta, x-krt-session-id",
                )

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self._add_cors_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)
            self.wfile.flush()

        def _send_error(self, err: GatewayError, *, anthropic: bool = False) -> None:
            code, body = format_anthropic_error(err) if anthropic else format_openai_error(err)
            self._send_json(code, body)

        def _write_http_chunk(self, payload: bytes) -> None:
            if not payload:
                return
            self.wfile.write(f"{len(payload):x}\r\n".encode("ascii"))
            self.wfile.write(payload)
            self.wfile.write(b"\r\n")
            self.wfile.flush()

        def _start_sse(self) -> None:
            self.send_response(200)
            self._add_cors_headers()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()

        def _end_sse(self) -> None:
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

        def _check_auth(self, headers: dict[str, str], *, anthropic: bool = False) -> bool:
            if not cfg.api_key:
                return True
            auth = headers.get("authorization", "")
            bearer = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
            xkey = headers.get("x-api-key", "").strip()
            if bearer == cfg.api_key or xkey == cfg.api_key:
                return True
            self._send_error(AuthenticationError("Invalid or missing API key."), anthropic=anthropic)
            return False

        def _read_json_body(self, headers: dict[str, str]) -> dict[str, Any]:
            te = headers.get("transfer-encoding", "").lower()
            if "chunked" in te:
                raw = _decode_chunked_body(self.rfile)
            else:
                ln = int(headers.get("content-length") or "0")
                raw = self.rfile.read(ln) if ln > 0 else b""

            ce = headers.get("content-encoding", "").lower().strip()
            if raw and ce == "gzip":
                try:
                    raw = gzip.decompress(raw)
                except Exception as exc:
                    raise InvalidRequestError(f"Failed to decompress gzip request body: {exc}") from exc
            elif raw and ce == "deflate":
                try:
                    raw = zlib.decompress(raw)
                except Exception as exc:
                    raise InvalidRequestError(f"Failed to decompress deflate request body: {exc}") from exc

            if not raw:
                return {}
            try:
                obj = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                raise InvalidRequestError(f"Invalid JSON request body: {exc}") from exc
            if not isinstance(obj, dict):
                raise InvalidRequestError("Request body must be a JSON object.")
            return obj

        def _stream_with_formatter(self, canonical_req, prepared, formatter, *, anthropic: bool = False) -> None:
            cancel_event = threading.Event()
            self._start_sse()

            def _send_bytes(b: bytes) -> bool:
                if not b:
                    return True
                try:
                    self._write_http_chunk(b)
                    return True
                except (BrokenPipeError, ConnectionResetError, OSError):
                    cancel_event.set()
                    return False

            init_b = formatter.init_bytes()
            if init_b and not _send_bytes(init_b):
                return

            ka_bytes = formatter.keepalive_bytes()

            def _keepalive() -> None:
                if _is_socket_closed(getattr(self, "connection", None)):
                    cancel_event.set()
                    return
                if not _send_bytes(ka_bytes):
                    cancel_event.set()

            try:
                for ev in engine.stream_request(
                    canonical_req,
                    prepared=prepared,
                    cancel_event=cancel_event,
                    keepalive_cb=_keepalive,
                    keepalive_interval_s=cfg.keepalive_interval_s,
                ):
                    if cancel_event.is_set() or _is_socket_closed(getattr(self, "connection", None)):
                        cancel_event.set()
                        return
                    for part in formatter.format_event(ev):
                        if not _send_bytes(part):
                            return
                if not cancel_event.is_set():
                    self._end_sse()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                cancel_event.set()
            except Exception as exc:
                traceback.print_exc()
                try:
                    if anthropic:
                        err_b = (
                            f"event: error\ndata: {json.dumps({'type': 'error', 'error': {'type': 'api_error', 'message': str(exc)}}, ensure_ascii=False)}\n\n"
                        ).encode("utf-8")
                    else:
                        err_b = (
                            f"data: {json.dumps({'error': {'message': str(exc), 'type': 'server_error'}}, ensure_ascii=False)}\n\ndata: [DONE]\n\n"
                        ).encode("utf-8")
                    self._write_http_chunk(err_b)
                    self._end_sse()
                except Exception:
                    pass

        def do_OPTIONS(self):
            self.send_response(204)
            self._add_cors_headers()
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()

        def do_GET(self):
            path = urllib.parse.urlsplit(self.path).path
            headers = self._normalized_headers()

            if path == "/healthz":
                self._send_json(200, {"status": "ok", "model": engine.model_id, "max_seq": engine.max_seq})
                return
            if path == "/health":
                self._send_json(200, engine.get_status_info())
                return

            if not self._check_auth(headers):
                return

            if path in ("/v1/models", "/models"):
                cards = [
                    build_model_card(
                        mid,
                        max_seq=engine.max_seq,
                        dialect_name=engine.dialect.name,
                        memory_mode=engine.memory_mode,
                    )
                    for mid in sorted(allowed_models)
                ]
                self._send_json(200, {"object": "list", "data": cards})
                return

            if path.startswith("/v1/models/"):
                mid = urllib.parse.unquote(path[len("/v1/models/") :])
                if not _model_is_allowed(mid):
                    self._send_error(ModelNotFoundError(mid))
                    return
                self._send_json(
                    200,
                    build_model_card(
                        mid or engine.model_id,
                        max_seq=engine.max_seq,
                        dialect_name=engine.dialect.name,
                        memory_mode=engine.memory_mode,
                    ),
                )
                return

            if path.startswith("/v1/responses/"):
                rid = urllib.parse.unquote(path[len("/v1/responses/") :])
                rec = store.get(rid)
                if rec is None:
                    self._send_error(NotFoundError(f"Response `{rid}` not found."))
                    return
                self._send_json(200, rec[0])
                return

            if path == "/v1/noesis_halo/metrics":
                self._send_json(200, engine.get_halo_metrics())
                return

            if path == "/":
                self._send_json(200, engine.get_status_info())
                return

            self._send_error(NotFoundError(f"Unknown endpoint: GET {path}"))

        def do_DELETE(self):
            path = urllib.parse.urlsplit(self.path).path
            headers = self._normalized_headers()
            if not self._check_auth(headers):
                return
            if path.startswith("/v1/responses/"):
                rid = urllib.parse.unquote(path[len("/v1/responses/") :])
                if not store.delete(rid):
                    self._send_error(NotFoundError(f"Response `{rid}` not found."))
                    return
                self._send_json(200, {"id": rid, "object": "response.deleted", "deleted": True})
                return
            self._send_error(NotFoundError(f"Unknown endpoint: DELETE {path}"))

        def do_POST(self):
            path = urllib.parse.urlsplit(self.path).path
            headers = self._normalized_headers()
            is_anthropic = path in ("/v1/messages", "/messages", "/v1/messages/count_tokens", "/messages/count_tokens")

            if not self._check_auth(headers, anthropic=is_anthropic):
                return

            try:
                if path in ("/v1/reset_cache", "/reset_cache"):
                    engine.reset_cache()
                    store.clear()
                    self._send_json(200, {"status": "cache_reset"})
                    return

                body = self._read_json_body(headers)

                if path == "/v1/noesis_halo/revoke":
                    ent = str(body.get("entity") or "")
                    if not ent:
                        raise InvalidRequestError("entity is required")
                    self._send_json(200, engine.revoke_halo_entity(ent))
                    return

                if path in ("/tokenize", "/v1/tokenize"):
                    if "prompt" in body:
                        prompt_str = str(body.get("prompt") or "")
                        add_sp = bool(body.get("add_special_tokens", False))
                        toks = engine.tok.encode(prompt_str, add_special_tokens=add_sp)
                    elif "messages" in body:
                        creq = parse_openai_chat_request(body, headers=headers)
                        prep = engine.prepare_request(creq, check_context=False)
                        toks = prep.prompt_ids
                    else:
                        raise InvalidRequestError("Either `prompt` or `messages` is required for `/tokenize`.")
                    self._send_json(200, {"tokens": toks, "count": len(toks), "max_model_len": engine.max_seq})
                    return

                if path in ("/detokenize", "/v1/detokenize"):
                    toks = body.get("tokens")
                    if not isinstance(toks, list) or not all(isinstance(x, int) for x in toks):
                        raise InvalidRequestError("`tokens` must be a list of integers.")
                    skip_sp = bool(body.get("skip_special_tokens", False))
                    text = engine.tok.decode(toks, skip_special_tokens=skip_sp)
                    self._send_json(200, {"prompt": text, "text": text})
                    return

                if path in ("/v1/messages/count_tokens", "/messages/count_tokens"):
                    creq = parse_anthropic_messages_request(body, headers=headers)
                    if not _model_is_allowed(creq.requested_model):
                        raise ModelNotFoundError(creq.requested_model)
                    prep = engine.prepare_request(creq, check_context=False)
                    self._send_json(200, {"input_tokens": prep.n_prompt})
                    return

                if path in ("/v1/messages", "/messages"):
                    creq = parse_anthropic_messages_request(body, headers=headers)
                    if not _model_is_allowed(creq.requested_model):
                        raise ModelNotFoundError(creq.requested_model)
                    prep = engine.prepare_request(creq, check_context=True)
                    out_model = creq.requested_model or engine.model_id
                    if creq.stream:
                        fmt = AnthropicStreamFormatter(out_model, prompt_tokens=prep.n_prompt)
                        self._stream_with_formatter(creq, prep, fmt, anthropic=True)
                    else:
                        events = list(engine.stream_request(creq, prepared=prep))
                        self._send_json(200, render_anthropic_messages_response(events, model_id=out_model))
                    return

                if path in ("/v1/responses", "/responses"):
                    creq = parse_openai_responses_request(body, response_store=store, headers=headers)
                    if not _model_is_allowed(creq.requested_model):
                        raise ModelNotFoundError(creq.requested_model)
                    prep = engine.prepare_request(creq, check_context=True)
                    out_model = creq.requested_model or engine.model_id
                    if creq.stream:
                        fmt = OpenAIResponsesStreamFormatter(req=creq, model_id=out_model, response_store=store)
                        self._stream_with_formatter(creq, prep, fmt, anthropic=False)
                    else:
                        events = list(engine.stream_request(creq, prepared=prep))
                        self._send_json(
                            200,
                            render_openai_responses_response(events, req=creq, model_id=out_model, response_store=store),
                        )
                    return

                if path in ("/v1/completions", "/completions"):
                    creq = parse_openai_completions_request(body, headers=headers)
                    if not _model_is_allowed(creq.requested_model):
                        raise ModelNotFoundError(creq.requested_model)
                    prep = engine.prepare_request(creq, check_context=True)
                    out_model = creq.requested_model or engine.model_id
                    if creq.stream:
                        fmt = OpenAICompletionsStreamFormatter(
                            out_model,
                            echo_text=prep.echo_text,
                            include_usage=creq.include_usage,
                            want_logprobs=creq.sampling.logprobs,
                        )
                        self._stream_with_formatter(creq, prep, fmt, anthropic=False)
                    else:
                        events = list(engine.stream_request(creq, prepared=prep))
                        self._send_json(
                            200,
                            render_openai_completions_response(
                                events,
                                model_id=out_model,
                                echo_text=prep.echo_text,
                                want_logprobs=creq.sampling.logprobs,
                            ),
                        )
                    return

                if path in ("/v1/chat/completions", "/chat/completions"):
                    creq = parse_openai_chat_request(
                        body,
                        headers=headers,
                        default_reasoning_format=cfg.reasoning_format,
                    )
                    if not _model_is_allowed(creq.requested_model):
                        raise ModelNotFoundError(creq.requested_model)
                    prep = engine.prepare_request(creq, check_context=True)
                    out_model = engine.model_id
                    rfmt = creq.reasoning_format or cfg.reasoning_format
                    if creq.stream:
                        fmt = OpenAIChatStreamFormatter(
                            out_model,
                            reasoning_format=rfmt,
                            include_usage=creq.include_usage,
                            want_logprobs=creq.sampling.logprobs,
                        )
                        self._stream_with_formatter(creq, prep, fmt, anthropic=False)
                    else:
                        events = list(engine.stream_request(creq, prepared=prep))
                        self._send_json(
                            200,
                            render_openai_chat_response(
                                events,
                                model_id=out_model,
                                reasoning_format=rfmt,
                                want_logprobs=creq.sampling.logprobs,
                            ),
                        )
                    return

                raise NotFoundError(f"Unknown endpoint: POST {path}")

            except GatewayError as err:
                self._send_error(err, anthropic=is_anthropic)
            except Exception as exc:
                traceback.print_exc()
                self._send_error(
                    GatewayError(str(exc), status_code=500, error_type="server_error"),
                    anthropic=is_anthropic,
                )

    return GatewayHandler
