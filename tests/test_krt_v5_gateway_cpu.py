"""
Kumiko Runtime (krt) v5 — Universal Multi-Protocol Gateway & Prefix Pool CPU Suite
====================================================================================
Runs 100% CPU-only (`CUDA_VISIBLE_DEVICES=-1`) over loopback HTTP/1.1 (`127.0.0.1:0`):
  1. Muse-Glimmer `chat_template.jinja` edge-case normalization (orphaned tool, multipart,
     `tool_choice`, `response_format`).
  2. `IncrementalMuseParser` & `HermesQwenDialect` streaming parity, UTF-8 multibyte safety,
     zero-leak `<atem:...>` holdback, public-only stop sequences, truncated tool recovery.
  3. Deterministic sampling (`seed`, `min_p`, `repetition`/`presence`/`frequency` penalties, `logprobs`).
  4. Zero-VRAM `PagedPrefixPool` stress/fuzz test (30K primary + ephemeral side requests ->
     0 evictions, COW tail safety, 500-step randomized invariant verification).
  5. Live HTTP/1.1 + Chunked SSE end-to-end tests across Pi (`/v1/chat/completions`),
     Claude Code (`/v1/messages`, `/v1/messages/count_tokens`, `"prompt is too long"` 400),
     Codex CLI (`/v1/responses`, `previous_response_id`, `GET/DELETE`, `gzip`, `chunked`),
     `lm-eval` (`/v1/completions` + `echo` + `logprobs`), CORS `OPTIONS`, API-key auth,
     `--print-client-config`, and mid-stream client disconnect cancellation.
"""
from __future__ import annotations

import gzip
import http.client
import json
import os
import random
import socket
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from krt.gateway.dialects import (
    GenericChatDialect,
    HermesQwenDialect,
    IncrementalMuseParser,
    MessageNormalizer,
    MuseAtemDialect,
    resolve_dialect,
)
from krt.gateway.http_server import create_gateway_handler
from krt.gateway.protocols.admin_meta import SUPPORTED_CLIENT_HARNESSES, render_client_config
from krt.gateway.protocols.openai_chat import render_openai_chat_response
from krt.gateway.sampling import compute_token_logprob, sample_next_token
from krt.gateway.types import (
    CanonicalMessage,
    CanonicalRequest,
    CanonicalTool,
    ContextLengthExceededError,
    FinishEvent,
    GatewayConfig,
    PrefillComplete,
    PreparedPrompt,
    ResponseFormat,
    StreamEvent,
    ToolChoice,
    UsageTelemetry,
)
from krt.krt_prefix_pool import PagedPrefixPool
from krt.serve_pclq_openai import _StandaloneSelftestTokenizer, parse_muse_agent_output


class _ByteChatTokenizer(_StandaloneSelftestTokenizer):
    """Dependency-free byte-level tokenizer supporting `apply_chat_template` for CPU gateway tests."""

    eos_token_id = 200001
    bos_token_id = 200000

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        reasoning_effort: str = "medium",
        response_format: dict[str, Any] | None = None,
        **kwargs,
    ) -> str:
        parts: list[str] = [f"<|start|>system<|message|>effort={reasoning_effort}"]
        if tools:
            names = [
                (t.get("function") or t).get("name", "")
                for t in tools
                if isinstance(t, dict)
            ]
            parts.append("TOOLS=" + ",".join(names))
        if response_format:
            parts.append("RF=" + json.dumps(response_format, sort_keys=True))
        parts.append("<|eot|>")
        for m in messages:
            role = m.get("role", "user")
            name = m.get("name", "")
            content = m.get("content", "")
            hdr = f"{role} {name}".strip()
            parts.append(f"<|start|>{hdr}<|message|>{content}<|eot|>")
        if add_generation_prompt:
            parts.append("<|start|>assistant")
        out = "".join(parts)
        return self.encode(out) if tokenize else out


class _FakeGatewayEngine:
    """CPU-only deterministic fake engine exercising the exact live streaming HTTP gateway."""

    def __init__(self, *, max_seq: int = 2048, min_output_headroom: int = 64):
        self.model_id = "muse-pclq-test"
        self.max_seq = max_seq
        self.min_output_headroom = min_output_headroom
        self.memory_mode = "full"
        self.tok = _ByteChatTokenizer()
        self.dialect = MuseAtemDialect()
        self.prefix_pool = PagedPrefixPool(max_pages=max_seq // 16, ephemeral_side_threshold=256, hot_session_threshold=512)
        self.last_prepared: PreparedPrompt | None = None
        self.last_request: CanonicalRequest | None = None
        self.next_script: str | None = None
        self.slow_delay_s: float = 0.0
        self.cancel_observed = threading.Event()
        self.calls = 0

    def prepare_request(self, req: CanonicalRequest, *, check_context: bool = True) -> PreparedPrompt:
        if req.protocol == "openai_completions" and req.raw_prompt is not None:
            if isinstance(req.raw_prompt, list):
                pids = list(req.raw_prompt)
                echo_txt = self.tok.decode(pids, skip_special_tokens=False) if req.echo else ""
            else:
                pids = self.tok.encode(str(req.raw_prompt), add_special_tokens=False)
                echo_txt = str(req.raw_prompt) if req.echo else ""
            prep = PreparedPrompt(
                prompt_ids=pids,
                n_prompt=len(pids),
                effort="medium",
                tools_openai=None,
                messages_normalized=[],
                raw_mode=True,
                echo_text=echo_txt,
            )
        else:
            _, pids, effort, tools_oai, msgs_norm = self.dialect.render_prompt(req, self.tok)
            prep = PreparedPrompt(
                prompt_ids=pids,
                n_prompt=len(pids),
                effort=effort,
                tools_openai=tools_oai,
                messages_normalized=msgs_norm,
                raw_mode=False,
                echo_text="",
            )
        if check_context and prep.n_prompt > self.max_seq - self.min_output_headroom:
            raise ContextLengthExceededError(
                f"Maximum context length is {self.max_seq} (min_output_headroom={self.min_output_headroom}); got {prep.n_prompt}.",
                prompt_tokens=prep.n_prompt,
                max_seq=self.max_seq,
                min_headroom=self.min_output_headroom,
            )
        self.last_request = req
        self.last_prepared = prep
        return prep

    def stream_request(
        self,
        req: CanonicalRequest,
        *,
        prepared: PreparedPrompt | None = None,
        cancel_event: threading.Event | None = None,
        keepalive_cb=None,
        keepalive_interval_s: float = 2.0,
    ) -> Iterator[StreamEvent]:
        if prepared is None:
            prepared = self.prepare_request(req, check_context=True)
        self.calls += 1
        lease = self.prefix_pool.acquire(prepared.prompt_ids, max_new_tokens=req.sampling.max_tokens)
        lcp = lease.lcp_tokens
        emitted: list[int] = []
        cancelled = False
        lease_released = False
        try:
            yield PrefillComplete(prompt_tokens=prepared.n_prompt, cached_tokens=lcp, prefill_ms=1.2)

            script = self.next_script
            if script is None:
                if prepared.raw_mode:
                    script = " world!"
                elif prepared.tools_openai:
                    script = (
                        ' to=self<|message|>Plan tool call.<|eom|>'
                        '<|start|>assistant to=commentary<|message|>Running tool.<|eom|>'
                        '<|start|>assistant to=read<|message|>'
                        '<atem:function_calls><atem:invoke name="read">'
                        '<atem:parameter name="path">README.md</atem:parameter>'
                        '<atem:parameter name="limit">10</atem:parameter>'
                        '</atem:invoke></atem:function_calls><|eot|>'
                    )
                else:
                    script = (
                        ' to=self<|message|>Internal thought.<|eom|>'
                        '<|start|>assistant to=user<|message|>Hello 日本語 OK!<|eot|>'
                    )

            gen_ids = self.tok.encode(script, add_special_tokens=False)
            parser = self.dialect.create_parser(
                self.tok,
                tools_openai=prepared.tools_openai,
                stop_sequences=req.sampling.stop,
                raw_mode=prepared.raw_mode,
            )

            for tid in gen_ids[: req.sampling.max_tokens]:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    self.cancel_observed.set()
                    break
                if self.slow_delay_s > 0.0:
                    time.sleep(self.slow_delay_s)
                    if keepalive_cb is not None:
                        keepalive_cb()
                    if cancel_event is not None and cancel_event.is_set():
                        cancelled = True
                        self.cancel_observed.set()
                        break
                lp = None
                if req.sampling.logprobs:
                    logits = torch.full((256,), -5.0)
                    logits[tid % 256] = 2.0
                    logits[(tid + 1) % 256] = 0.5
                    lp = compute_token_logprob(logits, tid % 256, self.tok, top_logprobs=req.sampling.top_logprobs)
                emitted.append(tid)
                for ev in parser.feed_token(tid, logprob=lp):
                    yield ev
                if parser.stop_triggered:
                    break

            for ev in parser.finish():
                yield ev

            self.prefix_pool.commit(lease, prepared.prompt_ids + emitted[:-1])
            lease_released = True
            self.prefix_pool.verify_invariants()
        except GeneratorExit:
            self.cancel_observed.set()
            if not lease_released:
                self.prefix_pool.abort(lease, valid_prefix_ids=prepared.prompt_ids + emitted[:-1])
                lease_released = True
                self.prefix_pool.verify_invariants()
            raise
        finally:
            if not lease_released:
                self.prefix_pool.abort(lease)
                self.prefix_pool.verify_invariants()

        if cancelled:
            reason = "cancelled"
        elif parser.tool_call_count > 0:
            reason = "tool_calls"
        elif parser.stop_triggered:
            reason = "stop_sequence"
        elif emitted and emitted[-1] == 200001:
            reason = "stop"
        elif len(emitted) >= req.sampling.max_tokens and len(gen_ids) > req.sampling.max_tokens:
            reason = "length"
        else:
            reason = "stop"

        usage = UsageTelemetry(
            prompt_tokens=prepared.n_prompt,
            completion_tokens=len(emitted),
            total_tokens=prepared.n_prompt + len(emitted),
            cached_tokens=lcp,
            reasoning_tokens=parser.reasoning_token_count,
            prefill_tok_s=1000.0,
            decode_tok_s=100.0,
        )
        yield FinishEvent(reason=reason, stop_sequence=parser.matched_stop, usage=usage)

    def reset_cache(self) -> None:
        self.prefix_pool.reset()

    def get_speed_stats(self) -> dict[str, Any]:
        return {"n_requests": self.calls}

    def get_halo_metrics(self) -> dict[str, Any]:
        return {"enabled": False, "memory_mode": self.memory_mode}

    def revoke_halo_entity(self, entity: str) -> dict[str, Any]:
        return {"enabled": False, "entity": entity, "revoked": 0}

    def get_status_info(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "engine": "kumiko-runtime-v5-fake",
            "model": self.model_id,
            "max_seq": self.max_seq,
            "prefix_pool": self.prefix_pool.stats(),
        }


def test_muse_jinja_edge_cases() -> None:
    msgs = [
        CanonicalMessage(role="system", content=[{"type": "text", "text": "Sys A"}]),
        CanonicalMessage(role="developer", content="Dev B"),
        CanonicalMessage(role="tool", content=[{"type": "text", "text": "orphan output"}], tool_call_id="call_compacted_123"),
        CanonicalMessage(role="tool", content="orphan no id"),
        CanonicalMessage(role="user", content="Hi"),
    ]
    tools = [
        CanonicalTool(name="read", description="Read file", parameters={"type": "object", "properties": {"path": {"type": "string"}}}),
        CanonicalTool(name="bash", description="Run shell", parameters={"type": "object", "properties": {"cmd": {"type": "string"}}}),
    ]
    norm, eff_tools = MessageNormalizer.normalize(
        msgs,
        tools=tools,
        tool_choice=ToolChoice(mode="function", name="read"),
        parallel_tool_calls=False,
        response_format=ResponseFormat(type="json_object"),
    )
    assert norm[0]["role"] == "system"
    assert "Sys A" in norm[0]["content"] and "Dev B" in norm[0]["content"]
    assert "MUST invoke the tool `read`" in norm[0]["content"]
    assert "at most ONE tool call" in norm[0]["content"]
    assert "valid JSON object" in norm[0]["content"]
    assert eff_tools is not None and len(eff_tools) == 1 and eff_tools[0]["function"]["name"] == "read"
    assert norm[1]["role"] == "tool" and norm[1]["name"] == "call_compacted_123"
    assert norm[2]["role"] == "tool" and norm[2]["name"] == "tool"

    # tool_choice="none" removes all tools
    _, none_tools = MessageNormalizer.normalize(msgs, tools=tools, tool_choice=ToolChoice(mode="none"))
    assert none_tools is None

    # Validate directly against real Muse-Glimmer chat_template.jinja via HF AutoTokenizer if present on disk
    model_dir = Path(r"D:\models\Muse-Glimmer-1.5-30B")
    if (model_dir / "chat_template.jinja").is_file():
        from transformers import AutoTokenizer
        real_tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)
        rendered = real_tok.apply_chat_template(
            norm,
            tools=eff_tools,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort="high",
            response_format={"type": "json_schema", "json_schema": {"name": "ans", "schema": {"type": "object"}}},
        )
        assert '<tool_output name="call_compacted_123">' in rendered
        assert '<tool_output name="tool">' in rendered
        assert "adhere to the following json schema:" in rendered
        assert "Reasoning strength: 256." in rendered
    print("  [1/6 MESSAGE NORMALIZER & REAL MUSE JINJA] PASS!", flush=True)


def test_incremental_parsers_and_dialects() -> None:
    tok = _ByteChatTokenizer()
    tools = [
        {"type": "function", "function": {"name": "read", "parameters": {"properties": {"path": {"type": "string"}, "limit": {"type": "integer"}, "ok": {"type": "boolean"}}}}}
    ]

    # 1. Exact parity + UTF-8 multibyte + zero-leak <atem:function_calls>
    sample = (
        ' to=self<|message|>思考中: STOP_HERE は無視される。<|eom|>'
        '<|start|>assistant to=commentary<|message|>確認します🚀<|eom|>'
        '<|start|>assistant to=read<|message|>'
        '<atem:function_calls><atem:invoke name="read">'
        '<atem:parameter name="path">日本語.txt</atem:parameter>'
        '<atem:parameter name="limit">42</atem:parameter>'
        '<atem:parameter name="ok">true</atem:parameter>'
        '</atem:invoke></atem:function_calls><|eot|>'
    )
    ids = tok.encode(sample, add_special_tokens=False)
    legacy = parse_muse_agent_output(ids, tok, tools=tools)

    parser = IncrementalMuseParser(tok, tools_openai=tools, stop_sequences=["STOP_HERE"])
    evts: list[StreamEvent] = []
    for tid in ids:
        step_evts = parser.feed_token(tid)
        for ev in step_evts:
            # Verify zero UTF-8 replacement chars and zero `<atem:` leaks mid-stream
            if hasattr(ev, "text"):
                assert "\ufffd" not in ev.text, f"Split UTF-8 emitted: {ev.text!r}"
                assert "<atem:" not in ev.text, f"Raw <atem: leaked: {ev.text!r}"
        evts.extend(step_evts)
    evts.extend(parser.finish())

    assert not parser.stop_triggered, "Stop sequence inside to=self must NOT trigger!"
    resp = render_openai_chat_response(evts, model_id="m")
    msg = resp["choices"][0]["message"]
    assert msg["reasoning_content"] == legacy["reasoning_content"]
    assert msg["content"] == legacy["content"]
    assert len(msg["tool_calls"]) == 1
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"path": "日本語.txt", "limit": 42, "ok": True}

    # 2. Public-only stop sequence triggers cleanly
    stop_sample = ' to=self<|message|>STOP_NOW inside self<|eom|><|start|>assistant to=user<|message|>Hello world STOP_NOW trailing<|eot|>'
    p2 = IncrementalMuseParser(tok, stop_sequences=["STOP_NOW"])
    ev2: list[StreamEvent] = []
    for tid in tok.encode(stop_sample, add_special_tokens=False):
        ev2.extend(p2.feed_token(tid))
        if p2.stop_triggered:
            break
    ev2.extend(p2.finish())
    assert p2.stop_triggered and p2.matched_stop == "STOP_NOW"
    r2 = render_openai_chat_response(ev2, model_id="m")
    assert r2["choices"][0]["message"]["content"] == "Hello world"

    # 3. Truncated <atem:invoke> recovery
    trunc_sample = ' to=read<|message|><atem:function_calls><atem:invoke name="read"><atem:parameter name="path">abc'
    p3 = IncrementalMuseParser(tok, tools_openai=tools)
    for tid in tok.encode(trunc_sample, add_special_tokens=False):
        p3.feed_token(tid)
    p3.finish()
    assert p3.truncated_tool_block is True

    # 4. Hermes / Qwen dialect (`<think>` + `<tool_call>`)
    hd = HermesQwenDialect()
    hp = hd.create_parser(tok)
    h_sample = '<think>Step 1</think>Done.<tool_call>{"name":"ls","arguments":{"dir":"/tmp"}}</tool_call>'
    h_evts: list[StreamEvent] = []
    for tid in tok.encode(h_sample, add_special_tokens=False):
        h_evts.extend(hp.feed_token(tid))
    h_evts.extend(hp.finish())
    hr = render_openai_chat_response(h_evts, model_id="qwen")
    hm = hr["choices"][0]["message"]
    assert hm["reasoning_content"] == "Step 1"
    assert hm["content"] == "Done."
    assert len(hm["tool_calls"]) == 1 and hm["tool_calls"][0]["function"]["name"] == "ls"
    assert json.loads(hm["tool_calls"][0]["function"]["arguments"]) == {"dir": "/tmp"}

    # Auto-dialect resolution check
    assert isinstance(resolve_dialect("auto", tok), MuseAtemDialect)
    assert isinstance(resolve_dialect("generic_chat", tok), GenericChatDialect)
    print("  [2/6 INCREMENTAL PARSERS & MULTI-DIALECTS] PASS!", flush=True)


def test_sampling_penalties_and_logprobs() -> None:
    tok = _ByteChatTokenizer()
    logits = torch.tensor([1.0, 2.5, 2.4, 2.3, -1.0, -5.0], dtype=torch.float32)

    # Seed determinism
    g1 = torch.Generator().manual_seed(12345)
    g2 = torch.Generator().manual_seed(12345)
    seq1 = [sample_next_token(logits, temperature=0.9, top_p=0.95, generator=g1) for _ in range(12)]
    seq2 = [sample_next_token(logits, temperature=0.9, top_p=0.95, generator=g2) for _ in range(12)]
    assert seq1 == seq2

    # Penalties suppress repeated argmax token (1) -> picks token (2)
    t_base = sample_next_token(logits, temperature=0.0)
    assert t_base == 1
    t_pen = sample_next_token(logits, temperature=0.0, token_counts={1: 3}, repetition_penalty=1.5, frequency_penalty=0.5)
    assert t_pen == 2

    # min_p filters low-prob tokens cleanly
    skew = torch.tensor([10.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    g3 = torch.Generator().manual_seed(7)
    for _ in range(10):
        assert sample_next_token(skew, temperature=1.0, min_p=0.5, generator=g3) == 0

    # Exact logprobs parity against torch.log_softmax
    lp = compute_token_logprob(logits, 1, tok, top_logprobs=3)
    ref = torch.log_softmax(logits, dim=-1)
    assert abs(lp.logprob - float(ref[1].item())) < 1e-6
    assert len(lp.top_logprobs) == 3
    assert abs(lp.top_logprobs[0]["logprob"] - float(ref[1].item())) < 1e-6
    print("  [3/6 SAMPLING (SEED / MIN_P / PENALTIES / LOGPROBS)] PASS!", flush=True)


def test_paged_prefix_pool_stress_and_fuzz() -> None:
    # 1. Realistic 30K primary session + 10 interleaved 150-token side requests (Claude Code workload)
    max_pages = 2560  # 40,960 tokens
    pool = PagedPrefixPool(max_pages=max_pages, ephemeral_side_threshold=512, hot_session_threshold=4096)
    primary = list(range(1000, 31000))  # 30,000 tokens = 1875 pages
    l_main = pool.acquire(primary, max_new_tokens=2048)
    pool.verify_invariants()
    assert l_main.ephemeral is False
    pool.commit(l_main, primary + [99999] * 64)
    pool.verify_invariants()
    assert pool.total_evictions == 0

    # Interleave 10 unrelated short side requests with huge max_tokens=16384!
    for i in range(10):
        side_prompt = [800000 + i * 1000 + j for j in range(150)]
        l_side = pool.acquire(side_prompt, max_new_tokens=16384)
        assert l_side.ephemeral is True and l_side.lcp_tokens == 0
        # Verify writable pages are strictly disjoint from committed pages
        pool.verify_invariants()
        pool.commit(l_side, side_prompt + [777] * 30)
        pool.verify_invariants()
    assert pool.total_evictions == 0, f"Expected 0 evictions on side requests, got {pool.total_evictions}"
    assert pool.total_ephemeral_bypasses == 10

    # Primary continuation MUST achieve 100% page-aligned prefix hit!
    primary_next = primary + [99999] * 64 + [42, 43, 44]
    l_main2 = pool.acquire(primary_next, max_new_tokens=1024)
    expected_lcp = ((len(primary) + 64) // 16) * 16
    assert l_main2.lcp_tokens == expected_lcp, (l_main2.lcp_tokens, expected_lcp)
    assert (l_main2.lcp_tokens / len(primary_next)) >= 0.999
    pool.commit(l_main2, primary_next + [55] * 32)
    pool.verify_invariants()

    # 2. Branching COW mid-page safety (fresh pool with no hot 30K session triggering ephemeral bypass)
    cow_pool = PagedPrefixPool(max_pages=64, ephemeral_side_threshold=512, hot_session_threshold=4096)
    shared = list(range(1, 100))
    la = cow_pool.acquire(shared + [10] * 40, max_new_tokens=32)
    cow_pool.commit(la, shared + [10] * 40)
    lb = cow_pool.acquire(shared + [20] * 40, max_new_tokens=32)
    assert lb.lcp_tokens == (len(shared) // 16) * 16  # 96 tokens shared cleanly
    assert set(lb.writable_pages).isdisjoint(set(lb.block_table[: lb.lcp_pages]))
    cow_pool.commit(lb, shared + [20] * 40)
    cow_pool.verify_invariants()

    # 3. 500-step randomized fuzz test on tiny constrained pool (32 pages = 512 tokens)
    rng = random.Random(2027)
    small = PagedPrefixPool(max_pages=32, ephemeral_side_threshold=48, hot_session_threshold=128)
    branches = [
        [100 + i for i in range(rng.randint(20, 220))]
        for _ in range(6)
    ]
    for step in range(500):
        base = list(rng.choice(branches))
        if rng.random() < 0.5:
            base = base + [rng.randint(1, 50) for _ in range(rng.randint(1, 40))]
        if len(base) > 400:
            base = base[:400]
        max_new = min(64, 512 - len(base))
        lease = small.acquire(base, max_new_tokens=max_new)
        # Verify Theorem 26 invariant explicitly on every lease
        prefix_phys = lease.block_table[: lease.lcp_pages]
        assert len(set(lease.writable_pages)) == len(lease.writable_pages)
        assert set(lease.writable_pages).isdisjoint(set(prefix_phys))
        small.verify_invariants()

        # Grow lazily mid-decode
        gen_len = rng.randint(1, max(1, max_new))
        if len(base) + gen_len > lease.capacity_tokens:
            small.ensure_capacity(lease, len(base) + gen_len, grow_pages=4)
            small.verify_invariants()

        if rng.random() < 0.15:
            small.abort(lease, valid_prefix_ids=base[: rng.randint(0, len(base))])
        else:
            small.commit(lease, base + [rng.randint(1, 50) for _ in range(gen_len)])
        small.verify_invariants()

    print("  [4/6 PAGED PREFIX POOL (30K+EPHEMERAL, COW & 500-STEP FUZZ)] PASS!", flush=True)


def _http_req(
    port: int,
    method: str,
    path: str,
    *,
    body: bytes | dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    compress_gzip: bool = False,
) -> tuple[int, dict[str, str], bytes]:
    hdrs = dict(headers or {})
    raw: bytes | None = None
    if isinstance(body, dict):
        raw = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    elif isinstance(body, bytes):
        raw = body
    if raw is not None and compress_gzip:
        raw = gzip.compress(raw)
        hdrs["Content-Encoding"] = "gzip"
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=raw, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status, {k.lower(): v for k, v in r.headers.items()}, r.read()
    except urllib.error.HTTPError as e:
        return e.code, {k.lower(): v for k, v in e.headers.items()}, e.read()


def _parse_sse_events(raw: bytes) -> list[tuple[str | None, str]]:
    text = raw.decode("utf-8")
    events: list[tuple[str | None, str]] = []
    cur_event: str | None = None
    cur_data: list[str] = []
    for line in text.splitlines():
        if line == "":
            if cur_data:
                events.append((cur_event, "\n".join(cur_data)))
                cur_event = None
                cur_data = []
        elif line.startswith(":"):
            continue
        elif line.startswith("event:"):
            cur_event = line[6:].strip()
        elif line.startswith("data:"):
            cur_data.append(line[5:].strip())
    if cur_data:
        events.append((cur_event, "\n".join(cur_data)))
    return events


def test_live_http_multi_protocol_gateway() -> None:
    engine = _FakeGatewayEngine(max_seq=1024, min_output_headroom=64)
    cfg = GatewayConfig(
        api_key="test-secret-key",
        accept_any_model=True,
        model_aliases=["claude-sonnet-4-5", "gpt-5"],
        keepalive_interval_s=0.1,
    )
    handler_cls = create_gateway_handler(engine, cfg, bind_host="127.0.0.1")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()

    try:
        auth_oai = {"Authorization": "Bearer test-secret-key"}
        auth_ant = {"x-api-key": "test-secret-key", "anthropic-version": "2023-06-01"}

        # 1. Health, CORS OPTIONS, Auth rejection, Models, Tokenize/Detokenize
        st, hdrs, raw = _http_req(port, "GET", "/healthz")
        assert st == 200 and json.loads(raw)["status"] == "ok"

        st, hdrs, raw = _http_req(port, "OPTIONS", "/v1/chat/completions")
        assert st == 204 and hdrs.get("access-control-allow-origin") == "*"

        st, _, _ = _http_req(port, "GET", "/v1/models")
        assert st == 401

        st, _, raw = _http_req(port, "GET", "/v1/models", headers=auth_oai)
        assert st == 200
        mids = {m["id"] for m in json.loads(raw)["data"]}
        assert {"muse-pclq-test", "claude-sonnet-4-5", "gpt-5"} <= mids

        st, _, raw = _http_req(port, "GET", "/v1/models/muse-pclq-test", headers=auth_oai)
        assert st == 200 and json.loads(raw)["max_model_len"] == 1024

        st, _, raw = _http_req(port, "POST", "/tokenize", body={"prompt": "abc"}, headers=auth_oai)
        assert st == 200 and json.loads(raw)["tokens"] == [97, 98, 99]
        st, _, raw = _http_req(port, "POST", "/detokenize", body={"tokens": [97, 98, 99]}, headers=auth_oai)
        assert st == 200 and json.loads(raw)["text"] == "abc"

        # 2. Pi / OpenAI Chat Completions (JSON + Live SSE + reasoning_format + 400 overflow)
        st, _, raw = _http_req(
            port,
            "POST",
            "/v1/chat/completions",
            body={
                "model": "muse-pclq-test",
                "messages": [{"role": "developer", "content": "Be brief"}, {"role": "user", "content": "Hi"}],
                "reasoning_format": "think_tag",
            },
            headers=auth_oai,
        )
        assert st == 200
        j = json.loads(raw)
        assert "<think>\nInternal thought.\n</think>\nHello 日本語 OK!" == j["choices"][0]["message"]["content"]

        st, hdrs, raw = _http_req(
            port,
            "POST",
            "/v1/chat/completions",
            body={
                "model": "muse-pclq-test",
                "messages": [{"role": "user", "content": "Read file"}],
                "tools": [{"type": "function", "function": {"name": "read", "parameters": {"properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}}}}],
                "stream": True,
                "stream_options": {"include_usage": True},
            },
            headers=auth_oai,
        )
        assert st == 200 and "text/event-stream" in hdrs.get("content-type", "")
        sse_evts = _parse_sse_events(raw)
        assert sse_evts[-1][1] == "[DONE]"
        chunks = [json.loads(d) for _, d in sse_evts[:-1]]
        assert any("reasoning_content" in (c["choices"][0]["delta"] if c["choices"] else {}) for c in chunks)
        assert any("tool_calls" in (c["choices"][0]["delta"] if c["choices"] else {}) for c in chunks)
        assert any(c.get("usage", {}).get("prompt_tokens", 0) > 0 for c in chunks)

        # Overflow returns clean HTTP 400 BEFORE SSE headers!
        st, _, raw = _http_req(
            port,
            "POST",
            "/v1/chat/completions",
            body={"model": "muse-pclq-test", "messages": [{"role": "user", "content": "x" * 1200}], "stream": True},
            headers=auth_oai,
        )
        assert st == 400 and json.loads(raw)["error"]["code"] == "context_length_exceeded"

        # 3. Claude Code / Anthropic Messages API (non-stream + SSE + count_tokens + "prompt is too long" 400)
        ant_body = {
            "model": "claude-sonnet-4-5",
            "max_tokens": 256,
            "system": [{"type": "text", "text": "You are Claude Code.", "cache_control": {"type": "ephemeral"}}],
            "thinking": {"type": "enabled", "budget_tokens": 16000},
            "tools": [{"name": "read", "description": "Read a file", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}}}],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Inspect README.md"}]},
                {"role": "assistant", "content": [{"type": "thinking", "thinking": "Checking."}, {"type": "tool_use", "id": "toolu_1", "name": "read", "input": {"path": "a.py"}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "missing", "is_error": True}, {"type": "text", "text": "Try README.md"}]},
            ],
        }
        st, _, raw = _http_req(port, "POST", "/v1/messages/count_tokens", body=ant_body, headers=auth_ant)
        assert st == 200 and json.loads(raw)["input_tokens"] > 20

        st, _, raw = _http_req(port, "POST", "/v1/messages", body=ant_body, headers=auth_ant)
        assert st == 200
        am = json.loads(raw)
        assert am["type"] == "message" and am["stop_reason"] == "tool_use"
        kinds = [b["type"] for b in am["content"]]
        assert kinds == ["thinking", "text", "tool_use"], kinds
        assert am["content"][2]["input"] == {"path": "README.md", "limit": 10}
        assert engine.last_prepared is not None and engine.last_prepared.effort == "high"
        assert any("[Error] missing" in str(m.get("content")) for m in engine.last_prepared.messages_normalized)

        # Anthropic live SSE
        st, hdrs, raw = _http_req(port, "POST", "/v1/messages", body={**ant_body, "stream": True}, headers=auth_ant)
        assert st == 200 and "text/event-stream" in hdrs.get("content-type", "")
        ant_sse = _parse_sse_events(raw)
        ev_names = [en for en, _ in ant_sse]
        assert "message_start" in ev_names and "content_block_start" in ev_names
        assert "content_block_delta" in ev_names and "message_delta" in ev_names and "message_stop" in ev_names
        delta_types = {json.loads(d)["delta"]["type"] for en, d in ant_sse if en == "content_block_delta"}
        assert {"thinking_delta", "text_delta", "input_json_delta"} <= delta_types

        # Anthropic overflow error contract ("prompt is too long")
        st, _, raw = _http_req(
            port,
            "POST",
            "/v1/messages",
            body={"model": "claude-sonnet-4-5", "max_tokens": 64, "messages": [{"role": "user", "content": "y" * 1200}]},
            headers=auth_ant,
        )
        assert st == 400
        err_j = json.loads(raw)
        assert err_j["type"] == "error" and "prompt is too long" in err_j["error"]["message"]

        # 4. OpenAI Codex CLI / Responses API (non-stream + gzip + chunked + previous_response_id + GET/DELETE + SSE)
        resp_body = {
            "model": "gpt-5",
            "instructions": "Be a coding agent.",
            "reasoning": {"effort": "xhigh"},
            "tools": [{"type": "function", "name": "read", "description": "Read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}}}],
            "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Read README"}]}],
        }
        # Send with Content-Encoding: gzip!
        st, _, raw = _http_req(port, "POST", "/v1/responses", body=resp_body, headers=auth_oai, compress_gzip=True)
        assert st == 200
        r1 = json.loads(raw)
        assert r1["object"] == "response" and r1["status"] == "completed"
        fc_items = [it for it in r1["output"] if it["type"] == "function_call"]
        assert len(fc_items) == 1 and fc_items[0]["name"] == "read"
        rid = r1["id"]

        # GET /v1/responses/{id}
        st, _, raw = _http_req(port, "GET", f"/v1/responses/{rid}", headers=auth_oai)
        assert st == 200 and json.loads(raw)["id"] == rid

        # Chain Turn 2 via previous_response_id + Transfer-Encoding: chunked + SSE!
        turn2_payload = json.dumps({
            "model": "gpt-5",
            "previous_response_id": rid,
            "stream": True,
            "input": [
                {"type": "function_call_output", "call_id": fc_items[0]["call_id"], "output": "# Readme content"},
                {"type": "message", "role": "user", "content": "Summarize"},
            ],
        }).encode("utf-8")
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
        conn.putrequest("POST", "/v1/responses")
        conn.putheader("Authorization", "Bearer test-secret-key")
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Transfer-Encoding", "chunked")
        conn.endheaders()
        half = len(turn2_payload) // 2
        for piece in (turn2_payload[:half], turn2_payload[half:]):
            conn.send(f"{len(piece):x}\r\n".encode("ascii") + piece + b"\r\n")
        conn.send(b"0\r\n\r\n")
        http_r = conn.getresponse()
        raw_sse2 = http_r.read()
        conn.close()
        assert http_r.status == 200
        rsse = _parse_sse_events(raw_sse2)
        rev_names = [en for en, _ in rsse]
        assert "response.created" in rev_names and "response.output_text.delta" in rev_names and "response.completed" in rev_names
        assert engine.last_prepared is not None and any("# Readme content" in str(m.get("content")) for m in engine.last_prepared.messages_normalized)

        # DELETE /v1/responses/{id}
        st, _, raw = _http_req(port, "DELETE", f"/v1/responses/{rid}", headers=auth_oai)
        assert st == 200 and json.loads(raw)["deleted"] is True
        st, _, _ = _http_req(port, "GET", f"/v1/responses/{rid}", headers=auth_oai)
        assert st == 404

        # 5. Legacy /v1/completions + echo + logprobs + SSE
        st, _, raw = _http_req(
            port,
            "POST",
            "/v1/completions",
            body={"model": "muse-pclq-test", "prompt": "Hello", "echo": True, "logprobs": 2, "max_tokens": 16},
            headers=auth_oai,
        )
        assert st == 200
        cmpl = json.loads(raw)
        assert cmpl["choices"][0]["text"] == "Hello world!"
        assert len(cmpl["choices"][0]["logprobs"]["tokens"]) > 0
        assert len(cmpl["choices"][0]["logprobs"]["top_logprobs"][0]) == 2

        st, _, raw = _http_req(
            port,
            "POST",
            "/v1/completions",
            body={"model": "muse-pclq-test", "prompt": "Hello", "stream": True, "max_tokens": 16},
            headers=auth_oai,
        )
        assert st == 200 and b"data: [DONE]" in raw

        # 6. Mid-stream client disconnect cancellation
        engine.next_script = " to=user<|message|>" + ("A" * 120) + "<|eot|>"
        engine.slow_delay_s = 0.03
        engine.cancel_observed.clear()
        s = socket.create_connection(("127.0.0.1", port), timeout=10)
        body_bytes = json.dumps({
            "model": "muse-pclq-test",
            "messages": [{"role": "user", "content": "Stream long"}],
            "stream": True,
            "max_tokens": 120,
        }).encode("utf-8")
        req_raw = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            f"Authorization: Bearer test-secret-key\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body_bytes)}\r\n\r\n"
        ).encode("ascii") + body_bytes
        s.sendall(req_raw)
        # Read headers + first streamed content delta ("A"), then immediately abort socket mid-stream
        buf = b""
        while b'"content": "A"' not in buf and b'"content":"A"' not in buf:
            chunk = s.recv(4096)
            assert chunk, f"Stream closed before first content delta: {buf!r}"
            buf += chunk
        assert b"200 OK" in buf
        s.close()
        assert engine.cancel_observed.wait(timeout=3.0), "Engine did not observe mid-stream disconnect cancellation!"
        engine.next_script = None
        engine.slow_delay_s = 0.0

        print("  [5/6 LIVE HTTP/1.1 MULTI-PROTOCOL GATEWAY (PI / CLAUDE / CODEX / LM-EVAL / CANCEL)] PASS!", flush=True)
    finally:
        srv.shutdown()
        srv.server_close()


def test_print_client_configs() -> None:
    for h in SUPPORTED_CLIENT_HARNESSES:
        txt = render_client_config(h, host="127.0.0.1", port=8000, model_id="muse-pclq-4b")
        assert "8000" in txt and "muse-pclq-4b" in txt
    assert "ANTHROPIC_BASE_URL=http://127.0.0.1:8000" in render_client_config("claude-code")
    assert "OPENAI_BASE_URL=http://127.0.0.1:8000/v1" in render_client_config("codex")
    print(f"  [6/6 CLIENT CONFIG PRESETS ({len(SUPPORTED_CLIENT_HARNESSES)} harnesses)] PASS!", flush=True)


def main() -> None:
    print("=== Kumiko Runtime (krt) v5 Universal Gateway CPU-Only Verification Suite ===", flush=True)
    test_muse_jinja_edge_cases()
    test_incremental_parsers_and_dialects()
    test_sampling_penalties_and_logprobs()
    test_paged_prefix_pool_stress_and_fuzz()
    test_live_http_multi_protocol_gateway()
    test_print_client_configs()
    print("=== ALL krt v5 GATEWAY CPU TESTS PASSED ===", flush=True)


if __name__ == "__main__":
    main()
