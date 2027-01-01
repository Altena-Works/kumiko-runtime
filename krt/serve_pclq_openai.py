"""
Kumiko Runtime (krt) v5 — Universal Single-GPU Multi-Protocol Agent & Eval Server
===================================================================================
Features:
  - Pure C++/CUDA Layer Engine with CUDA Graph M=1 decode + Option 1 Full O(T) Paged KV
    (`fp8` / `int8` / `q4` / `bf16`, zero dense attention mask, optional sparse page pruning).
  - Zero-VRAM Paged Prefix-Tree KV Pool (`PagedPrefixPool`, Lean 4 Theorem 26) isolating
    hot multi-10K coding sessions from short background title/classifier side requests.
  - Simultaneous multi-protocol single-port Gateway (`krt/gateway/`):
      * OpenAI Chat Completions (`POST /v1/chat/completions`) — Pi, OpenHands, Aider, Cline, Open WebUI
      * OpenAI Responses API (`POST /v1/responses`, `GET/DELETE /v1/responses/{id}`) — Codex CLI, Agents SDK
      * Anthropic Messages API (`POST /v1/messages`, `POST /v1/messages/count_tokens`) — Claude Code
      * Legacy Completions (`POST /v1/completions` + `echo` + `logprobs`) — `lm-eval-harness`, FIM
      * Admin & Meta (`/v1/models[/{id}]`, `/health[z]`, `/tokenize`, `/detokenize`, CORS `OPTIONS`, `gzip`)
  - True token-by-token live incremental SSE streaming (`IncrementalMuseParser`, `HermesQwenDialect`, `GenericChatDialect`).
  - Quantized Q4_0 Group-64 or INT8 LM-Head (`0.68 GiB` vs `1.25 GiB`).
  - Built-in Zero-VRAM Multi-Branch Tree (`M<=16`) / N-gram Speculative Decoding (`--speculative auto|tree|ngram`).
  - `--selftest` and `--print-client-config <harness>` run 100% CPU-only without external model files.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
import uuid
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator

if "--selftest" in sys.argv or "--print-client-config" in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from .gateway.dialects import (
        MuseAtemDialect,
        coerce_atem_param,
        resolve_dialect,
        unescape_xml_attr,
    )
    from .gateway.dialects.base import MessageNormalizer
    from .gateway.http_server import create_gateway_handler
    from .gateway.protocols.admin_meta import SUPPORTED_CLIENT_HARNESSES, render_client_config
    from .gateway.protocols.openai_chat import (
        parse_openai_chat_request,
        render_openai_chat_response,
    )
    from .gateway.sampling import (
        compute_token_logprob,
        has_non_neutral_penalties,
        make_generator,
        sample_next_token,
    )
    from .gateway.types import (
        CanonicalMessage,
        CanonicalRequest,
        ContextLengthExceededError,
        FinishEvent,
        GatewayConfig,
        PrefillComplete,
        PreparedPrompt,
        StreamEvent,
        UsageTelemetry,
    )
    from .krt_prefix_pool import PagedPrefixPool, PrefixLease
except ImportError:
    from krt.gateway.dialects import (
        MuseAtemDialect,
        coerce_atem_param,
        resolve_dialect,
        unescape_xml_attr,
    )
    from krt.gateway.dialects.base import MessageNormalizer
    from krt.gateway.http_server import create_gateway_handler
    from krt.gateway.protocols.admin_meta import SUPPORTED_CLIENT_HARNESSES, render_client_config
    from krt.gateway.protocols.openai_chat import (
        parse_openai_chat_request,
        render_openai_chat_response,
    )
    from krt.gateway.sampling import (
        compute_token_logprob,
        has_non_neutral_penalties,
        make_generator,
        sample_next_token,
    )
    from krt.gateway.types import (
        CanonicalMessage,
        CanonicalRequest,
        ContextLengthExceededError,
        FinishEvent,
        GatewayConfig,
        PrefillComplete,
        PreparedPrompt,
        StreamEvent,
        UsageTelemetry,
    )
    from krt.krt_prefix_pool import PagedPrefixPool, PrefixLease

_RE_FUNC_CALLS = re.compile(r"<atem:function_calls>(.*?)</atem:function_calls>", flags=re.DOTALL)
_RE_INVOKE = re.compile(r'<atem:invoke\s+name="([^"]+)"\s*>(.*?)</atem:invoke>', flags=re.DOTALL)
_RE_PARAM = re.compile(r'<atem:parameter\s+name="([^"]+)"\s*>(.*?)</atem:parameter>', flags=re.DOTALL)


def _unescape_xml_attr(val: str) -> str:
    return unescape_xml_attr(val)


def _coerce_atem_param(raw_val: str, expected_type: str | None) -> Any:
    return coerce_atem_param(raw_val, expected_type)


def normalize_openai_messages_for_muse(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Backward-compatible wrapper delegating to `MessageNormalizer`."""
    cmsgs = [
        CanonicalMessage(
            role=str(m.get("role") or "user"),
            content=m.get("content", ""),
            name=m.get("name"),
            tool_call_id=m.get("tool_call_id"),
            tool_calls=m.get("tool_calls"),
            reasoning_content=m.get("reasoning_content") or m.get("reasoning"),
            extra={
                k: v
                for k, v in m.items()
                if k not in {"role", "content", "name", "tool_call_id", "tool_calls", "reasoning_content", "reasoning"}
            },
        )
        for m in messages
        if isinstance(m, dict)
    ]
    norm, _ = MessageNormalizer.normalize(cmsgs)
    return norm


def parse_muse_agent_output(gen_ids: list[int], tok, tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Backward-compatible post-hoc Muse output parser (parity-verified against `IncrementalMuseParser`)."""
    eom_id = tok.convert_tokens_to_ids("<|eom|>")
    msg_id = tok.convert_tokens_to_ids("<|message|>")
    eot_ids = {200001, 200008}

    schema_types: dict[str, dict[str, str]] = {}
    for t in tools or []:
        fn = (t.get("function") or {}) if isinstance(t, dict) else {}
        fname = fn.get("name")
        props = (fn.get("parameters") or {}).get("properties") or {}
        if fname:
            schema_types[fname] = {
                k: str(v.get("type"))
                for k, v in props.items()
                if isinstance(v, dict) and isinstance(v.get("type"), str)
            }

    segments: list[list[int]] = []
    cur: list[int] = []
    for tid in gen_ids:
        if tid in (eom_id, *eot_ids):
            if cur:
                segments.append(cur)
                cur = []
        else:
            cur.append(tid)
    if cur:
        segments.append(cur)

    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []

    for seg in segments:
        if msg_id in seg:
            mi = seg.index(msg_id)
            hdr = tok.decode(seg[:mi], skip_special_tokens=True).strip().lower()
            body_text = tok.decode(seg[mi + 1 :], skip_special_tokens=True)
        else:
            hdr = ""
            body_text = tok.decode(seg, skip_special_tokens=True)

        if "to=self" in hdr:
            reasoning_parts.append(body_text.strip())
            continue

        for fc_m in _RE_FUNC_CALLS.finditer(body_text):
            for inv_m in _RE_INVOKE.finditer(fc_m.group(1)):
                fname = _unescape_xml_attr(inv_m.group(1).strip())
                args: dict[str, Any] = {}
                ftypes = schema_types.get(fname, {})
                for pm in _RE_PARAM.finditer(inv_m.group(2)):
                    pname = _unescape_xml_attr(pm.group(1).strip())
                    args[pname] = _coerce_atem_param(pm.group(2), ftypes.get(pname))
                tool_calls.append({
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {"name": fname, "arguments": json.dumps(args, ensure_ascii=False)},
                })
        clean_body = _RE_FUNC_CALLS.sub("", body_text).strip()
        if clean_body:
            content_parts.append(clean_body)

    return {
        "reasoning_content": "\n".join(p for p in reasoning_parts if p) or None,
        "content": "\n".join(p for p in content_parts if p) or (None if tool_calls else ""),
        "tool_calls": tool_calls,
    }


class PclqOpenAIEngine:
    """
    Single-GPU Kumiko Runtime (krt) v5 Multi-Protocol Inference Engine.
    Defaults to pure standalone PCLQ (`memory_mode="full"` with zero-VRAM `PagedPrefixPool`
    when no Noesis-Halo bundle is present), and seamlessly supports `PCLQ x Noesis-Halo`
    (v2 & v3 Strict Total-O(1) memory).
    """

    def __init__(
        self,
        model_dir: Path,
        base_dir: Path,
        model_id: str,
        max_seq: int = 32768,
        prefill_chunk: int = 1024,
        default_reasoning_effort: str = "medium",
        device: str = "cuda:0",
        tables_dir: Path | str | None = None,
        kv_dtype: str = "fp8",
        lm_head_dtype: str = "q4",
        lut_backend: str = "auto",
        fast_bp3e4: bool | None = None,
        weight_mode: str = "auto",
        speculative: str = "auto",
        spec_max_draft: int = 7,
        sparse_kv_topk_pages: int = 0,
        memory_mode: str = "auto",
        noesis_halo_lib: Path | str | None = None,
        noesis_halo_gist_path: Path | str | None = None,
        halo_window_size: int | None = None,
        halo_recall_slots: int | None = None,
        enable_v3_lattice: bool | str = "auto",
        enable_tier4_index: bool = False,
        overlay_path: Path | str | None = None,
        default_temperature: float = 0.0,
        default_top_p: float = 0.95,
        default_top_k: int = 0,
        audit_jsonl: Path | None = None,
        dialect: str = "auto",
        reasoning_format: str = "reasoning_content",
        min_output_headroom: int = 128,
        prefix_pool: str = "auto",
        ephemeral_side_threshold: int = 512,
    ):
        try:
            from .krt_speculative import (
                AdaptiveSpecController,
                MultiBranchTreeDrafter,
                NgramPromptDrafter,
                verify_draft_chain_greedy_from_preds,
                verify_draft_chain_sampled,
            )
            from .pclq_runtime import KumikoRuntime
        except ImportError:
            from krt_speculative import (
                AdaptiveSpecController,
                MultiBranchTreeDrafter,
                NgramPromptDrafter,
                verify_draft_chain_greedy_from_preds,
                verify_draft_chain_sampled,
            )
            from pclq_runtime import KumikoRuntime

        self._spec_ctrl_cls = AdaptiveSpecController

        self._verify_sampled = verify_draft_chain_sampled
        self._verify_greedy_preds = verify_draft_chain_greedy_from_preds
        self.dev = torch.device(device)
        self.model_id = model_id
        self.max_seq = int(max_seq)
        self.prefill_chunk = int(prefill_chunk)
        self.default_reasoning_effort = default_reasoning_effort
        self.default_temperature = float(default_temperature)
        self.default_top_p = float(default_top_p)
        self.default_top_k = int(default_top_k)
        self.default_reasoning_format = reasoning_format
        self.min_output_headroom = max(0, int(min_output_headroom))
        self.spec_max_draft = int(spec_max_draft)
        self.audit_jsonl = audit_jsonl
        self.lock = threading.Lock()

        # Running inference speed telemetry (reset on /v1/reset_cache)
        self._stats_n_req = 0
        self._stats_new_prompt_toks = 0
        self._stats_prefill_ms = 0.0
        self._stats_new_prompt_toks_ge64 = 0
        self._stats_prefill_ms_ge64 = 0.0
        self._stats_decode_toks = 0
        self._stats_decode_ms = 0.0

        nh_overrides: dict[str, Any] = {}
        if halo_window_size is not None:
            nh_overrides["window_size"] = int(halo_window_size)
        if halo_recall_slots is not None:
            nh_overrides["recall_slots"] = int(halo_recall_slots)

        self.rt = KumikoRuntime(
            model_dir=model_dir,
            base_bf16_dir=base_dir,
            dev=self.dev,
            use_cuda_graph=True,
            tables_dir=tables_dir,
            kv_dtype=kv_dtype,
            lm_head_dtype=lm_head_dtype,
            lut_backend=lut_backend,
            fast_bp3e4=fast_bp3e4,
            weight_mode=weight_mode,
            sparse_kv_topk_pages=sparse_kv_topk_pages,
            max_prefill_chunk=prefill_chunk,
            memory_mode=memory_mode,
            noesis_halo_lib=noesis_halo_lib,
            noesis_halo_gist_path=noesis_halo_gist_path,
            noesis_halo_config=nh_overrides or None,
            enable_v3_lattice=enable_v3_lattice,
            enable_tier4_index=enable_tier4_index,
            overlay_path=overlay_path,
        )
        self.tok = self.rt.tok
        self.text_cfg = self.rt.text_cfg
        self.memory_mode = self.rt.memory_mode
        self.is_halo_mode = self.memory_mode != "full"
        self.dialect = resolve_dialect(dialect, self.tok)
        self.eos_ids: set[int] = set(self.rt.eos_ids) | self.dialect.extra_eos_ids(self.tok)

        # Speculative decoding: v5 `auto`/`tree` enables M<=16 MultiBranchTreeDrafter + CUDA-Graph
        use_tree = (speculative == "tree") or (speculative == "auto" and (self.rt.fast_np4p1 or self.rt.fast_zp4))
        use_ngram = speculative == "ngram"
        if not self.is_halo_mode and use_tree:
            self.drafter = MultiBranchTreeDrafter()
            spec_label = "tree16(graph)"
        elif not self.is_halo_mode and use_ngram:
            self.drafter = NgramPromptDrafter()
            spec_label = "ngram(graph)"
        else:
            self.drafter = None
            spec_label = "off(halo)" if self.is_halo_mode else "none"
        self.halo_session = self.rt.create_halo_session() if self.is_halo_mode else None
        self.kv_cache = None if self.is_halo_mode else self.rt.create_kv_cache(max_seq=self.max_seq)
        if self.kv_cache is not None:
            self.max_seq = self.kv_cache.max_seq
            self.rt.bind_kv_cache(self.kv_cache)

        # Zero-VRAM PagedPrefixPool over existing `kv_cache.block_table`
        pool_mode = (prefix_pool or "auto").strip().lower()
        if not self.is_halo_mode and self.kv_cache is not None and pool_mode in ("auto", "radix"):
            self.prefix_pool: PagedPrefixPool | None = PagedPrefixPool(
                max_pages=self.kv_cache.max_pages,
                ephemeral_side_threshold=ephemeral_side_threshold,
            )
            pool_label = f"radix({self.kv_cache.max_pages}p, eph<={ephemeral_side_threshold})"
        else:
            self.prefix_pool = None
            pool_label = "single"

        self.emb_buf = torch.zeros((1, self.text_cfg.hidden_size), device=self.dev, dtype=torch.bfloat16)
        self.out_logits = torch.zeros((self.text_cfg.vocab_size,), device=self.dev, dtype=torch.float32)
        self.out_tok_gpu = torch.zeros((1,), device=self.dev, dtype=torch.int32)
        spec_buf_m = min(
            16,
            max(
                self.spec_max_draft + 1,
                16 if hasattr(self.drafter, "propose_tree") else (self.spec_max_draft + 1),
            ),
        )
        self.spec_logits = (
            torch.empty((spec_buf_m, self.text_cfg.vocab_size), device=self.dev, dtype=torch.float32)
            if self.drafter is not None
            else None
        )
        self.cached_ids: list[int] = []
        self._last_ingested_turns: int = 0

        # Warmup & capture pure C++/CUDA M=1 decode graph (captures block_table pointer, not contents!)
        if self.is_halo_mode and self.halo_session is not None:
            self.halo_session.desk.kv.pos_gpu.fill_(0)
            self.halo_session.desk.kv.cur_len_gpu.fill_(1)
            self.halo_session.desk.kv_write_slot_gpu.fill_(0)
            self.halo_session.desk.slot_log_mult[0] = 0.0
        else:
            assert self.kv_cache is not None
            self.kv_cache.pos_gpu.fill_(0)
            self.kv_cache.cur_len_gpu.fill_(1)
        s = torch.cuda.Stream(device=self.dev)
        s.wait_stream(torch.cuda.current_stream(self.dev))
        with torch.cuda.stream(s):
            self._decode_step_c()
            self._decode_step_c()
        torch.cuda.current_stream(self.dev).wait_stream(s)
        torch.cuda.synchronize(self.dev)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._decode_step_c()
        torch.cuda.synchronize(self.dev)
        if self.is_halo_mode and self.halo_session is not None:
            self.halo_session.reset()

        alloc_gb = torch.cuda.memory_allocated(self.dev) / (1024**3)
        kv_mb = (
            self.halo_session.desk.vram_bytes() / (1024**2)
            if (self.is_halo_mode and self.halo_session is not None)
            else self.kv_cache.vram_bytes() / (1024**2)
        )
        print(
            f"[krt v5 READY] model={model_id} dialect={self.dialect.name} mem={self.memory_mode} "
            f"max_seq={'O(1)' if self.is_halo_mode else self.max_seq} kv={kv_dtype} ({kv_mb:.0f} MiB) "
            f"lm={lm_head_dtype} spec={spec_label} prefix={pool_label} VRAM={alloc_gb:.2f} GB (C++ graph=ON)",
            flush=True,
        )

    def _decode_step_c(self) -> None:
        st = torch.cuda.current_stream(self.dev).cuda_stream
        if self.is_halo_mode and self.halo_session is not None:
            d = self.halo_session.desk
            self.rt.lib.krt_engine_decode_step_v3(
                self.rt._engine_handle,
                self.emb_buf.data_ptr(),
                d.kv.block_table.data_ptr(),
                d.kv.pos_gpu.data_ptr(),
                d.kv.cur_len_gpu.data_ptr(),
                d.kv_write_slot_gpu.data_ptr(),
                0, 0, 0, 0,
                self.out_logits.data_ptr(),
                self.out_tok_gpu.data_ptr(),
                st,
            )
        else:
            assert self.kv_cache is not None
            self.rt.lib.krt_engine_decode_step(
                self.rt._engine_handle,
                self.emb_buf.data_ptr(),
                self.kv_cache.block_table.data_ptr(),
                self.kv_cache.pos_gpu.data_ptr(),
                self.kv_cache.cur_len_gpu.data_ptr(),
                self.out_logits.data_ptr(),
                self.out_tok_gpu.data_ptr(),
                st,
            )

    def _sample(
        self,
        logits: torch.Tensor,
        temperature: float,
        top_p: float,
        top_k: int = 0,
        *,
        min_p: float = 0.0,
        generator: torch.Generator | None = None,
        token_counts: dict[int, int] | None = None,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
    ) -> int:
        return sample_next_token(
            logits,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            generator=generator,
            token_counts=token_counts,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
        )

    def prepare_request(self, req: CanonicalRequest, *, check_context: bool = True) -> PreparedPrompt:
        if req.protocol == "openai_completions" and req.raw_prompt is not None:
            if isinstance(req.raw_prompt, list):
                prompt_ids = [int(x) for x in req.raw_prompt]
                echo_text = self.tok.decode(prompt_ids, skip_special_tokens=False) if req.echo else ""
            else:
                prompt_str = str(req.raw_prompt)
                prompt_ids = self.tok.encode(prompt_str, add_special_tokens=False)
                echo_text = prompt_str if req.echo else ""
            if not prompt_ids:
                bos = getattr(self.tok, "bos_token_id", None)
                prompt_ids = [int(bos) if isinstance(bos, int) and bos >= 0 else 1]
            n_prompt = len(prompt_ids)
            effort = self.default_reasoning_effort
            tools_openai = None
            msgs_norm: list[dict[str, Any]] = []
            raw_mode = True
        else:
            _, prompt_ids, effort, tools_openai, msgs_norm = self.dialect.render_prompt(
                req,
                self.tok,
                default_reasoning_effort=self.default_reasoning_effort,
            )
            n_prompt = len(prompt_ids)
            raw_mode = False
            echo_text = ""

        if check_context and not self.is_halo_mode:
            eff_headroom = max(4, self.min_output_headroom) if self.min_output_headroom > 0 else 4
            if n_prompt > self.max_seq - eff_headroom:
                self._write_audit({
                    "ts": time.strftime("%Y-%m-%d %H:%M:%S JST"),
                    "status": 400,
                    "error": "context_length_exceeded",
                    "prompt_tokens": n_prompt,
                    "max_seq": self.max_seq,
                    "min_output_headroom": eff_headroom,
                })
                raise ContextLengthExceededError(
                    f"This model's maximum context length is {self.max_seq} tokens "
                    f"(min_output_headroom={eff_headroom}). However, your messages resulted in "
                    f"{n_prompt} tokens (context_length_exceeded).",
                    prompt_tokens=n_prompt,
                    max_seq=self.max_seq,
                    min_headroom=eff_headroom,
                )

        return PreparedPrompt(
            prompt_ids=prompt_ids,
            n_prompt=n_prompt,
            effort=effort,
            tools_openai=tools_openai,
            messages_normalized=msgs_norm,
            raw_mode=raw_mode,
            echo_text=echo_text,
        )

    def prepare_chat_prompt(self, req: dict[str, Any]) -> dict[str, Any]:
        """Backward-compatible helper for OpenAI Chat dict requests."""
        creq = parse_openai_chat_request(req, default_reasoning_format=self.default_reasoning_format)
        prep = self.prepare_request(creq, check_context=True)
        return {
            "canonical_req": creq,
            "prepared": prep,
            "msgs": prep.messages_normalized,
            "tools": prep.tools_openai,
            "effort": prep.effort,
            "prompt_ids": prep.prompt_ids,
            "n_prompt": prep.n_prompt,
        }

    @torch.no_grad()
    def stream_request(
        self,
        req: CanonicalRequest,
        *,
        prepared: PreparedPrompt | None = None,
        keepalive_cb=None,
        cancel_event: threading.Event | None = None,
        keepalive_interval_s: float = 2.0,
    ) -> Iterator[StreamEvent]:
        if prepared is None:
            prepared = self.prepare_request(req, check_context=True)

        # Acquire GPU lock while pumping keepalives so proxies never time out queued requests
        while not self.lock.acquire(timeout=min(1.5, keepalive_interval_s)):
            if cancel_event is not None and cancel_event.is_set():
                raise ConnectionAbortedError("Client disconnected while waiting for GPU lock")
            if keepalive_cb is not None:
                keepalive_cb()

        lease: PrefixLease | None = None
        lease_released = False
        prompt_ids_ref: list[int] = prepared.prompt_ids
        gen_ids_ref: list[int] = []
        prefill_pos_ref = 0
        try:
            t0 = time.perf_counter()
            last_ka = t0

            def _maybe_keepalive() -> None:
                nonlocal last_ka
                if cancel_event is not None and cancel_event.is_set():
                    raise ConnectionAbortedError("Client disconnected during generation")
                if keepalive_cb is not None:
                    now = time.perf_counter()
                    if now - last_ka >= keepalive_interval_s:
                        keepalive_cb()
                        last_ka = now

            msgs = prepared.messages_normalized
            tools_openai = prepared.tools_openai
            prompt_ids = prepared.prompt_ids
            n_prompt = prepared.n_prompt

            samp = req.sampling
            req_max_tok = int(samp.max_tokens)
            max_tokens = req_max_tok if self.is_halo_mode else max(1, min(req_max_tok, self.max_seq - n_prompt - 1))
            temperature = self.default_temperature if samp.temperature is None else float(samp.temperature)
            top_p = self.default_top_p if samp.top_p is None else float(samp.top_p)
            top_k = self.default_top_k if samp.top_k is None else int(samp.top_k)
            min_p = float(samp.min_p)
            rep_pen = float(samp.repetition_penalty)
            pres_pen = float(samp.presence_penalty)
            freq_pen = float(samp.frequency_penalty)
            use_penalties = has_non_neutral_penalties(samp)
            want_lp = bool(samp.logprobs)
            top_lp = int(samp.top_logprobs)
            stop_seqs = list(samp.stop)
            gen_rng = make_generator(samp.seed, self.dev) if samp.seed is not None else None

            # Disable speculative fast-path when logprobs/penalties/min_p/seed require exact per-token GPU logits
            allow_spec = (
                self.drafter is not None
                and self.spec_logits is not None
                and not self.is_halo_mode
                and not want_lp
                and not use_penalties
                and min_p <= 0.0
                and samp.seed is None
            )

            parser = self.dialect.create_parser(
                self.tok,
                tools_openai=tools_openai,
                stop_sequences=stop_seqs,
                raw_mode=prepared.raw_mode,
            )

            token_counts: dict[int, int] | None = {} if use_penalties else None
            cancelled = False
            spec_steps = 0
            spec_accepted = 0
            halo_route_info: dict[str, Any] | None = None

            def _record_and_emit(tid: int, lp_logits: torch.Tensor | None) -> list[StreamEvent]:
                if token_counts is not None:
                    token_counts[tid] = token_counts.get(tid, 0) + 1
                lp_entry = (
                    compute_token_logprob(lp_logits, tid, self.tok, top_logprobs=top_lp)
                    if (want_lp and lp_logits is not None)
                    else None
                )
                return parser.feed_token(tid, logprob=lp_entry)

            if self.is_halo_mode and self.halo_session is not None:
                lcp = 0
                if self.cached_ids and n_prompt > len(self.cached_ids) and prompt_ids[: len(self.cached_ids)] == self.cached_ids:
                    lcp = len(self.cached_ids)
                else:
                    self.halo_session.reset()
                    self._last_ingested_turns = 0

                last_user_txt = ""
                for m in reversed(msgs):
                    if m.get("role") == "user" and isinstance(m.get("content"), str):
                        last_user_txt = m["content"]
                        break

                t_pf0 = time.perf_counter()
                new_ids = prompt_ids[lcp:]
                if len(new_ids) > 1:
                    self.halo_session.prefill_tokens(new_ids[:-1], self.out_logits)
                    _maybe_keepalive()
                    halo_route_info = self.halo_session.route_and_inject_recall(
                        new_ids, query_text=last_user_txt, commit_turn_state=True
                    )
                    self.halo_session.prefill_tokens(new_ids[-1:], self.out_logits)
                elif len(new_ids) == 1:
                    halo_route_info = self.halo_session.route_and_inject_recall(
                        prompt_ids[-256:], query_text=last_user_txt, commit_turn_state=True
                    )
                    self.halo_session.prefill_tokens(new_ids, self.out_logits)
                torch.cuda.synchronize(self.dev)
                dt_pf = time.perf_counter() - t_pf0
                _maybe_keepalive()

                if self.halo_session.lattice is not None and self.halo_session.lattice.available:
                    for ti in range(self._last_ingested_turns, len(msgs)):
                        mc = msgs[ti].get("content")
                        if isinstance(mc, str) and mc.strip():
                            self.halo_session.lattice.ingest_turn(
                                mc,
                                role=str(msgs[ti].get("role") or "user"),
                                hidden_tap_f32=self.halo_session.last_tap_hidden_f32 if ti == len(msgs) - 1 else None,
                            )
                    self._last_ingested_turns = len(msgs)

                yield PrefillComplete(prompt_tokens=n_prompt, cached_tokens=lcp, prefill_ms=dt_pf * 1000.0)

                next_tok = self._sample(
                    self.out_logits, temperature, top_p, top_k,
                    min_p=min_p, generator=gen_rng, token_counts=token_counts,
                    repetition_penalty=rep_pen, presence_penalty=pres_pen, frequency_penalty=freq_pen,
                )
                gen_ids = [next_tok]
                gen_ids_ref = gen_ids
                for ev in _record_and_emit(next_tok, self.out_logits if want_lp else None):
                    yield ev

                t_dec0 = time.perf_counter()
                while len(gen_ids) < max_tokens:
                    if next_tok in self.eos_ids or parser.stop_triggered:
                        break
                    if cancel_event is not None and cancel_event.is_set():
                        cancelled = True
                        break
                    cur_in_tok = next_tok
                    self.rt.fetch_embed_async(cur_in_tok, self.emb_buf)
                    pos, w_slot = self.halo_session.prepare_decode_step()
                    self.graph.replay()
                    self.halo_session.commit_decode_step(cur_in_tok, pos, w_slot)
                    if temperature <= 1e-5 and not use_penalties and not want_lp:
                        next_tok = int(self.out_tok_gpu.item())
                    else:
                        next_tok = self._sample(
                            self.out_logits, temperature, top_p, top_k,
                            min_p=min_p, generator=gen_rng, token_counts=token_counts,
                            repetition_penalty=rep_pen, presence_penalty=pres_pen, frequency_penalty=freq_pen,
                        )
                    gen_ids.append(next_tok)
                    for ev in _record_and_emit(next_tok, self.out_logits if want_lp else None):
                        yield ev
                    _maybe_keepalive()
                torch.cuda.synchronize(self.dev)
                dt_dec = time.perf_counter() - t_dec0
                self.cached_ids = prompt_ids + gen_ids[:-1]
            else:
                assert self.kv_cache is not None
                if self.prefix_pool is not None:
                    lease = self.prefix_pool.acquire(prompt_ids, max_new_tokens=max_tokens)
                    self.prefix_pool.apply_to_kv_cache(lease, self.kv_cache)
                    lcp = lease.lcp_tokens
                else:
                    lcp = 0
                    lim = min(len(self.cached_ids), n_prompt - 1)
                    while lcp < lim and self.cached_ids[lcp] == prompt_ids[lcp]:
                        lcp += 1

                if lcp == 0 and self.drafter is not None and hasattr(self.drafter, "reset"):
                    self.drafter.reset()

                t_pf0 = time.perf_counter()
                pos = lcp
                prefill_pos_ref = pos
                while pos < n_prompt:
                    if cancel_event is not None and cancel_event.is_set():
                        torch.cuda.synchronize(self.dev)
                        if lease is not None and self.prefix_pool is not None:
                            self.prefix_pool.abort(lease, valid_prefix_ids=prompt_ids[:pos])
                            lease_released = True
                        else:
                            self.cached_ids = prompt_ids[:pos]
                        raise ConnectionAbortedError("Client disconnected during prefill")
                    end = min(pos + self.prefill_chunk, n_prompt)
                    self.rt.prefill_chunk(prompt_ids[pos:end], pos, self.kv_cache, self.out_logits)
                    pos = end
                    prefill_pos_ref = pos
                    if keepalive_cb is not None and (time.perf_counter() - last_ka >= keepalive_interval_s):
                        torch.cuda.synchronize(self.dev)
                        keepalive_cb()
                        last_ka = time.perf_counter()
                torch.cuda.synchronize(self.dev)
                dt_pf = time.perf_counter() - t_pf0
                _maybe_keepalive()

                yield PrefillComplete(prompt_tokens=n_prompt, cached_tokens=lcp, prefill_ms=dt_pf * 1000.0)

                next_tok = self._sample(
                    self.out_logits, temperature, top_p, top_k,
                    min_p=min_p, generator=gen_rng, token_counts=token_counts,
                    repetition_penalty=rep_pen, presence_penalty=pres_pen, frequency_penalty=freq_pen,
                )
                gen_ids = [next_tok]
                gen_ids_ref = gen_ids
                for ev in _record_and_emit(next_tok, self.out_logits if want_lp else None):
                    yield ev

                full_ctx = list(prompt_ids) + [next_tok]
                cur_pos = n_prompt
                spec_ctrl = self._spec_ctrl_cls()
                t_dec0 = time.perf_counter()

                def _ensure_pool_slots(needed_end_pos: int) -> None:
                    if lease is not None and self.prefix_pool is not None and needed_end_pos > lease.capacity_tokens:
                        old_p = lease.capacity_pages
                        added = self.prefix_pool.ensure_capacity(lease, needed_end_pos)
                        if added:
                            self.prefix_pool.apply_to_kv_cache(lease, self.kv_cache, start_page=old_p)

                while len(gen_ids) < max_tokens:
                    if next_tok in self.eos_ids or cur_pos >= self.max_seq - 1 or parser.stop_triggered:
                        break
                    if cancel_event is not None and cancel_event.is_set():
                        cancelled = True
                        break
                    rem_budget = min(self.max_seq - cur_pos - 2, max_tokens - len(gen_ids))
                    eff_min_n, eff_min_len = spec_ctrl.min_n_for(len(full_ctx), temperature)
                    tree = (
                        self.drafter.propose_tree(
                            full_ctx,
                            max_nodes=min(16, rem_budget + 1),
                            max_depth=min(max(self.spec_max_draft, 11), rem_budget),
                            min_n_override=eff_min_n,
                        )
                        if (
                            allow_spec
                            and temperature <= 1e-5
                            and hasattr(self.drafter, "propose_tree")
                            and rem_budget >= 2
                        )
                        else None
                    )
                    if tree is not None and self.spec_logits is not None:
                        _ensure_pool_slots(cur_pos + len(tree.token_ids))
                        new_toks, n_acc = self.rt.verify_spec_tree_graph(tree, cur_pos, self.kv_cache, self.spec_logits, greedy=True)
                        spec_steps += 1
                        spec_accepted += n_acc
                        spec_ctrl.observe(n_acc)
                        for t in new_toks:
                            gen_ids.append(t)
                            full_ctx.append(t)
                            cur_pos += 1
                            next_tok = t
                            for ev in _record_and_emit(t, None):
                                yield ev
                            if t in self.eos_ids or len(gen_ids) >= max_tokens or cur_pos >= self.max_seq - 1 or parser.stop_triggered:
                                break
                        _maybe_keepalive()
                        continue

                    draft = (
                        self.drafter.propose(
                            full_ctx,
                            max_draft=min(self.spec_max_draft, rem_budget),
                            min_n_override=eff_min_n,
                            min_draft_len=eff_min_len,
                        )
                        if (allow_spec and self.drafter is not None and rem_budget >= eff_min_len)
                        else []
                    )
                    if draft and self.spec_logits is not None:
                        _ensure_pool_slots(cur_pos + 1 + len(draft))
                        if temperature <= 1e-5:
                            preds_m = self.rt.verify_spec_chain_graph(next_tok, draft, cur_pos, self.kv_cache, self.spec_logits, greedy=True)
                            new_toks, n_acc = self._verify_greedy_preds(preds_m, draft)
                        else:
                            lg_m = self.rt.verify_spec_chain_graph(next_tok, draft, cur_pos, self.kv_cache, self.spec_logits, greedy=False)
                            new_toks, n_acc = self._verify_sampled(lg_m, draft, temperature, top_p, top_k=top_k)
                        spec_steps += 1
                        spec_accepted += n_acc
                        spec_ctrl.observe(n_acc)
                        for t in new_toks:
                            gen_ids.append(t)
                            full_ctx.append(t)
                            cur_pos += 1
                            next_tok = t
                            for ev in _record_and_emit(t, None):
                                yield ev
                            if t in self.eos_ids or len(gen_ids) >= max_tokens or cur_pos >= self.max_seq - 1 or parser.stop_triggered:
                                break
                        _maybe_keepalive()
                    else:
                        _ensure_pool_slots(cur_pos + 1)
                        self.rt.fetch_embed_async(next_tok, self.emb_buf)
                        self.kv_cache.set_pos_len_async(cur_pos, cur_pos + 1)
                        self.graph.replay()
                        if temperature <= 1e-5 and not use_penalties and not want_lp:
                            next_tok = int(self.out_tok_gpu.item())
                        else:
                            next_tok = self._sample(
                                self.out_logits, temperature, top_p, top_k,
                                min_p=min_p, generator=gen_rng, token_counts=token_counts,
                                repetition_penalty=rep_pen, presence_penalty=pres_pen, frequency_penalty=freq_pen,
                            )
                        gen_ids.append(next_tok)
                        full_ctx.append(next_tok)
                        cur_pos += 1
                        for ev in _record_and_emit(next_tok, self.out_logits if want_lp else None):
                            yield ev
                        if parser.stop_triggered:
                            break
                        _maybe_keepalive()

                torch.cuda.synchronize(self.dev)
                dt_dec = time.perf_counter() - t_dec0
                if self.drafter is not None and hasattr(self.drafter, "ingest_session_tokens"):
                    self.drafter.ingest_session_tokens(gen_ids)
                committed_ids = prompt_ids + gen_ids[:-1]
                if lease is not None and self.prefix_pool is not None:
                    self.prefix_pool.commit(lease, committed_ids)
                    lease_released = True
                else:
                    self.cached_ids = committed_ids

            for ev in parser.finish():
                yield ev

            if cancelled:
                finish_reason = "cancelled"
            elif parser.tool_call_count > 0:
                finish_reason = "tool_calls"
            elif parser.stop_triggered:
                finish_reason = "stop_sequence"
            elif gen_ids and gen_ids[-1] in self.eos_ids:
                finish_reason = "stop"
            else:
                finish_reason = "length"

            dt_total = time.perf_counter() - t0
            new_prompt_toks = n_prompt - lcp
            n_dec_toks = max(0, len(gen_ids) - 1)
            prefill_ms = dt_pf * 1000.0
            decode_ms = dt_dec * 1000.0
            pre_tps = (new_prompt_toks / dt_pf) if dt_pf > 0.0 and new_prompt_toks > 0 else 0.0
            dec_tps = (n_dec_toks / dt_dec) if dt_dec > 0.0 and n_dec_toks > 0 else 0.0

            self._stats_n_req += 1
            self._stats_new_prompt_toks += new_prompt_toks
            self._stats_prefill_ms += prefill_ms
            if new_prompt_toks >= 64:
                self._stats_new_prompt_toks_ge64 += new_prompt_toks
                self._stats_prefill_ms_ge64 += prefill_ms
            self._stats_decode_toks += n_dec_toks
            self._stats_decode_ms += decode_ms

            avg_pre_tps = (
                self._stats_new_prompt_toks / (self._stats_prefill_ms / 1000.0)
                if self._stats_prefill_ms > 0.0
                else 0.0
            )
            avg_pre_ge64_tps = (
                self._stats_new_prompt_toks_ge64 / (self._stats_prefill_ms_ge64 / 1000.0)
                if self._stats_prefill_ms_ge64 > 0.0
                else 0.0
            )
            avg_dec_tps = (
                self._stats_decode_toks / (self._stats_decode_ms / 1000.0)
                if self._stats_decode_ms > 0.0
                else 0.0
            )

            self._write_audit({
                "ts": time.strftime("%Y-%m-%d %H:%M:%S JST"),
                "protocol": req.protocol,
                "prompt_tokens": n_prompt,
                "cached_tokens": lcp,
                "new_prompt_tokens": new_prompt_toks,
                "completion_tokens": len(gen_ids),
                "decode_tokens": n_dec_toks,
                "req_max_tokens": req_max_tok,
                "max_new_budget": max_tokens,
                "finish_reason": finish_reason,
                "cancelled": cancelled,
                "truncated_tool_block": bool(parser.truncated_tool_block),
                "n_tool_calls": int(parser.tool_call_count),
                "prefill_ms": round(prefill_ms, 1),
                "prefill_tps": round(pre_tps, 2),
                "decode_ms": round(decode_ms, 1),
                "decode_tps": round(dec_tps, 2),
                "running_avg_prefill_tps": round(avg_pre_tps, 2),
                "running_avg_prefill_tps_ge64": round(avg_pre_ge64_tps, 2),
                "running_avg_decode_tps": round(avg_dec_tps, 2),
                "spec_steps": spec_steps,
                "spec_accepted": spec_accepted,
                "ephemeral_bypass": bool(lease.ephemeral) if lease is not None else False,
                "total_s": round(dt_total, 2),
            })
            print(
                f"[REQ #{self._stats_n_req} {req.protocol}] prompt={n_prompt} (cached={lcp}, new={new_prompt_toks}) gen={len(gen_ids)} "
                f"pre={prefill_ms:.0f}ms ({pre_tps:.1f}tok/s) dec={dec_tps:.2f}tok/s | "
                f"avg_pre={avg_pre_tps:.1f}tok/s (>=64:{avg_pre_ge64_tps:.1f}) avg_dec={avg_dec_tps:.2f}tok/s | "
                f"finish={finish_reason} tc={parser.tool_call_count} cancel={cancelled} total={dt_total:.1f}s",
                flush=True,
            )

            halo_usage = (
                {
                    "regime": halo_route_info.get("regime"),
                    "abstained": halo_route_info.get("abstained"),
                    "recalled_slots": halo_route_info.get("recalled_slots", 0),
                }
                if halo_route_info is not None
                else None
            )
            usage = UsageTelemetry(
                prompt_tokens=n_prompt,
                completion_tokens=len(gen_ids),
                total_tokens=n_prompt + len(gen_ids),
                cached_tokens=lcp,
                reasoning_tokens=int(parser.reasoning_token_count),
                prefill_tok_s=pre_tps,
                decode_tok_s=dec_tps,
                spec_steps=spec_steps,
                spec_accepted=spec_accepted,
                memory_mode=self.memory_mode,
                latency_s=dt_total,
                truncated_tool_block=bool(parser.truncated_tool_block),
                noesis_halo=halo_usage,
            )
            yield FinishEvent(reason=finish_reason, stop_sequence=parser.matched_stop, usage=usage)
        except GeneratorExit:
            # Consumer closed stream mid-generation (e.g. client socket disconnect):
            # preserve completed prefix KV cleanly and record cancellation before exiting.
            if not self.is_halo_mode:
                try:
                    torch.cuda.synchronize(self.dev)
                except Exception:
                    pass
                valid_ids = (prompt_ids_ref + gen_ids_ref[:-1]) if gen_ids_ref else prompt_ids_ref[:prefill_pos_ref]
                if lease is not None and not lease_released and self.prefix_pool is not None:
                    self.prefix_pool.abort(lease, valid_prefix_ids=valid_ids or None)
                    lease_released = True
                elif valid_ids:
                    self.cached_ids = valid_ids
            self._write_audit({
                "ts": time.strftime("%Y-%m-%d %H:%M:%S JST"),
                "protocol": req.protocol,
                "prompt_tokens": prepared.n_prompt,
                "completion_tokens": len(gen_ids_ref),
                "finish_reason": "cancelled",
                "cancelled": True,
            })
            raise
        finally:
            if lease is not None and not lease_released and self.prefix_pool is not None:
                self.prefix_pool.abort(lease)
            self.lock.release()

    @torch.no_grad()
    def chat_completion(
        self,
        req: dict[str, Any],
        *,
        prepared: dict[str, Any] | None = None,
        keepalive_cb=None,
        cancel_event: threading.Event | None = None,
        keepalive_interval_s: float = 2.0,
    ) -> dict[str, Any]:
        """Backward-compatible synchronous OpenAI Chat Completions entrypoint."""
        if prepared is not None and "canonical_req" in prepared and "prepared" in prepared:
            creq = prepared["canonical_req"]
            prep = prepared["prepared"]
        else:
            creq = parse_openai_chat_request(req, default_reasoning_format=self.default_reasoning_format)
            prep = self.prepare_request(creq, check_context=True)

        events = list(
            self.stream_request(
                creq,
                prepared=prep,
                keepalive_cb=keepalive_cb,
                cancel_event=cancel_event,
                keepalive_interval_s=keepalive_interval_s,
            )
        )
        return render_openai_chat_response(
            events,
            model_id=self.model_id,
            reasoning_format=creq.reasoning_format or self.default_reasoning_format,
            want_logprobs=creq.sampling.logprobs,
        )

    def _write_audit(self, rec: dict[str, Any]) -> None:
        if self.audit_jsonl is None:
            return
        try:
            self.audit_jsonl.parent.mkdir(parents=True, exist_ok=True)
            with self.audit_jsonl.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def get_speed_stats(self) -> dict[str, Any]:
        pre_s = self._stats_prefill_ms / 1000.0
        pre_ge64_s = self._stats_prefill_ms_ge64 / 1000.0
        dec_s = self._stats_decode_ms / 1000.0
        return {
            "n_requests": self._stats_n_req,
            "total_new_prompt_tokens": self._stats_new_prompt_toks,
            "total_prefill_s": round(pre_s, 2),
            "avg_prefill_tps": round(self._stats_new_prompt_toks / pre_s, 2) if pre_s > 0.0 else 0.0,
            "avg_prefill_tps_ge64": round(self._stats_new_prompt_toks_ge64 / pre_ge64_s, 2) if pre_ge64_s > 0.0 else 0.0,
            "total_decode_tokens": self._stats_decode_toks,
            "total_decode_s": round(dec_s, 2),
            "avg_decode_tps": round(self._stats_decode_toks / dec_s, 2) if dec_s > 0.0 else 0.0,
        }

    def get_status_info(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "status": "ok",
            "engine": "kumiko-runtime-v5",
            "model": self.model_id,
            "dialect": self.dialect.name,
            "gpu": self.rt.profile["gpu_name"],
            "cc": self.rt.profile["cc"],
            "memory_mode": self.memory_mode,
            "halo_bundle_detected": self.rt.halo_bundle is not None,
            "kv_dtype": self.rt.kv_dtype,
            "lm_head_dtype": self.rt.lm_head_dtype,
            "max_seq": self.max_seq,
            "protocols": ["openai_chat", "openai_responses", "anthropic_messages", "openai_completions"],
            "speed_stats": self.get_speed_stats(),
        }
        if self.prefix_pool is not None:
            info["prefix_pool"] = self.prefix_pool.stats()
        return info

    def reset_cache(self) -> None:
        with self.lock:
            self.cached_ids = []
            self._last_ingested_turns = 0
            if self.prefix_pool is not None:
                self.prefix_pool.reset()
            if self.kv_cache is not None:
                self.kv_cache.block_table.copy_(
                    torch.arange(self.kv_cache.max_pages, device=self.kv_cache.dev, dtype=torch.int32)
                )
                self.kv_cache.reset()
            if self.drafter is not None and hasattr(self.drafter, "reset"):
                self.drafter.reset()
            if self.halo_session is not None:
                self.halo_session.reset()
            self._stats_n_req = 0
            self._stats_new_prompt_toks = 0
            self._stats_prefill_ms = 0.0
            self._stats_new_prompt_toks_ge64 = 0
            self._stats_prefill_ms_ge64 = 0.0
            self._stats_decode_toks = 0
            self._stats_decode_ms = 0.0
            self._write_audit({
                "ts": time.strftime("%Y-%m-%d %H:%M:%S JST"),
                "event": "reset_cache",
            })

    def get_halo_metrics(self) -> dict[str, Any]:
        with self.lock:
            if not self.is_halo_mode or self.halo_session is None:
                return {"enabled": False, "memory_mode": self.memory_mode}
            return {"enabled": True, "memory_mode": self.memory_mode, **self.halo_session.get_metrics()}

    def revoke_halo_entity(self, entity: str) -> dict[str, Any]:
        with self.lock:
            if not self.is_halo_mode or self.halo_session is None:
                return {"enabled": False, "revoked": 0}
            return {"enabled": True, "entity": entity, **self.halo_session.revoke(entity)}


class _StandaloneSelftestTokenizer:
    """Minimal byte-level tokenizer with special control tokens for dependency-free CPU selftest."""

    SPECIALS = {"<|eom|>": 200002, "<|message|>": 200003, "<|start|>": 200004, "<|eot|>": 200001}

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.SPECIALS[token]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out: list[int] = []
        i = 0
        while i < len(text):
            matched = False
            for sp, sid in self.SPECIALS.items():
                if text.startswith(sp, i):
                    out.append(sid)
                    i += len(sp)
                    matched = True
                    break
            if not matched:
                out.extend(text[i].encode("utf-8"))
                i += 1
        return out

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        rev = {v: k for k, v in self.SPECIALS.items()}
        chunks: list[str] = []
        buf = bytearray()
        for tid in ids:
            if tid in rev:
                if buf:
                    chunks.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                if not skip_special_tokens:
                    chunks.append(rev[tid])
            else:
                buf.append(tid & 0xFF)
        if buf:
            chunks.append(buf.decode("utf-8", errors="replace"))
        return "".join(chunks)


def run_cpu_selftest(base_dir: Path | None = None) -> None:
    try:
        from .krt_speculative import NgramPromptDrafter, build_chain_tree_mask, verify_draft_chain_greedy
        from .pclq_rt_format import MODE_A_G2, build_multisym_g2_lut, build_reg_lut32_from_fast_w
    except ImportError:
        from krt_speculative import NgramPromptDrafter, build_chain_tree_mask, verify_draft_chain_greedy
        from pclq_rt_format import MODE_A_G2, build_multisym_g2_lut, build_reg_lut32_from_fast_w

    if base_dir is not None:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(base_dir), trust_remote_code=False)
    else:
        tok = _StandaloneSelftestTokenizer()
    sample = (
        ' to=self<|message|>Thinking step.<|eom|><|start|>assistant to=user<|message|>'
        '<atem:function_calls><atem:invoke name="bash"><atem:parameter name="cmd">ls -la</atem:parameter>'
        '</atem:invoke></atem:function_calls><|eot|>'
    )
    ids = tok.encode(sample, add_special_tokens=False)
    tools = [{"function": {"name": "bash", "parameters": {"properties": {"cmd": {"type": "string"}}}}}]
    parsed = parse_muse_agent_output(ids, tok, tools=tools)
    assert parsed["reasoning_content"] == "Thinking step.", parsed
    assert len(parsed["tool_calls"]) == 1 and parsed["tool_calls"][0]["function"]["name"] == "bash", parsed
    assert json.loads(parsed["tool_calls"][0]["function"]["arguments"]) == {"cmd": "ls -la"}, parsed

    # Verify online IncrementalMuseParser matches parse_muse_agent_output
    dialect = MuseAtemDialect()
    inc_parser = dialect.create_parser(tok, tools_openai=tools)
    evts: list[StreamEvent] = []
    for tid in ids:
        evts.extend(inc_parser.feed_token(tid))
    evts.extend(inc_parser.finish())
    oai = render_openai_chat_response(evts, model_id="selftest")
    m = oai["choices"][0]["message"]
    assert m["reasoning_content"] == "Thinking step.", m
    assert len(m["tool_calls"]) == 1 and m["tool_calls"][0]["function"]["name"] == "bash", m
    assert json.loads(m["tool_calls"][0]["function"]["arguments"]) == {"cmd": "ls -la"}, m

    # Verify zero-VRAM PagedPrefixPool ephemeral bypass & disjoint invariants
    pool = PagedPrefixPool(max_pages=512, ephemeral_side_threshold=512, hot_session_threshold=4096)
    main_prompt = list(range(1, 4120))
    l1 = pool.acquire(main_prompt, max_new_tokens=64)
    pool.verify_invariants()
    pool.commit(l1, main_prompt + [9001] * 32)
    pool.verify_invariants()
    ev_before = pool.total_evictions
    side = pool.acquire([50000 + i for i in range(150)], max_new_tokens=4096)
    assert side.ephemeral is True and side.lcp_tokens == 0
    pool.verify_invariants()
    pool.commit(side, [50000 + i for i in range(180)])
    assert pool.total_evictions == ev_before
    l2 = pool.acquire(main_prompt + [9001] * 32 + [777], max_new_tokens=64)
    assert l2.lcp_tokens == (len(main_prompt) + 32) // 16 * 16
    pool.commit(l2, main_prompt + [9001] * 32 + [777])
    pool.verify_invariants()

    # Verify v2 speculative drafter & exact lossless verifier
    drafter = NgramPromptDrafter(min_n=2, max_n=4)
    ctx = [10, 20, 30, 40, 50, 60, 10, 20, 30]
    prop = drafter.propose(ctx, max_draft=3)
    assert prop == [40, 50, 60], f"Expected [40,50,60], got {prop}"
    mask = build_chain_tree_mask(4)
    assert mask.tolist() == [1, 3, 7, 15], mask
    logits = torch.zeros((4, 100))
    logits[0, 40] = 5.0
    logits[1, 50] = 5.0
    logits[2, 99] = 5.0
    logits[3, 77] = 5.0
    out_toks, n_acc = verify_draft_chain_greedy(logits, [40, 50, 60])
    assert out_toks == [40, 50, 99] and n_acc == 2, (out_toks, n_acc)

    # Verify v2 Reg-L0 & Multi-Symbol 2-Pair LUT derivation
    import numpy as np
    fast_w = np.zeros(1024, dtype=np.uint32)
    fast_w[0:256] = 2 | (0x01 << 8) | (0x09 << 16)
    fast_w[256:512] = 2 | (0xF9 << 8) | (0x01 << 16)
    fast_w[512:1024] = 1 | (0x01 << 8) | (0x01 << 16)
    reg32 = build_reg_lut32_from_fast_w(fast_w, MODE_A_G2)
    assert int(reg32[0]) == int(fast_w[0]) and int(reg32[16]) == int(fast_w[512])
    fw2_val, fw2_len = build_multisym_g2_lut(fast_w, b_raw=0)
    assert int(fw2_len[64]) == 4
    assert int(fw2_val[64]) == (0x0901 | (0x01F9 << 16))

    # Verify standalone PCLQ vs PCLQ x Noesis-Halo bundle auto-detection (0 GPU)
    import tempfile
    try:
        from .krt_noesis_halo import attach_noesis_halo_to_pclq_bundle, detect_noesis_halo_bundle
    except ImportError:
        from krt_noesis_halo import attach_noesis_halo_to_pclq_bundle, detect_noesis_halo_bundle
    with tempfile.TemporaryDirectory() as td:
        pure_dir = Path(td) / "pure_pclq"
        pure_dir.mkdir()
        (pure_dir / "config.json").write_text('{"model_type": "muse_glimmer"}', encoding="utf-8")
        assert detect_noesis_halo_bundle(pure_dir) is None, "Pure PCLQ dir must default to standalone (None)"
        attach_noesis_halo_to_pclq_bundle(pure_dir, halo_version="v3")
        binfo = detect_noesis_halo_bundle(pure_dir)
        assert binfo is not None and binfo.version == "v3" and binfo.strict_o1_config.get("enable_quadrature_coarsening") is True

    print("[krt v5 CPU SELFTEST PASS]", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Kumiko Runtime (krt) v5 Universal Multi-Protocol Agent & Eval Server")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument(
        "--print-client-config",
        type=str,
        default=None,
        choices=list(SUPPORTED_CLIENT_HARNESSES),
        help="Print ready-to-use client setup snippet for the selected harness and exit",
    )
    ap.add_argument("--model-dir", type=Path, default=Path(os.environ["PCLQ_MODEL_DIR"]) if "PCLQ_MODEL_DIR" in os.environ else None)
    ap.add_argument("--base-dir", type=Path, default=Path(os.environ["PCLQ_BASE_DIR"]) if "PCLQ_BASE_DIR" in os.environ else None)
    ap.add_argument("--tables-dir", type=Path, default=None)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--model-id", type=str, default="pclq-model")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-seq", type=int, default=0, help="Max KV sequence length (0 = auto-size up to 32768 within safe GPU VRAM headroom)")
    ap.add_argument("--prefill-chunk", type=int, default=1024)
    ap.add_argument("--kv-dtype", type=str, default="fp8", choices=["bf16", "fp8", "int8", "q4"])
    ap.add_argument("--lm-head-dtype", type=str, default="q4", choices=["q4", "int8"])
    ap.add_argument("--lut-backend", type=str, default="auto", choices=["auto", "smem", "regl0", "l1tex", "dual", "4w_smem", "4w_l1tex", "4w_dual"])
    ap.add_argument("--bp3e4", action=argparse.BooleanOptionalAction, default=True, help="Enable fast zero-loss repack (deprecated alias; see --weight-mode)")
    ap.add_argument("--weight-mode", type=str, default="auto", choices=["auto", "np4p1", "zp4", "bp3e4", "g2"], help="Weight storage/kernel mode: auto (np4p1 for 4b, zp4 for 1.5-2b), np4p1, zp4, bp3e4, or g2")
    ap.add_argument("--speculative", type=str, default="auto", choices=["auto", "tree", "ngram", "none"])
    ap.add_argument("--spec-max-draft", type=int, default=7)
    ap.add_argument("--sparse-kv-topk", type=int, default=0, help="Option 1 sparse KV page top-K (0=full dense O(T))")
    ap.add_argument(
        "--memory-mode",
        type=str,
        default="auto",
        choices=["auto", "full", "noesis_halo", "noesis_halo_v2", "noesis_halo_v3"],
        help="auto: standalone PCLQ full O(T) by default, or Noesis-Halo v2/v3 if bundle detected",
    )
    ap.add_argument("--noesis-halo-lib", type=Path, default=None, help="Explicit path to noesis_halo/noesis_halo_core DLL/SO")
    ap.add_argument("--noesis-halo-gist", type=Path, default=None, help="Optional SafeTensors path with noesis_halo_gist.* weights")
    ap.add_argument("--halo-window-size", type=int, default=None, help="Noesis-Halo Tier-0 circular window size (default 1024)")
    ap.add_argument("--halo-recall-slots", type=int, default=None, help="Noesis-Halo Tier-0 recall bank slots (default 512)")
    ap.add_argument("--halo-v3-lattice", action=argparse.BooleanOptionalAction, default=None, help="Enable/disable optional v3 EpistemicCrystalLattice bridge")
    ap.add_argument("--tier4-index", action="store_true", help="Enable optional GPU Tier-4 FilteredAnnIndex sidecar")
    ap.add_argument("--reasoning-effort", type=str, default="medium", choices=["low", "medium", "high", "xhigh"])
    ap.add_argument("--overlay-path", type=Path, default=None, help="Optional explicit polish/scale overlay .pt file")
    ap.add_argument("--default-temperature", type=float, default=0.0, help="Fallback temperature when request omits temperature")
    ap.add_argument("--default-top-p", type=float, default=0.95, help="Fallback top_p when request omits top_p")
    ap.add_argument("--default-top-k", type=int, default=0, help="Fallback top_k when request omits top_k (0=disabled)")
    ap.add_argument("--audit-jsonl", type=Path, default=None, help="Optional JSONL path for per-request speed & audit telemetry")
    # v5 Universal Harness Gateway flags
    ap.add_argument("--dialect", type=str, default="auto", choices=["auto", "muse_atem", "hermes_qwen", "generic_chat"])
    ap.add_argument(
        "--reasoning-format",
        type=str,
        default="reasoning_content",
        choices=["reasoning_content", "reasoning", "both", "think_tag", "hidden"],
    )
    ap.add_argument("--min-output-headroom", type=int, default=128, help="Min remaining context tokens before 400 overflow (0 disables)")
    ap.add_argument("--prefix-pool", type=str, default="auto", choices=["auto", "radix", "single"])
    ap.add_argument("--ephemeral-side-threshold", type=int, default=512, help="Prompt token threshold for ephemeral side-request KV bypass")
    ap.add_argument("--accept-any-model", action=argparse.BooleanOptionalAction, default=True, help="Accept arbitrary client model IDs without 404")
    ap.add_argument("--model-alias", action="append", default=[], help="Additional model ID alias advertised in /v1/models (repeatable)")
    ap.add_argument("--api-key", type=str, default=None, help="Optional API key enforced on Bearer / x-api-key headers")
    ap.add_argument("--cors-origins", type=str, default=None, help="Access-Control-Allow-Origin value (defaults to '*' on loopback)")
    ap.add_argument("--response-store-size", type=int, default=256, help="Max stored /v1/responses entries for previous_response_id")
    args = ap.parse_args()

    if args.print_client_config:
        print(
            render_client_config(
                args.print_client_config,
                host=args.host,
                port=args.port,
                model_id=args.model_id,
                api_key=args.api_key,
            ),
            end="",
            flush=True,
        )
        return

    if args.selftest:
        run_cpu_selftest(args.base_dir)
        return
    if args.model_dir is None or args.base_dir is None:
        ap.error("--model-dir and --base-dir are required (or set PCLQ_MODEL_DIR and PCLQ_BASE_DIR)")

    engine = PclqOpenAIEngine(
        args.model_dir,
        args.base_dir,
        args.model_id,
        max_seq=args.max_seq,
        prefill_chunk=args.prefill_chunk,
        default_reasoning_effort=args.reasoning_effort,
        device=args.device,
        tables_dir=args.tables_dir,
        kv_dtype=args.kv_dtype,
        lm_head_dtype=args.lm_head_dtype,
        lut_backend=args.lut_backend,
        fast_bp3e4=bool(args.bp3e4),
        weight_mode=args.weight_mode,
        speculative=args.speculative,
        spec_max_draft=args.spec_max_draft,
        sparse_kv_topk_pages=args.sparse_kv_topk,
        memory_mode=args.memory_mode,
        noesis_halo_lib=args.noesis_halo_lib,
        noesis_halo_gist_path=args.noesis_halo_gist,
        halo_window_size=args.halo_window_size,
        halo_recall_slots=args.halo_recall_slots,
        enable_v3_lattice="auto" if args.halo_v3_lattice is None else bool(args.halo_v3_lattice),
        enable_tier4_index=bool(args.tier4_index),
        overlay_path=args.overlay_path,
        default_temperature=args.default_temperature,
        default_top_p=args.default_top_p,
        default_top_k=args.default_top_k,
        audit_jsonl=args.audit_jsonl,
        dialect=args.dialect,
        reasoning_format=args.reasoning_format,
        min_output_headroom=args.min_output_headroom,
        prefix_pool=args.prefix_pool,
        ephemeral_side_threshold=args.ephemeral_side_threshold,
    )

    gateway_cfg = GatewayConfig(
        dialect=args.dialect,
        reasoning_format=args.reasoning_format,
        min_output_headroom=args.min_output_headroom,
        prefix_pool=args.prefix_pool,
        ephemeral_side_threshold=args.ephemeral_side_threshold,
        accept_any_model=bool(args.accept_any_model),
        model_aliases=list(args.model_alias or []),
        api_key=args.api_key,
        cors_origins=args.cors_origins,
        response_store_size=args.response_store_size,
    )
    handler_cls = create_gateway_handler(engine, gateway_cfg, bind_host=args.host)
    srv = ThreadingHTTPServer((args.host, args.port), handler_cls)
    print(
        f"[krt v5] Listening on http://{args.host}:{args.port} "
        f"(/v1/chat/completions | /v1/responses | /v1/messages | /v1/completions | mem={engine.memory_mode})",
        flush=True,
    )
    srv.serve_forever()


if __name__ == "__main__":
    main()
