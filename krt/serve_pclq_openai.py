"""
Kumiko Runtime (krt) v2 — Single-GPU OpenAI-Compatible Chat Completions Server
==============================================================================
Features:
  - Pure C++/CUDA Layer Engine with CUDA Graph M=1 decode + Option 1 Full O(T) Paged KV
    (`fp8` / `int8` / `q4` / `bf16`, zero dense attention mask, optional sparse page pruning).
  - Quantized Q4_0 Group-64 or INT8 LM-Head (`0.68 GiB` vs `1.25 GiB`).
  - Built-in Zero-VRAM N-gram / Prompt-Lookup Speculative Decoding (`--speculative ngram`).
  - Native Muse-Glimmer `chat_template.jinja` tool calling (`<atem:function_calls>`) ->
    OpenAI `tool_calls` + `reasoning_content` (`to=self`).
  - Incremental chunked prefill (`chunk=512`) + Prefix KV-Cache reuse (`max_seq=32768`).
  - `--selftest` runs 100% CPU-only (`CUDA_VISIBLE_DEVICES="-1"`) without external model files.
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
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

if "--selftest" in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

_RE_FUNC_CALLS = re.compile(r"<atem:function_calls>(.*?)</atem:function_calls>", flags=re.DOTALL)
_RE_INVOKE = re.compile(r'<atem:invoke\s+name="([^"]+)"\s*>(.*?)</atem:invoke>', flags=re.DOTALL)
_RE_PARAM = re.compile(r'<atem:parameter\s+name="([^"]+)"\s*>(.*?)</atem:parameter>', flags=re.DOTALL)


class ContextLengthExceededError(ValueError):
    """Raised when prompt tokens exceed the server's static max_seq capacity."""


def _unescape_xml_attr(val: str) -> str:
    return (
        val.replace("&quot;", '"')
        .replace("&#39;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
    )


def normalize_openai_messages_for_muse(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        nm = dict(m)
        tcs = nm.get("tool_calls")
        if tcs:
            norm_tcs = []
            for tc in tcs:
                tc_copy = dict(tc)
                fn = dict(tc_copy.get("function") or {})
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    s = args.strip()
                    if not s:
                        args = {}
                    else:
                        try:
                            parsed = json.loads(s)
                            args = parsed if isinstance(parsed, dict) else {"value": parsed}
                        except json.JSONDecodeError:
                            args = {"_raw_arguments": args}
                elif not isinstance(args, dict):
                    args = {}
                fn["arguments"] = args
                tc_copy["function"] = fn
                norm_tcs.append(tc_copy)
            nm["tool_calls"] = norm_tcs
        out.append(nm)
    return out


def _coerce_atem_param(raw_val: str, expected_type: str | None) -> Any:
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


def parse_muse_agent_output(gen_ids: list[int], tok, tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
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
    Single-GPU Kumiko Runtime (krt) v3 OpenAI Chat Completions Server Backend.
    Defaults to pure standalone PCLQ (`memory_mode="full"` when no Noesis-Halo bundle is present),
    and seamlessly supports `PCLQ x Noesis-Halo` (v2 & v3 Strict Total-O(1) memory) via
    automatic bundle detection or explicit `--memory-mode noesis_halo|noesis_halo_v2|noesis_halo_v3`.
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
        audit_jsonl: Path | None = None,
    ):
        try:
            from .krt_speculative import NgramPromptDrafter, verify_draft_chain_greedy_from_preds, verify_draft_chain_sampled
            from .pclq_runtime import KumikoRuntime
        except ImportError:
            from krt_speculative import NgramPromptDrafter, verify_draft_chain_greedy_from_preds, verify_draft_chain_sampled
            from pclq_runtime import KumikoRuntime

        self._verify_sampled = verify_draft_chain_sampled
        self._verify_greedy_preds = verify_draft_chain_greedy_from_preds
        self.dev = torch.device(device)
        self.model_id = model_id
        self.max_seq = int(max_seq)
        self.prefill_chunk = int(prefill_chunk)
        self.default_reasoning_effort = default_reasoning_effort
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
        )
        self.tok = self.rt.tok
        self.text_cfg = self.rt.text_cfg
        self.memory_mode = self.rt.memory_mode
        self.is_halo_mode = self.memory_mode != "full"

        # Speculative decoding: auto enables O(1) Ngram + CUDA-Graph M=2..8 on NP4P1 Full O(T) mode
        use_spec = (speculative == "ngram") or (speculative == "auto" and self.rt.fast_np4p1)
        self.drafter = NgramPromptDrafter() if (use_spec and not self.is_halo_mode) else None
        spec_label = "ngram(graph)" if self.drafter is not None else ("off(halo)" if self.is_halo_mode else "none")
        self.halo_session = self.rt.create_halo_session() if self.is_halo_mode else None
        self.kv_cache = None if self.is_halo_mode else self.rt.create_kv_cache(max_seq=self.max_seq)
        if self.kv_cache is not None:
            self.max_seq = self.kv_cache.max_seq
            self.rt.bind_kv_cache(self.kv_cache)

        self.emb_buf = torch.zeros((1, self.text_cfg.hidden_size), device=self.dev, dtype=torch.bfloat16)
        self.out_logits = torch.zeros((self.text_cfg.vocab_size,), device=self.dev, dtype=torch.float32)
        self.out_tok_gpu = torch.zeros((1,), device=self.dev, dtype=torch.int32)
        self.spec_logits = (
            torch.empty((self.spec_max_draft + 1, self.text_cfg.vocab_size), device=self.dev, dtype=torch.float32)
            if self.drafter is not None
            else None
        )
        self.cached_ids: list[int] = []
        self._last_ingested_turns: int = 0

        # Warmup & capture pure C++/CUDA M=1 decode graph (zero dense mask, zero PyTorch ops!)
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
            f"[krt v4 READY] model={model_id} mem={self.memory_mode} max_seq={'O(1)' if self.is_halo_mode else self.max_seq} "
            f"kv={kv_dtype} ({kv_mb:.0f} MiB) lm={lm_head_dtype} "
            f"spec={spec_label} VRAM={alloc_gb:.2f} GB (C++ graph=ON)",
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

    def _sample(self, logits: torch.Tensor, temperature: float, top_p: float) -> int:
        if temperature <= 1e-5:
            return int(logits.argmax().item())
        scaled = logits / float(temperature)
        probs = torch.softmax(scaled, dim=-1)
        if 0.0 < top_p < 1.0:
            sp, si = torch.sort(probs, descending=True)
            cs = torch.cumsum(sp, dim=-1)
            mask = (cs - sp) > top_p
            sp[mask] = 0.0
            sp.div_(sp.sum().clamp(min=1e-12))
            return int(si[torch.multinomial(sp, 1)].item())
        return int(torch.multinomial(probs, 1).item())

    @torch.no_grad()
    def chat_completion(self, req: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            t0 = time.perf_counter()
            msgs = normalize_openai_messages_for_muse(req.get("messages") or [])
            tools = req.get("tools") or None
            effort = req.get("reasoning_effort") or self.default_reasoning_effort
            prompt_str = self.tok.apply_chat_template(
                msgs, tools=tools, tokenize=False, add_generation_prompt=True, reasoning_effort=effort,
            )
            prompt_ids = self.tok.encode(prompt_str, add_special_tokens=False)
            n_prompt = len(prompt_ids)
            if not self.is_halo_mode and n_prompt >= self.max_seq - 4:
                raise ContextLengthExceededError(f"Prompt length {n_prompt} exceeds max_seq={self.max_seq}")

            req_max_tok = int(req.get("max_completion_tokens") or req.get("max_tokens") or 4096)
            max_tokens = req_max_tok if self.is_halo_mode else min(req_max_tok, self.max_seq - n_prompt - 1)
            temperature = float(req.get("temperature", 0.0) or 0.0)
            top_p = float(req.get("top_p", 0.95) or 0.95)
            stop_seqs = req.get("stop")
            if isinstance(stop_seqs, str):
                stop_seqs = [stop_seqs]
            elif not isinstance(stop_seqs, list):
                stop_seqs = []

            eom_id = self.tok.convert_tokens_to_ids("<|eom|>")
            msg_id = self.tok.convert_tokens_to_ids("<|message|>")

            def _has_stop_in_public_output(gids: list[int]) -> bool:
                if not stop_seqs:
                    return False
                seg_start = 0
                for idx in range(len(gids) - 1, -1, -1):
                    if gids[idx] == eom_id:
                        seg_start = idx + 1
                        break
                seg = gids[seg_start:]
                if msg_id not in seg:
                    return False
                mi = seg.index(msg_id)
                hdr = self.tok.decode(seg[:mi], skip_special_tokens=True).strip().lower()
                if "to=self" in hdr:
                    return False
                body_tail = self.tok.decode(seg[mi + 1 :][-64:], skip_special_tokens=True)
                return any(st in body_tail for st in stop_seqs)

            hit_stop_str = False

            halo_route_info: dict[str, Any] | None = None
            if self.is_halo_mode and self.halo_session is not None:
                # Strict Total-O(1) Noesis-Halo path: reuse monotonic prefix or reset on diverged conversation
                lcp = 0
                if self.cached_ids and n_prompt > len(self.cached_ids) and prompt_ids[: len(self.cached_ids)] == self.cached_ids:
                    lcp = len(self.cached_ids)
                else:
                    self.halo_session.reset()
                    self._last_ingested_turns = 0

                # Extract latest user text for TBCR / v3 lattice routing
                last_user_txt = ""
                for m in reversed(msgs):
                    if m.get("role") == "user" and isinstance(m.get("content"), str):
                        last_user_txt = m["content"]
                        break

                t_pf0 = time.perf_counter()
                new_ids = prompt_ids[lcp:]
                if len(new_ids) > 1:
                    self.halo_session.prefill_tokens(new_ids[:-1], self.out_logits)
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

                # Optional v3 Pillar 2/3 EpistemicCrystalLattice turn crystallization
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

                next_tok = self._sample(self.out_logits, temperature, top_p)
                gen_ids = [next_tok]
                spec_steps = 0
                spec_accepted = 0
                t_dec0 = time.perf_counter()
                while len(gen_ids) < max_tokens:
                    if next_tok in self.rt.eos_ids:
                        break
                    cur_in_tok = next_tok
                    self.rt.fetch_embed_async(cur_in_tok, self.emb_buf)
                    pos, w_slot = self.halo_session.prepare_decode_step()
                    self.graph.replay()
                    self.halo_session.commit_decode_step(cur_in_tok, pos, w_slot)
                    if temperature <= 1e-5:
                        next_tok = int(self.out_tok_gpu.item())
                    else:
                        next_tok = self._sample(self.out_logits, temperature, top_p)
                    gen_ids.append(next_tok)
                torch.cuda.synchronize(self.dev)
                dt_dec = time.perf_counter() - t_dec0
                self.cached_ids = prompt_ids + gen_ids[:-1]
            else:
                lcp = 0
                lim = min(len(self.cached_ids), n_prompt - 1)
                while lcp < lim and self.cached_ids[lcp] == prompt_ids[lcp]:
                    lcp += 1
                if lcp == 0 and self.drafter is not None:
                    self.drafter.reset()

                t_pf0 = time.perf_counter()
                pos = lcp
                while pos < n_prompt:
                    end = min(pos + self.prefill_chunk, n_prompt)
                    self.rt.prefill_chunk(prompt_ids[pos:end], pos, self.kv_cache, self.out_logits)
                    pos = end
                torch.cuda.synchronize(self.dev)
                dt_pf = time.perf_counter() - t_pf0

                next_tok = self._sample(self.out_logits, temperature, top_p)
                gen_ids = [next_tok]
                full_ctx = list(prompt_ids) + [next_tok]
                cur_pos = n_prompt
                spec_steps = 0
                spec_accepted = 0
                t_dec0 = time.perf_counter()

                while len(gen_ids) < max_tokens:
                    if next_tok in self.rt.eos_ids or cur_pos >= self.max_seq - 1 or hit_stop_str:
                        break
                    draft = (
                        self.drafter.propose(full_ctx, max_draft=min(self.spec_max_draft, self.max_seq - cur_pos - 2, max_tokens - len(gen_ids)))
                        if self.drafter is not None
                        else []
                    )
                    if draft and self.spec_logits is not None:
                        if temperature <= 1e-5:
                            preds_m = self.rt.verify_spec_chain_graph(next_tok, draft, cur_pos, self.kv_cache, self.spec_logits, greedy=True)
                            new_toks, n_acc = self._verify_greedy_preds(preds_m, draft)
                        else:
                            lg_m = self.rt.verify_spec_chain_graph(next_tok, draft, cur_pos, self.kv_cache, self.spec_logits, greedy=False)
                            new_toks, n_acc = self._verify_sampled(lg_m, draft, temperature, top_p)
                        spec_steps += 1
                        spec_accepted += n_acc
                        for t in new_toks:
                            gen_ids.append(t)
                            full_ctx.append(t)
                            cur_pos += 1
                            next_tok = t
                            if t in self.rt.eos_ids or len(gen_ids) >= max_tokens or cur_pos >= self.max_seq - 1:
                                break
                            if _has_stop_in_public_output(gen_ids):
                                hit_stop_str = True
                                break
                    else:
                        self.rt.fetch_embed_async(next_tok, self.emb_buf)
                        self.kv_cache.set_pos_len_async(cur_pos, cur_pos + 1)
                        self.graph.replay()
                        if temperature <= 1e-5:
                            next_tok = int(self.out_tok_gpu.item())
                        else:
                            next_tok = self._sample(self.out_logits, temperature, top_p)
                        gen_ids.append(next_tok)
                        full_ctx.append(next_tok)
                        cur_pos += 1
                        if _has_stop_in_public_output(gen_ids):
                            hit_stop_str = True
                            break

                torch.cuda.synchronize(self.dev)
                dt_dec = time.perf_counter() - t_dec0
                self.cached_ids = prompt_ids + gen_ids[:-1]

            parsed = parse_muse_agent_output(gen_ids, self.tok, tools=tools)
            if stop_seqs and isinstance(parsed["content"], str):
                for st in stop_seqs:
                    idx = parsed["content"].find(st)
                    if idx >= 0:
                        parsed["content"] = parsed["content"][:idx]
                        hit_stop_str = True

            msg_out: dict[str, Any] = {"role": "assistant", "content": parsed["content"]}
            if parsed["reasoning_content"]:
                msg_out["reasoning_content"] = parsed["reasoning_content"]
            if parsed["tool_calls"]:
                msg_out["tool_calls"] = parsed["tool_calls"]
            finish_reason = "tool_calls" if parsed["tool_calls"] else ("stop" if (gen_ids[-1] in self.rt.eos_ids or hit_stop_str) else "length")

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
                "prompt_tokens": n_prompt,
                "cached_tokens": lcp,
                "new_prompt_tokens": new_prompt_toks,
                "completion_tokens": len(gen_ids),
                "decode_tokens": n_dec_toks,
                "max_new_budget": max_tokens,
                "finish_reason": finish_reason,
                "truncated_tool_block": False,
                "n_tool_calls": len(parsed["tool_calls"] or []),
                "prefill_ms": round(prefill_ms, 1),
                "prefill_tps": round(pre_tps, 2),
                "decode_ms": round(decode_ms, 1),
                "decode_tps": round(dec_tps, 2),
                "running_avg_prefill_tps": round(avg_pre_tps, 2),
                "running_avg_prefill_tps_ge64": round(avg_pre_ge64_tps, 2),
                "running_avg_decode_tps": round(avg_dec_tps, 2),
                "spec_steps": spec_steps,
                "spec_accepted": spec_accepted,
                "total_s": round(dt_total, 2),
            })
            print(
                f"[REQ #{self._stats_n_req}] prompt={n_prompt} (cached={lcp}, new={new_prompt_toks}) gen={len(gen_ids)} "
                f"pre={prefill_ms:.0f}ms ({pre_tps:.1f}tok/s) dec={dec_tps:.2f}tok/s | "
                f"avg_pre={avg_pre_tps:.1f}tok/s (>=64:{avg_pre_ge64_tps:.1f}) avg_dec={avg_dec_tps:.2f}tok/s | "
                f"finish={finish_reason} tc={len(parsed['tool_calls'] or [])} total={dt_total:.1f}s",
                flush=True,
            )

            usage: dict[str, Any] = {
                "prompt_tokens": n_prompt,
                "completion_tokens": len(gen_ids),
                "total_tokens": n_prompt + len(gen_ids),
                "prompt_tokens_details": {"cached_tokens": lcp},
                "prefix_cached_tokens": lcp,
                "prefill_tok_s": round(pre_tps, 1),
                "decode_tok_s": round(dec_tps, 2),
                "spec_steps": spec_steps,
                "spec_accepted": spec_accepted,
                "memory_mode": self.memory_mode,
                "latency_s": round(dt_total, 3),
            }
            if halo_route_info is not None:
                usage["noesis_halo"] = {
                    "regime": halo_route_info.get("regime"),
                    "abstained": halo_route_info.get("abstained"),
                    "recalled_slots": halo_route_info.get("recalled_slots", 0),
                }

            return {
                "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": self.model_id,
                "choices": [{"index": 0, "message": msg_out, "finish_reason": finish_reason}],
                "usage": usage,
            }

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

    def reset_cache(self) -> None:
        with self.lock:
            self.cached_ids = []
            self._last_ingested_turns = 0
            if self.kv_cache is not None:
                self.kv_cache.reset()
            if self.drafter is not None:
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
    parsed = parse_muse_agent_output(
        ids, tok, tools=[{"function": {"name": "bash", "parameters": {"properties": {"cmd": {"type": "string"}}}}}],
    )
    assert parsed["reasoning_content"] == "Thinking step.", parsed
    assert len(parsed["tool_calls"]) == 1 and parsed["tool_calls"][0]["function"]["name"] == "bash", parsed
    assert json.loads(parsed["tool_calls"][0]["function"]["arguments"]) == {"cmd": "ls -la"}, parsed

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
    # 2-bit symbol '00' -> pair (0x01, 0x09); 2-bit '01' -> (0xF9, 0x01); 1-bit '1' -> (0x01, 0x01)
    fast_w[0:256] = 2 | (0x01 << 8) | (0x09 << 16)
    fast_w[256:512] = 2 | (0xF9 << 8) | (0x01 << 16)
    fast_w[512:1024] = 1 | (0x01 << 8) | (0x01 << 16)
    reg32 = build_reg_lut32_from_fast_w(fast_w, MODE_A_G2)
    assert int(reg32[0]) == int(fast_w[0]) and int(reg32[16]) == int(fast_w[512])
    fw2_val, fw2_len = build_multisym_g2_lut(fast_w, b_raw=0)
    # Prefix '00' + '01' (bits 0001xxxxxx -> p10 in [64..127]): total len=4, val=(0x0901) | (0x01F9 << 16)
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

    print("[krt v4 CPU SELFTEST PASS]", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Kumiko Runtime (krt) v3 Single-GPU OpenAI Server")
    ap.add_argument("--selftest", action="store_true")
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
    ap.add_argument("--weight-mode", type=str, default="auto", choices=["auto", "np4p1", "bp3e4", "g2"], help="Weight storage/kernel mode: auto=np4p1 (fastest), bp3e4, or g2")
    ap.add_argument("--speculative", type=str, default="auto", choices=["auto", "none", "ngram"])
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
    ap.add_argument("--audit-jsonl", type=Path, default=None, help="Optional JSONL path for per-request speed & audit telemetry")
    args = ap.parse_args()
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
        audit_jsonl=args.audit_jsonl,
    )

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *a):
            pass

        def _send(self, code: int, obj: dict):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path in ("/v1/models", "/models"):
                self._send(200, {"object": "list", "data": [{"id": engine.model_id, "object": "model"}]})
            elif self.path == "/v1/noesis_halo/metrics":
                self._send(200, engine.get_halo_metrics())
            else:
                self._send(200, {
                    "status": "ok",
                    "engine": "kumiko-runtime-v4",
                    "model": engine.model_id,
                    "gpu": engine.rt.profile["gpu_name"],
                    "cc": engine.rt.profile["cc"],
                    "memory_mode": engine.memory_mode,
                    "halo_bundle_detected": engine.rt.halo_bundle is not None,
                    "kv_dtype": engine.rt.kv_dtype,
                    "lm_head_dtype": engine.rt.lm_head_dtype,
                    "max_seq": engine.max_seq,
                    "speed_stats": engine.get_speed_stats(),
                })

        def do_POST(self):
            if self.path in ("/v1/reset_cache", "/reset_cache"):
                engine.reset_cache()
                self._send(200, {"status": "cache_reset"})
                return
            ln = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(ln).decode("utf-8")) if ln > 0 else {}
            try:
                if self.path == "/v1/noesis_halo/revoke":
                    ent = str(req.get("entity") or "")
                    if not ent:
                        self._send(400, {"error": {"message": "entity is required", "type": "invalid_request_error"}})
                    else:
                        self._send(200, engine.revoke_halo_entity(ent))
                else:
                    self._send(200, engine.chat_completion(req))
            except ContextLengthExceededError as e:
                self._send(400, {"error": {"message": str(e), "type": "context_length_exceeded"}})
            except Exception as e:
                import traceback
                traceback.print_exc()
                self._send(500, {"error": {"message": str(e), "type": "server_error"}})

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[krt v3] Listening on http://{args.host}:{args.port}/v1/chat/completions (mem={engine.memory_mode})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
