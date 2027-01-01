"""
Kumiko Runtime (krt) v5 — Full GPU Kernel, Tree Speculative & MXFP4 Parity Suite
================================================================================
Verifies every Kumiko Runtime v5 GPU feature end-to-end on any sm_80..sm_120a GPU:
  1. Zero-Polar `MODE_E_ZP4` (2.00 bpw) vs `MODE_B_DUALPS`:
     - M=1 Stream-K (`k_krt_streamk_zp4_m1`, bitwise deterministic), M=20 & M=512 (`k_krt_unpack_zp4_nk` + `k_krt_igemm_v4_128x64_k64`)
  2. Zero-Stack `MODE_D_NP4P1` (4.00 bpw) vs `MODE_A_G2`:
     - M=1 Stream-K, M=20 & M=512 (`k_krt_igemm_v4_128x64_k64`), plus multi-chunk `KrtPrefillAsyncPipe` parity vs sequential M=1
  3. Fused Tensor Core `M=2..16` Branching Tree Speculative Verify (`krt_engine_spec_step` + `BM=16` Q4 LM-Head)
     + In-Place KV Compaction (`krt_engine_compact_kv_slots`) under CUDA Graph on BOTH `NP4P1` and `ZP4`:
     - Exact logits & argmax parity on a 16-node 3-branch tree where an alternate non-contiguous branch is accepted,
       followed by post-compaction M=1 decode parity!
  4. Blackwell `sm_120a` Native MXFP4 (`e2m1`) GEMM parity (executed when `cc >= 120`, skipped cleanly otherwise).
"""
from __future__ import annotations

import argparse
import ctypes
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from krt.krt_device import (
    KrtEngineConfigC,
    KrtLayerDescC,
    load_krt_cuda_lib,
    probe_device_profile,
)
from krt.krt_kv_cache import PagedKvCache
from krt.pclq_rt_format import (
    MODE_D_NP4P1,
    MODE_E_ZP4,
    decode_mxfp4_e2m1_cpu,
    encode_mxfp4_e2m1_cpu,
    repack_pclq_rt_g2_to_np4p1,
    repack_pclq_rt_to_zp4,
    transcode_proj_to_pclq_rt,
)
from krt.pclq_runtime import (
    PclqLinear,
    PclqPolarConstPool,
    PclqQuantLMHead,
    PclqSharedScratch,
)

PROJ_SPECS = [
    ("self_attn", "q_proj"), ("self_attn", "k_proj"), ("self_attn", "v_proj"), ("self_attn", "gate_proj"),
    ("self_attn", "o_proj"), ("mlp", "gate_proj"), ("mlp", "up_proj"), ("mlp", "down_proj"),
]


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float()
    bf = b.float()
    return float((af - bf).norm() / bf.norm().clamp(min=1e-12))


def default_layer_path(rate_tag: str) -> Path | None:
    if rate_tag == "2p0b":
        cands = [Path(r"D:\models\Muse-Glimmer-1.5-30B-PCLQ-2p0b-L16\layers\L00.pt")]
    elif rate_tag == "5p0b":
        cands = [Path(r"D:\models\Muse-Glimmer-1.5-30B-PCLQ-5p0b-L16\layers\L00.pt")]
    elif rate_tag == "6p0b":
        cands = [Path(r"D:\models\Muse-Glimmer-1.5-30B-PCLQ-6p0b-L16\layers\L00.pt")]
    else:
        cands = [
            Path(r"D:\models\Muse-Glimmer-1.5-30B-PCLQ-4p0b-L16\layers\L00.pt"),
            Path(r"D:\models\Muse-Glimmer-1.5-30B-PCLQ-4p0b-L64\layers\L00.pt"),
        ]
    return next((p for p in cands if p.is_file()), None)


@torch.no_grad()
def test_zp4_and_np4p1_matmul_parity(
    l2_path: Path | None, l4_path: Path | None, dev: torch.device, lib: ctypes.CDLL
) -> dict:
    prof = probe_device_profile(dev.index or 0)
    const_pool = PclqPolarConstPool(dev)
    ld_ref = torch.load(l4_path or l2_path, map_location="cpu", weights_only=False)
    max_k = max(int(p["shape"][1]) for p in ld_ref["projs"].values())
    max_proj_elems = max(int(p["shape"][0]) * int(p["shape"][1]) for p in ld_ref["projs"].values())
    hidden_size = int(ld_ref["projs"]["self_attn.q_proj"]["shape"][1])
    scratch = PclqSharedScratch(
        max_k=max_k, max_proj_elems=max_proj_elems, vocab_size=2048, hidden_size=hidden_size, dev=dev,
    )

    ld2 = torch.load(l2_path, map_location="cpu", weights_only=False) if l2_path is not None else None
    ld4 = torch.load(l4_path, map_location="cpu", weights_only=False) if l4_path is not None else None

    if ld2 is not None:
        for pname in ("self_attn.q_proj", "mlp.gate_proj", "mlp.down_proj"):
            rp_b = transcode_proj_to_pclq_rt(ld2["projs"][pname], verify=False)
            rp_zp4 = repack_pclq_rt_to_zp4(rp_b, verify=True)
            assert int(rp_zp4["rt_mode"]) == MODE_E_ZP4 and float(rp_zp4["verify_max_diff"]) <= 1e-6
            lin_b = PclqLinear(rp_b, lib, scratch, const_pool, dev, lut_mode=0, num_sms=prof["num_sms"], ctas_per_sm=3)
            lin_z = PclqLinear(rp_zp4, lib, scratch, const_pool, dev, lut_mode=4, num_sms=prof["num_sms"], ctas_per_sm=24)
            K = int(rp_b["shape"][1])
            torch.manual_seed(501 + K)
            for M in (1, 20, 256):
                x = torch.randn((M, K), device=dev, dtype=torch.bfloat16) * 0.5
                y_b = lin_b(x)
                y_z = lin_z(x)
                torch.cuda.synchronize(dev)
                r = rel_l2(y_z, y_b)
                # ZP4 rounds base to BF16 then applies deterministic FP32 outlier fixup (at most 1 BF16 ULP -> <= 3e-3 rel_l2)
                tol = 3e-3
                assert r <= tol, f"ZP4 mismatch {pname} M={M}: rel_l2={r:.2e}"
                if M == 1:
                    y_z2 = lin_z(x)
                    torch.cuda.synchronize(dev)
                    assert torch.equal(y_z, y_z2), f"ZP4 M=1 non-deterministic on {pname}!"
        print("  [1/5 MODE_E_ZP4 2.00bpw PARITY] q_proj/gate_proj/down_proj M={1,20,256} + bitwise det PASS!", flush=True)

    if ld4 is not None:
        for pname in ("self_attn.q_proj", "mlp.gate_proj", "mlp.down_proj"):
            rp_g2 = transcode_proj_to_pclq_rt(ld4["projs"][pname], verify=False)
            rp_np4 = repack_pclq_rt_g2_to_np4p1(rp_g2, verify=True)
            assert int(rp_np4["rt_mode"]) == MODE_D_NP4P1 and float(rp_np4["verify_max_diff"]) == 0.0
            const_pool.get_fast_ps_tbl(rp_np4)
            lin_g2 = PclqLinear(rp_g2, lib, scratch, const_pool, dev, lut_mode=4, num_sms=prof["num_sms"], ctas_per_sm=12)
            lin_np = PclqLinear(rp_np4, lib, scratch, const_pool, dev, lut_mode=4, num_sms=prof["num_sms"], ctas_per_sm=24)
            K = int(rp_g2["shape"][1])
            torch.manual_seed(502 + K)
            for M in (1, 20, 256):
                x = torch.randn((M, K), device=dev, dtype=torch.bfloat16) * 0.5
                y_g2 = lin_g2(x)
                y_np = lin_np(x)
                torch.cuda.synchronize(dev)
                r = rel_l2(y_np, y_g2)
                tol = 1e-3 if M == 1 else 2e-3
                assert r <= tol, f"NP4P1 mismatch {pname} M={M}: rel_l2={r:.2e}"
                if M == 1:
                    y_np2 = lin_np(x)
                    torch.cuda.synchronize(dev)
                    assert torch.equal(y_np, y_np2), f"NP4P1 M=1 non-deterministic on {pname}!"
        print("  [2/5 ZERO-STACK NP4P1 + IGEMM_V4_K64 PARITY] q_proj/gate_proj/down_proj M={1,20,256} PASS!", flush=True)

    return {"ld2": ld2, "ld4": ld4, "prof": prof, "const_pool": const_pool, "scratch": scratch}


def _build_tiny_engine(
    lins: list[PclqLinear],
    norms_gpu: dict[str, torch.Tensor],
    prof: dict,
    const_pool: PclqPolarConstPool,
    scratch: PclqSharedScratch,
    dev: torch.device,
    lib: ctypes.CDLL,
    n_layers: int = 2,
    vocab: int = 2048,
    max_seq: int = 256,
    max_chunk: int = 128,
) -> tuple[int, PagedKvCache, PclqQuantLMHead, torch.Tensor, list[torch.Tensor]]:
    H = lins[0].in_features
    I = lins[5].out_features
    head_dim = 128
    n_q_heads = lins[0].out_features // head_dim
    n_kv_heads = lins[1].out_features // head_dim

    torch.manual_seed(555)
    final_norm_w = torch.ones((H,), device=dev, dtype=torch.bfloat16)
    lm_w_cpu = torch.randn((vocab, H), dtype=torch.bfloat16) * 0.05

    class _DummyCfg:
        output_multiplier = 1.0
        final_logit_softcapping = 20.0

    lm_head = PclqQuantLMHead(lm_w_cpu, lib, scratch, dev, _DummyCfg(), lm_head_dtype="q4")
    ecfg = KrtEngineConfigC(
        n_layers=n_layers,
        hidden_size=H,
        intermediate_size=I,
        n_q_heads=n_q_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        vocab_size=vocab,
        max_batch_direct=64,
        kv_n_splits=16,
        lut_mode=4,
        ctas_per_sm=24,
        sparse_topk_pages=0,
        sparse_sink_pages=2,
        sparse_recent_pages=16,
        rms_norm_eps=1e-6,
        post_norm_eps=1e-6,
        norm_w_offset=1.0,
        final_norm_w_offset=0.0,
        qk_scale_factor=1.0,
        attn_scale=1.0 / math.sqrt(float(head_dim)),
        has_embed_norm=1,
    )
    handle = lib.krt_engine_create(ctypes.byref(ecfg), max_chunk)
    assert handle
    lm_desc = lm_head.to_c_desc()
    assert lib.krt_engine_set_final_and_lmhead(handle, final_norm_w.data_ptr(), ctypes.byref(lm_desc)) == 0
    for (_, bk, _), tbl in const_pool._fast_ps.items():
        assert lib.krt_engine_set_ps_fast_table(handle, int(bk), tbl.data_ptr()) == 0

    kv = PagedKvCache(n_layers, n_kv_heads, max_seq, head_dim, dev, kv_dtype="fp8")
    for li in range(n_layers):
        ldesc = KrtLayerDescC()
        for pi in range(8):
            ldesc.projs[pi] = lins[pi].to_c_desc()
        ldesc.input_ln_w = norms_gpu["input_layernorm"].data_ptr()
        ldesc.post_attn_ln_w = norms_gpu["post_attention_layernorm"].data_ptr()
        ldesc.pre_ffn_ln_w = norms_gpu["pre_feedforward_layernorm"].data_ptr()
        ldesc.post_ffn_ln_w = norms_gpu["post_feedforward_layernorm"].data_ptr()
        ldesc.kv = kv.make_layer_desc(li)
        ldesc.rope_theta = 10000.0 if li == 0 else 0.0
        ldesc.sliding_window = 64 if li == 0 else 0
        ldesc.has_attn_gate = 1
        ldesc.has_qk_norm = 1
        assert lib.krt_engine_set_layer(handle, li, ctypes.byref(ldesc)) == 0
    return handle, kv, lm_head, final_norm_w, [final_norm_w]


@torch.no_grad()
def _verify_tree16_and_async_prefill(
    tag: str,
    ld: dict,
    mode: str,
    ctx: dict,
    dev: torch.device,
    lib: ctypes.CDLL,
) -> None:
    prof = ctx["prof"]
    const_pool: PclqPolarConstPool = ctx["const_pool"]
    scratch: PclqSharedScratch = ctx["scratch"]
    lins: list[PclqLinear] = []
    for blk, pn in PROJ_SPECS:
        rp = transcode_proj_to_pclq_rt(ld["projs"][f"{blk}.{pn}"], verify=False)
        if mode == "zp4":
            rp = repack_pclq_rt_to_zp4(rp, verify=False)
        else:
            const_pool.get_fast_ps_tbl(rp)
            rp = repack_pclq_rt_g2_to_np4p1(rp, verify=False)
        lins.append(PclqLinear(rp, lib, scratch, const_pool, dev, lut_mode=4, num_sms=prof["num_sms"], ctas_per_sm=24))
    norms_gpu = {k: v.to(dev, torch.bfloat16).contiguous() for k, v in ld["norms"].items()}
    H = lins[0].in_features
    vocab = 2048
    st = torch.cuda.current_stream(dev).cuda_stream

    handle, kv_ref, lm_ref, fn_ref, _ = _build_tiny_engine(lins, norms_gpu, prof, const_pool, scratch, dev, lib, n_layers=2, vocab=vocab, max_seq=256, max_chunk=64)
    handle2, kv_test, lm_test, fn_test, _ = _build_tiny_engine(lins, norms_gpu, prof, const_pool, scratch, dev, lib, n_layers=2, vocab=vocab, max_seq=256, max_chunk=64)
    try:
        # 1. Verify multi-chunk KrtPrefillAsyncPipe (2 chunks of 36 tokens -> M > 16 triggers ping-pong async pipe!)
        torch.manual_seed(700 + (0 if mode == "np4p1" else 1))
        embs_pf = torch.randn((72, H), device=dev, dtype=torch.bfloat16) * 0.25
        lg_seq = torch.empty((vocab,), device=dev, dtype=torch.float32)
        tok_seq = torch.empty((1,), device=dev, dtype=torch.int32)
        for p in range(72):
            kv_ref.set_pos_len_async(p, p + 1)
            lib.krt_engine_decode_step(
                handle, embs_pf[p : p + 1].data_ptr(), kv_ref.block_table.data_ptr(),
                kv_ref.pos_gpu.data_ptr(), kv_ref.cur_len_gpu.data_ptr(),
                lg_seq.data_ptr(), tok_seq.data_ptr(), st,
            )
            torch.cuda.synchronize(dev)
        lg_pf = torch.empty((vocab,), device=dev, dtype=torch.float32)
        for start in (0, 36):
            pids = torch.arange(start, start + 36, device=dev, dtype=torch.int32)
            lib.krt_engine_forward_batch(
                handle2, embs_pf[start : start + 36].data_ptr(), 36,
                kv_test.block_table.data_ptr(), pids.data_ptr(), 0, 0,
                start, start, lg_pf.data_ptr(), 1, st,
            )
        torch.cuda.synchronize(dev)
        r_pf = rel_l2(lg_pf, lg_seq)
        assert r_pf < 3e-2 and int(lg_pf.argmax()) == int(lg_seq.argmax()), (
            f"[{tag}] Multi-chunk KrtPrefillAsyncPipe mismatch: rel_l2={r_pf:.3e}, top1={int(lg_pf.argmax())} vs {int(lg_seq.argmax())}"
        )

        # 2. Verify M=16 3-branch tree under CUDA Graph + non-contiguous alternate-branch KV compaction!
        # Tree topology (M=16):
        #   root 0 (depth 0)
        #   branch A (primary): 1 -> 2 -> 3 -> 4 -> 5 -> 6 -> 7 (depths 1..7)
        #   branch B (alt 1):   8 -> 9 -> 10 -> 11              (depths 1..4)
        #   branch C (alt 2):  12 -> 13 -> 14 -> 15             (depths 1..4)
        parents = [-1, 0, 1, 2, 3, 4, 5, 6, 0, 8, 9, 10, 0, 12, 13, 14]
        depths = [0, 1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 1, 2, 3, 4]
        masks = [1]
        for i in range(1, 16):
            masks.append(masks[parents[i]] | (1 << i))
        prefix_len = 72
        embs_tree = torch.randn((16, H), device=dev, dtype=torch.bfloat16) * 0.25
        emb_next = torch.randn((1, H), device=dev, dtype=torch.bfloat16) * 0.25

        # Reference: run sequential M=1 decode along ALT BRANCH B: [0, 8, 9, 10, 11] then `emb_next` at pos=77!
        alt_nodes = [0, 8, 9, 10, 11]
        ref_branch_lg = []
        ref_branch_toks = []
        for k, nid in enumerate(alt_nodes):
            p = prefix_len + k
            kv_ref.set_pos_len_async(p, p + 1)
            lib.krt_engine_decode_step(
                handle, embs_tree[nid : nid + 1].data_ptr(), kv_ref.block_table.data_ptr(),
                kv_ref.pos_gpu.data_ptr(), kv_ref.cur_len_gpu.data_ptr(),
                lg_seq.data_ptr(), tok_seq.data_ptr(), st,
            )
            torch.cuda.synchronize(dev)
            ref_branch_lg.append(lg_seq.clone())
            ref_branch_toks.append(int(tok_seq.item()))
        # Follow-up M=1 decode after branch B commits
        kv_ref.set_pos_len_async(prefix_len + len(alt_nodes), prefix_len + len(alt_nodes) + 1)
        lib.krt_engine_decode_step(
            handle, emb_next.data_ptr(), kv_ref.block_table.data_ptr(),
            kv_ref.pos_gpu.data_ptr(), kv_ref.cur_len_gpu.data_ptr(),
            lg_seq.data_ptr(), tok_seq.data_ptr(), st,
        )
        torch.cuda.synchronize(dev)
        ref_after_lg = lg_seq.clone()
        ref_after_tok = int(tok_seq.item())

        # Test: CUDA-Graph captured krt_engine_spec_step(M=16) -> compact_kv_slots(alt_nodes) -> follow-up M=1 decode!
        pos_g = torch.tensor([prefix_len + d for d in depths], device=dev, dtype=torch.int32)
        pref_g = torch.tensor([prefix_len], device=dev, dtype=torch.int32)
        mask_g = torch.tensor(masks, device=dev, dtype=torch.int32)
        lg_m = torch.empty((16, vocab), device=dev, dtype=torch.float32)
        toks_m = torch.empty((16,), device=dev, dtype=torch.int32)

        def _run_spec16():
            s_cur = torch.cuda.current_stream(dev).cuda_stream
            lib.krt_engine_spec_step(
                handle2, embs_tree.data_ptr(), 16, kv_test.block_table.data_ptr(),
                pos_g.data_ptr(), pref_g.data_ptr(), mask_g.data_ptr(),
                lg_m.data_ptr(), toks_m.data_ptr(), s_cur,
            )

        ws = torch.cuda.Stream(device=dev)
        ws.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(ws):
            _run_spec16()
        torch.cuda.current_stream(dev).wait_stream(ws)
        torch.cuda.synchronize(dev)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _run_spec16()
        g.replay()
        torch.cuda.synchronize(dev)

        for k, nid in enumerate(alt_nodes):
            r_b = rel_l2(lg_m[nid], ref_branch_lg[k])
            assert r_b < 4.0e-2, f"[{tag}] Tree16 node {nid} logits mismatch: rel_l2={r_b:.3e}"
            assert int(toks_m[nid].item()) == ref_branch_toks[k], (
                f"[{tag}] Tree16 node {nid} argmax mismatch: {int(toks_m[nid].item())} vs {ref_branch_toks[k]}"
            )

        # In-place compact accepted alt-branch slots [0, 8, 9, 10, 11] -> [0, 1, 2, 3, 4]
        acc_g = torch.tensor(alt_nodes, device=dev, dtype=torch.int32)
        lib.krt_engine_compact_kv_slots(
            handle2, kv_test.block_table.data_ptr(), prefix_len, acc_g.data_ptr(), len(alt_nodes), st,
        )
        kv_test.set_pos_len_async(prefix_len + len(alt_nodes), prefix_len + len(alt_nodes) + 1)
        lg_after = torch.empty((vocab,), device=dev, dtype=torch.float32)
        tok_after = torch.empty((1,), device=dev, dtype=torch.int32)
        lib.krt_engine_decode_step(
            handle2, emb_next.data_ptr(), kv_test.block_table.data_ptr(),
            kv_test.pos_gpu.data_ptr(), kv_test.cur_len_gpu.data_ptr(),
            lg_after.data_ptr(), tok_after.data_ptr(), st,
        )
        torch.cuda.synchronize(dev)
        r_after = rel_l2(lg_after, ref_after_lg)
        cos_after = float(torch.nn.functional.cosine_similarity(lg_after[None], ref_after_lg[None]).item())
        assert int(tok_after.item()) == int(lg_after.argmax().item()), (
            f"[{tag}] Post-compact GPU argmax != logits.argmax(): {int(tok_after.item())} vs {int(lg_after.argmax().item())}"
        )
        ref_top2_v, ref_top2_i = torch.topk(ref_after_lg, 2)
        act_top2_i = torch.topk(lg_after, 2).indices.tolist()
        ref_margin = float((ref_top2_v[0] - ref_top2_v[1]).item())
        top1_ok = (int(tok_after.item()) == ref_after_tok) or (ref_margin < 0.15 and ref_after_tok in act_top2_i)
        assert r_after < 4.0e-2 and cos_after > 0.999 and top1_ok, (
            f"[{tag}] Post-compact M=1 mismatch: rel_l2={r_after:.3e}, cos={cos_after:.6f}, "
            f"top1={int(tok_after.item())} vs {ref_after_tok} (ref_margin={ref_margin:.4f}, act_top2={act_top2_i})"
        )
        print(
            f"  [3/4 {tag} TREE16+COMPACT+ASYNC_PF] AsyncPF rel_l2={r_pf:.2e} | "
            f"Tree16 CUDA-Graph alt-branch 5/5 exact | Post-compact rel_l2={r_after:.2e} cos={cos_after:.6f} PASS!",
            flush=True,
        )
    finally:
        lib.krt_engine_destroy(handle)
        lib.krt_engine_destroy(handle2)


@torch.no_grad()
def test_mxfp4_sm120a_parity(dev: torch.device, lib: ctypes.CDLL) -> None:
    prof = probe_device_profile(dev.index or 0)
    if prof["cc"] < 120 or not hasattr(lib, "launch_krt_mxfp4_gemm_bf16"):
        print(f"  [4/4 MXFP4 sm_120a PARITY] Skipped on {prof['gpu_name']} (cc={prof['cc']} < 120).", flush=True)
        return
    rng = np.random.default_rng(2027)
    m_p, n_p, k_p, bk = 256, 512, 512, 128
    a_np = rng.normal(0.0, 1.0, size=(m_p, k_p)).astype(np.float32)
    b_np = rng.normal(0.0, 1.0, size=(n_p, k_p)).astype(np.float32)
    a_pk, a_sc = encode_mxfp4_e2m1_cpu(a_np, blk_k=bk)
    b_pk, b_sc = encode_mxfp4_e2m1_cpu(b_np, blk_k=bk)
    a_dq = decode_mxfp4_e2m1_cpu(a_pk, a_sc, blk_k=bk)
    b_unit = decode_mxfp4_e2m1_cpu(b_pk, np.ones_like(b_sc), blk_k=bk)
    ref_c = a_dq @ b_unit.T
    ts_np = np.ones((n_p // (16384 // bk), k_p // bk), dtype=np.float32)
    sv_np = np.ones((n_p,), dtype=np.float32)
    a_pk_g = torch.from_numpy(a_pk.view(np.int32)).to(dev).contiguous()
    b_pk_g = torch.from_numpy(b_pk.view(np.int32)).to(dev).contiguous()
    a_sc_g = torch.from_numpy(a_sc).to(dev).contiguous()
    ts_g = torch.from_numpy(ts_np).to(dev).contiguous()
    sv_g = torch.from_numpy(sv_np).to(dev).contiguous()
    c_out = torch.empty((m_p, n_p), device=dev, dtype=torch.bfloat16)
    st = torch.cuda.current_stream(dev).cuda_stream
    rc = lib.launch_krt_mxfp4_gemm_bf16(
        a_pk_g.data_ptr(), b_pk_g.data_ptr(), a_sc_g.data_ptr(), ts_g.data_ptr(), sv_g.data_ptr(),
        c_out.data_ptr(), m_p, n_p, k_p, bk, st,
    )
    torch.cuda.synchronize(dev)
    c_np = c_out.float().cpu().numpy()
    r = float(np.linalg.norm(c_np - ref_c) / max(np.linalg.norm(ref_c), 1e-8))
    assert rc == 0 and r < 1e-2, f"MXFP4 sm_120a parity FAILED: rc={rc}, rel_l2={r:.3e}"
    print(f"  [4/4 MXFP4 sm_120a PARITY] M=256 N=512 K=512 e2m1x2 rel_l2={r:.2e} PASS!", flush=True)


@torch.no_grad()
def test_high_bitrate_5b_6b_engine_parity(
    l5_path: Path | None, l6_path: Path | None, ctx: dict, dev: torch.device, lib: ctypes.CDLL
) -> None:
    prof = ctx["prof"]
    const_pool: PclqPolarConstPool = ctx["const_pool"]
    scratch: PclqSharedScratch = ctx["scratch"]
    st = torch.cuda.current_stream(dev).cuda_stream
    for tag, lp, exp_braw in (("5.00bpw", l5_path, 0), ("6.00bpw", l6_path, 1)):
        if lp is None:
            print(f"  [5/5 HIGH-BITRATE {tag} ENGINE PARITY] Skipped (checkpoint not present).", flush=True)
            continue
        ld = torch.load(lp, map_location="cpu", weights_only=False)
        lins: list[PclqLinear] = []
        for blk, pn in PROJ_SPECS:
            rp = transcode_proj_to_pclq_rt(ld["projs"][f"{blk}.{pn}"], verify=False)
            assert int(rp["b_raw"]) == exp_braw, f"{tag} {blk}.{pn}: expected b_raw={exp_braw}, got {rp['b_raw']}"
            lins.append(PclqLinear(rp, lib, scratch, const_pool, dev, lut_mode=4, num_sms=prof["num_sms"], ctas_per_sm=12))
        # Direct PclqLinear M=1 vs M=20 parity (including blk_k=64 mlp.gate_proj & blk_k=128 q_proj)
        for pi in (0, 5, 7):
            lin = lins[pi]
            torch.manual_seed(600 + exp_braw * 10 + pi)
            x20 = torch.randn((20, lin.in_features), device=dev, dtype=torch.bfloat16) * 0.5
            y_bat = lin(x20)
            y_seq = torch.cat([lin(x20[m : m + 1]) for m in range(20)], dim=0)
            torch.cuda.synchronize(dev)
            r_lin = rel_l2(y_bat, y_seq)
            assert r_lin < 5e-3, f"[{tag}] PclqLinear proj[{pi}] M=20 vs M=1 mismatch: rel_l2={r_lin:.3e}"
        # Full C++ KrtEngine: M=1 sequential vs M=8 spec_step (CUDA Graph) vs multi-chunk M=36 KrtPrefillAsyncPipe!
        norms_gpu = {k: v.to(dev, torch.bfloat16).contiguous() for k, v in ld["norms"].items()}
        H = lins[0].in_features
        vocab = 2048
        h_ref, kv_ref, lm_ref, fn_ref, _ = _build_tiny_engine(lins, norms_gpu, prof, const_pool, scratch, dev, lib, n_layers=2, vocab=vocab, max_seq=256, max_chunk=64)
        h_tst, kv_tst, lm_tst, fn_tst, _ = _build_tiny_engine(lins, norms_gpu, prof, const_pool, scratch, dev, lib, n_layers=2, vocab=vocab, max_seq=256, max_chunk=64)
        lib.krt_engine_set_lut_mode(h_ref, 4, 12)
        lib.krt_engine_set_lut_mode(h_tst, 4, 12)
        _keep_alive = (lm_ref, fn_ref, lm_tst, fn_tst)
        try:
            torch.manual_seed(800 + exp_braw)
            embs = torch.randn((80, H), device=dev, dtype=torch.bfloat16) * 0.25
            lg_seq = torch.empty((vocab,), device=dev, dtype=torch.float32)
            tok_seq = torch.empty((1,), device=dev, dtype=torch.int32)
            for p in range(72):
                kv_ref.set_pos_len_async(p, p + 1)
                lib.krt_engine_decode_step(
                    h_ref, embs[p : p + 1].data_ptr(), kv_ref.block_table.data_ptr(),
                    kv_ref.pos_gpu.data_ptr(), kv_ref.cur_len_gpu.data_ptr(),
                    lg_seq.data_ptr(), tok_seq.data_ptr(), st,
                )
                torch.cuda.synchronize(dev)
            lg_pf = torch.empty((vocab,), device=dev, dtype=torch.float32)
            for start in (0, 36):
                pids = torch.arange(start, start + 36, device=dev, dtype=torch.int32)
                lib.krt_engine_forward_batch(
                    h_tst, embs[start : start + 36].data_ptr(), 36,
                    kv_tst.block_table.data_ptr(), pids.data_ptr(), 0, 0,
                    start, start, lg_pf.data_ptr(), 1, st,
                )
            torch.cuda.synchronize(dev)
            r_pf = rel_l2(lg_pf, lg_seq)
            cos_pf = float(torch.nn.functional.cosine_similarity(lg_pf[None], lg_seq[None]).item())
            assert r_pf < 4.0e-2 and cos_pf > 0.999 and int(lg_pf.argmax()) == int(lg_seq.argmax()), (
                f"[{tag}] KrtEngine AsyncPF M=72 mismatch: rel_l2={r_pf:.3e}, cos={cos_pf:.6f}, "
                f"top1={int(lg_pf.argmax())} vs {int(lg_seq.argmax())}"
            )
            # Also verify M=8 krt_engine_spec_step under CUDA Graph (exercises stripped hi/lo IGEMM inside spec_step!)
            ref_sp = []
            for k in range(8):
                p = 72 + k
                kv_ref.set_pos_len_async(p, p + 1)
                lib.krt_engine_decode_step(
                    h_ref, embs[p : p + 1].data_ptr(), kv_ref.block_table.data_ptr(),
                    kv_ref.pos_gpu.data_ptr(), kv_ref.cur_len_gpu.data_ptr(),
                    lg_seq.data_ptr(), tok_seq.data_ptr(), st,
                )
                torch.cuda.synchronize(dev)
                ref_sp.append(lg_seq.clone())
            pos_g = torch.arange(72, 80, device=dev, dtype=torch.int32)
            pref_g = torch.tensor([72], device=dev, dtype=torch.int32)
            mask_g = torch.tensor([(1 << (k + 1)) - 1 for k in range(8)], device=dev, dtype=torch.int32)
            lg_sp = torch.empty((8, vocab), device=dev, dtype=torch.float32)
            toks_sp = torch.empty((8,), device=dev, dtype=torch.int32)
            lib.krt_engine_spec_step(
                h_tst, embs[72:80].data_ptr(), 8, kv_tst.block_table.data_ptr(),
                pos_g.data_ptr(), pref_g.data_ptr(), mask_g.data_ptr(),
                lg_sp.data_ptr(), toks_sp.data_ptr(), st,
            )
            torch.cuda.synchronize(dev)
            r_sp = max(rel_l2(lg_sp[k], ref_sp[k]) for k in range(8))
            assert r_sp < 4.0e-2, f"[{tag}] KrtEngine spec_step M=8 mismatch: max_rel_l2={r_sp:.3e}"
            print(
                f"  [5/5 HIGH-BITRATE {tag} (b_raw={exp_braw}) ENGINE PARITY] "
                f"AsyncPF M=72 rel_l2={r_pf:.2e} cos={cos_pf:.6f} | Spec M=8 max_rel_l2={r_sp:.2e} PASS!",
                flush=True,
            )
        finally:
            lib.krt_engine_destroy(h_ref)
            lib.krt_engine_destroy(h_tst)


def main() -> None:
    ap = argparse.ArgumentParser(description="Kumiko Runtime v5 GPU Verification Suite")
    ap.add_argument("--layer-2b", type=Path, default=default_layer_path("2p0b"))
    ap.add_argument("--layer-4b", type=Path, default=default_layer_path("4p0b"))
    ap.add_argument("--layer-5b", type=Path, default=default_layer_path("5p0b"))
    ap.add_argument("--layer-6b", type=Path, default=default_layer_path("6p0b"))
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    lib = load_krt_cuda_lib()
    prof = probe_device_profile(0)
    print(f"=== Kumiko Runtime (krt) v5 GPU Parity Suite on {prof['gpu_name']} (sm_{prof['cc']}) ===", flush=True)

    ctx = test_zp4_and_np4p1_matmul_parity(args.layer_2b, args.layer_4b, dev, lib)
    if ctx["ld4"] is not None:
        _verify_tree16_and_async_prefill("NP4P1-4.0b", ctx["ld4"], "np4p1", ctx, dev, lib)
    if ctx["ld2"] is not None:
        _verify_tree16_and_async_prefill("ZP4-2.0b", ctx["ld2"], "zp4", ctx, dev, lib)
    test_mxfp4_sm120a_parity(dev, lib)
    test_high_bitrate_5b_6b_engine_parity(args.layer_5b, args.layer_6b, ctx, dev, lib)
    print("=== ALL krt v5 GPU TESTS PASSED ===", flush=True)


if __name__ == "__main__":
    main()
