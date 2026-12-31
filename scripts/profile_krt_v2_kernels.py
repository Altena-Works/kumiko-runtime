"""
Kumiko Runtime (krt) v2 — Per-Kernel Micro-Profiler (< 450 MiB VRAM)
====================================================================
Measures exact CUDA-event latency, effective GDDR7 bandwidth (GB/s), and TOPS
for every hot kernel on real Muse-Glimmer-1.5-30B-PCLQ-4p0b L00.pt weights:
  1. R1 Decode M=1: Q+K+V+AttnGate (4-proj fused), o_proj, Gate+Up (2-proj fused), down_proj
     across LUT modes (smem/regl0/l1tex/dual), multisym (0/1), and ctas_per_sm
  2. Q4_0 Group-64 LM-Head (V=202,048, K=6,656, M=1 and M=4)
  3. R2 Speculative Verify (M=6) & R3 Fused Medium-Batch (M=48)
  4. R4 Prefill (M=256, M=512): unpack_nk (GB/s) + igemm_v2_128x128 (TOPS) separately
  5. Paged KV Attention: Decode M=1 (T=128, 2048, 8192) + Prefill (M=256/512 at T=512, 4096)
  6. 1-Layer Pure C++ Engine E2E (CUDA-Graph M=1 Decode -> projected 52L tok/s; Prefill M=512)
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from krt.krt_device import (
    KrtEngineConfigC,
    KrtLayerDescC,
    LUT_ID_TO_NAME,
    load_krt_cuda_lib,
    probe_device_profile,
)
from krt.krt_kv_cache import KV_DTYPE_MAP, PagedKvCache
from krt.pclq_rt_format import transcode_proj_to_pclq_rt
from krt.pclq_runtime import (
    PclqLinear,
    PclqPolarConstPool,
    PclqQuantLMHead,
    PclqSharedScratch,
    launch_krt_streamk_multi_m1_py,
)


def bench_cuda_us(fn, dev: torch.device, warmup: int = 8, iters: int = 40) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(dev)
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    ev1.synchronize()
    return ev0.elapsed_time(ev1) * 1000.0 / iters


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--l00", type=Path, required=True, help="Path to a PCLQ layer checkpoint (e.g. L00.pt)")
    ap.add_argument("--tables-dir", type=Path, default=None, help="Optional PCLQ table directory")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    dev = torch.device(args.device)
    lib = load_krt_cuda_lib()
    prof = probe_device_profile(dev.index or 0)
    stream = torch.cuda.current_stream(dev).cuda_stream
    print(f"[PROFILE] {prof['gpu_name']} sm_{prof['cc']} SMs={prof['num_sms']} L2={prof['l2_bytes']//(1024**2)}MiB", flush=True)

    ld = torch.load(args.l00, map_location="cpu", weights_only=False)
    const_pool = PclqPolarConstPool(dev)
    H, I, n_q, n_kv, hd = 6656, 19968, 32, 2, 128
    scratch = PclqSharedScratch(I, I * H, 1024, H, dev, max_direct_b=64, need_bf16_unpack=False)

    specs = [
        ("self_attn", "q_proj"), ("self_attn", "k_proj"), ("self_attn", "v_proj"), ("self_attn", "gate_proj"),
        ("self_attn", "o_proj"), ("mlp", "gate_proj"), ("mlp", "up_proj"), ("mlp", "down_proj"),
    ]
    rts = [transcode_proj_to_pclq_rt(ld["projs"][f"{b}.{p}"], verify=False, tables_dir=args.tables_dir) for b, p in specs]
    layer_rt_bytes = sum(int(rt["rt_buf"].numel()) for rt in rts)
    print(f"  1-layer PCLQ-RT weight bytes = {layer_rt_bytes / 1e6:.2f} MB (52L = {52 * layer_rt_bytes / 1e9:.2f} GB)", flush=True)

    results: dict = {"profile": prof, "layer_rt_bytes": layer_rt_bytes}

    # --- 1. R1 M=1 Sweep on mlp.gate+up (largest fused proj, 2x 19968x6656) ---
    r1_sweep = {}
    x_h = torch.randn((1, H), device=dev, dtype=torch.bfloat16)
    xq_m = scratch.xq_multi[:4, :1, :H].contiguous()
    sc_m = scratch.sc_multi[:4, :1, : H // 64].contiguous()
    y_gate = torch.empty((1, I), device=dev, dtype=torch.bfloat16)
    y_up = torch.empty((1, I), device=dev, dtype=torch.bfloat16)
    gu_bytes = int(rts[5]["rt_buf"].numel() + rts[6]["rt_buf"].numel())

    print("\n--- [1] R1 M=1 Stream-K Sweep (mlp.gate+up, {:.2f} MB) ---".format(gu_bytes / 1e6), flush=True)
    for ms in (False, True):
        p_g = PclqLinear(rts[5], lib, scratch, const_pool, dev, lut_mode=0, enable_multisym_lut=ms, num_sms=prof["num_sms"])
        p_u = PclqLinear(rts[6], lib, scratch, const_pool, dev, lut_mode=0, enable_multisym_lut=ms, num_sms=prof["num_sms"])
        for lm in (0, 2, 3, 4, 5, 6):
            cps_list = (2, 3, 4) if lm < 4 else (8, 12, 16)
            for cps in cps_list:
                p_g.lut_mode = lm; p_u.lut_mode = lm
                p_g.ctas_per_sm = cps; p_u.ctas_per_sm = cps
                us = bench_cuda_us(
                    lambda: launch_krt_streamk_multi_m1_py(
                        [p_g, p_u], xq_m, sc_m, [y_gate, y_up], scratch,
                        lut_mode=lm, num_sms=prof["num_sms"], ctas_per_sm=cps,
                        enable_multisym_lut=ms, stream=stream,
                    ),
                    dev, warmup=6, iters=30,
                )
                gbs = (gu_bytes / 1e9) / (us * 1e-6)
                k = f"ms{int(ms)}_{LUT_ID_TO_NAME[lm]}_cps{cps}"
                r1_sweep[k] = {"us": round(us, 2), "gb_s": round(gbs, 1)}
                print(f"  {k:20s}: {us:6.2f} us | {gbs:6.1f} GB/s", flush=True)
        del p_g, p_u
    results["r1_gu_sweep"] = r1_sweep
    best_r1_key = min(r1_sweep, key=lambda k: r1_sweep[k]["us"])
    print(f"  >> BEST R1 gate+up: {best_r1_key} = {r1_sweep[best_r1_key]['us']} us ({r1_sweep[best_r1_key]['gb_s']} GB/s)", flush=True)

    # Build full layer with best R1 settings (ms=False, lm=3 or best)
    best_ms = best_r1_key.startswith("ms1")
    best_lm_name = best_r1_key.split("_")[1]
    best_lm = {v: k for k, v in LUT_ID_TO_NAME.items()}[best_lm_name]
    best_cps = int(best_r1_key.split("cps")[1])
    projs = [PclqLinear(rt, lib, scratch, const_pool, dev, lut_mode=best_lm, enable_multisym_lut=best_ms, num_sms=prof["num_sms"], ctas_per_sm=best_cps) for rt in rts]

    # --- 2. R4 Prefill Breakdown: unpack_nk vs igemm_v2_128x128 (mlp.gate_proj, M=256 and M=512) ---
    print("\n--- [2] R4 Prefill Breakdown (mlp.gate_proj [19968x6656] & down_proj [6656x19968]) ---", flush=True)
    r4_res = {}
    for idx_p, pname in ((5, "mlp.gate"), (7, "mlp.down")):
        p = projs[idx_p]
        N, K = p.out_features, p.in_features
        rt_b = int(rts[idx_p]["rt_buf"].numel())
        out_b = N * K  # INT8 output
        d = p.dec
        us_unp = bench_cuda_us(
            lambda: lib.launch_pclq_unpack_nk(
                p.rt_buf.data_ptr(), p.tile_off_16b.data_ptr(),
                p.info_mask_T.data_ptr(), p.dither_T.data_ptr(), p.prefix_popc_T.data_ptr(),
                d["fw0"].data_ptr(), d["fl0"].data_ptr(), d["fw1"].data_ptr(), d["fl1"].data_ptr(),
                d["fc0"].data_ptr(), d["fi0"].data_ptr(), d["cl0"].data_ptr(), d["ml0"], d["sp0"].data_ptr(),
                d["fc1"].data_ptr(), d["fi1"].data_ptr(), d["cl1"].data_ptr(), d["ml1"], d["sp1"].data_ptr(),
                scratch.w_i8.data_ptr(), scratch.tile_scales.data_ptr(),
                p.rt_mode, p.blk_k, p.b_raw, d["is_rle0"], d["is_rle1"],
                N, p.n_kblk, p.k0, p.max_tile_bytes, stream,
            ),
            dev, warmup=5, iters=25,
        )
        unp_gbs = ((rt_b + out_b) / 1e9) / (us_unp * 1e-6)
        r4_res[f"{pname}_unpack"] = {"us": round(us_unp, 1), "eff_gb_s": round(unp_gbs, 1)}
        print(f"  {pname:10s} unpack_nk: {us_unp:7.1f} us | {unp_gbs:6.1f} GB/s (R+W={(rt_b+out_b)/1e6:.1f}MB)", flush=True)

        for M in (256, 512):
            xq_b = torch.randint(-127, 127, (M, K), device=dev, dtype=torch.int8)
            sc_b = torch.ones((M, p.n_kblk), device=dev, dtype=torch.float32)
            y_b = torch.empty((M, N), device=dev, dtype=torch.bfloat16)
            us_gemm = bench_cuda_us(
                lambda: lib.launch_pclq_igemm_tilescaled_bf16(
                    xq_b.data_ptr(), scratch.w_i8.data_ptr(), sc_b.data_ptr(), scratch.tile_scales.data_ptr(),
                    p.sv_f32.data_ptr(), y_b.data_ptr(), M, N, K, p.blk_k, stream,
                ),
                dev, warmup=5, iters=25,
            )
            tops = (2.0 * M * N * K / 1e12) / (us_gemm * 1e-6)
            r4_res[f"{pname}_igemm_M{M}"] = {"us": round(us_gemm, 1), "tops": round(tops, 1)}
            print(f"  {pname:10s} igemm M={M:3d}: {us_gemm:7.1f} us | {tops:6.1f} TOPS (total R4={us_unp+us_gemm:.1f} us)", flush=True)
            del xq_b, sc_b, y_b
    results["r4"] = r4_res

    # --- 3. R2 (M=6) & R3 (M=48) on mlp.gate ---
    print("\n--- [3] R2 (M=6) & R3 (M=48) on mlp.gate [19968x6656] ---", flush=True)
    r23 = {}
    p_g = projs[5]
    for M, tag in ((6, "R2_M6"), (48, "R3_M48")):
        xm = torch.randn((M, H), device=dev, dtype=torch.bfloat16)
        us = bench_cuda_us(lambda: p_g(xm), dev, warmup=5, iters=20)
        gbs = (int(rts[5]["rt_buf"].numel()) / 1e9) / (us * 1e-6)
        r23[tag] = {"us": round(us, 1), "wt_gb_s": round(gbs, 1)}
        print(f"  {tag:10s}: {us:7.1f} us | weight_bw={gbs:6.1f} GB/s", flush=True)
        del xm
    results["r2_r3"] = r23

    # --- 4. Q4_0 LM-Head (V=202,048, K=6,656 — real Muse-Glimmer size! ~710 MB -> use V=65536 to stay <250MB and scale) ---
    print("\n--- [4] Q4_0 LM-Head (V=65,536, K=6,656; scaled to V=202,048) ---", flush=True)
    V_test = 65536
    W_lm = torch.randn((V_test, H), dtype=torch.bfloat16) * 0.02
    class _Cfg:
        output_multiplier = 0.19611613513818404
        final_logit_softcapping = 20.0
    lm_sc = PclqSharedScratch(H, H * 16, V_test, H, dev, max_direct_b=16)
    lm_q4 = PclqQuantLMHead(W_lm, lib, lm_sc, dev, _Cfg(), lm_head_dtype="q4")
    del W_lm
    lm_bytes = lm_q4.w_pack.numel() * 4 + lm_q4.w_sc.numel() * 2
    x_lm1 = torch.randn((1, H), device=dev, dtype=torch.bfloat16)
    us_lm1 = bench_cuda_us(lambda: lm_q4(x_lm1), dev, warmup=6, iters=30)
    lm_gbs = (lm_bytes / 1e9) / (us_lm1 * 1e-6)
    est_202k_us = us_lm1 * (202048.0 / V_test)
    results["q4_lmhead_m1"] = {"us_65k": round(us_lm1, 1), "est_202k_us": round(est_202k_us, 1), "gb_s": round(lm_gbs, 1)}
    print(f"  Q4_0 LM-Head M=1 (V=65K): {us_lm1:6.1f} us | {lm_gbs:6.1f} GB/s | est V=202K: {est_202k_us:6.1f} us", flush=True)
    del lm_q4, lm_sc, x_lm1
    torch.cuda.empty_cache()

    # --- 5. Paged KV Attention (FP8): Decode M=1 & Prefill M=512 ---
    print("\n--- [5] Paged KV Attention (FP8, 32Q:2KV, hd=128) ---", flush=True)
    kv_res = {}
    kv = PagedKvCache(1, n_kv, max_seq=8192, head_dim=hd, dev=dev, kv_dtype="fp8")
    q1 = torch.randn((n_q, hd), device=dev, dtype=torch.bfloat16)
    part_o = torch.empty((n_q, 8, hd), device=dev, dtype=torch.float32)
    part_m = torch.empty((n_q, 8), device=dev, dtype=torch.float32)
    part_l = torch.empty((n_q, 8), device=dev, dtype=torch.float32)
    out1 = torch.empty((n_q, hd), device=dev, dtype=torch.bfloat16)
    attn_scale = 1.0 / math.sqrt(hd)
    for T in (128, 2048, 8192):
        kv.cur_len_gpu.fill_(T)
        us_d = bench_cuda_us(
            lambda: lib.launch_krt_gqa_paged_decode(
                q1.data_ptr(), kv.k_pools[0].data_ptr(), kv.v_pools[0].data_ptr(),
                kv.k_scales[0].data_ptr(), kv.v_scales[0].data_ptr(), 0, 0,
                KV_DTYPE_MAP["fp8"], kv.max_pages, kv.block_table.data_ptr(), kv.cur_len_gpu.data_ptr(),
                0, 0, part_o.data_ptr(), part_m.data_ptr(), part_l.data_ptr(), out1.data_ptr(),
                n_q, n_kv, hd, 8, 0, attn_scale, 0, stream,
            ),
            dev, warmup=6, iters=30,
        )
        kv_res[f"decode_T{T}"] = round(us_d, 2)
        print(f"  Paged Decode FP8 T={T:4d}: {us_d:6.2f} us (52L = {52*us_d/1000:.2f} ms)", flush=True)
    for M_pf, sp_pf in ((512, 0), (512, 3584)):
        qm = torch.randn((M_pf, n_q, hd), device=dev, dtype=torch.bfloat16)
        om = torch.empty((M_pf, n_q, hd), device=dev, dtype=torch.bfloat16)
        us_p = bench_cuda_us(
            lambda: lib.launch_krt_gqa_paged_prefill_or_tree(
                qm.data_ptr(), kv.k_pools[0].data_ptr(), kv.v_pools[0].data_ptr(),
                kv.k_scales[0].data_ptr(), kv.v_scales[0].data_ptr(),
                KV_DTYPE_MAP["fp8"], kv.max_pages, kv.block_table.data_ptr(), 0, 0,
                om.data_ptr(), M_pf, n_q, n_kv, hd, sp_pf, sp_pf, 0, attn_scale, stream,
            ),
            dev, warmup=3, iters=15,
        )
        kv_res[f"prefill_M{M_pf}_start{sp_pf}"] = round(us_p, 1)
        print(f"  Paged Prefill FP8 M={M_pf} start={sp_pf:4d}: {us_p:7.1f} us (52L = {52*us_p/1000:.1f} ms)", flush=True)
        del qm, om

    # --- 6. 1-Layer Pure C++ Engine E2E (CUDA-Graph M=1 Decode & M=512 Prefill) ---
    print("\n--- [6] 1-Layer Pure C++ Engine E2E (Projected 52-Layer Speed) ---", flush=True)
    norms = {k: v.to(dev, torch.bfloat16).contiguous() for k, v in ld["norms"].items()}
    final_w = torch.ones((H,), device=dev, dtype=torch.bfloat16)
    ecfg = KrtEngineConfigC(
        n_layers=1, hidden_size=H, intermediate_size=I, n_q_heads=n_q, n_kv_heads=n_kv, head_dim=hd,
        vocab_size=1024, max_batch_direct=64, kv_n_splits=8, lut_mode=best_lm, ctas_per_sm=best_cps,
        sparse_topk_pages=0, sparse_sink_pages=2, sparse_recent_pages=64,
        rms_norm_eps=1e-5, post_norm_eps=1e-8, norm_w_offset=1.0, final_norm_w_offset=0.0,
        qk_scale_factor=3.87, attn_scale=attn_scale, has_embed_norm=0,
    )
    eng = lib.krt_engine_create(ctypes.byref(ecfg), 512)
    ly = KrtLayerDescC()
    for i in range(8):
        ly.projs[i] = projs[i].to_c_desc()
    ly.input_ln_w = norms["input_layernorm"].data_ptr()
    ly.post_attn_ln_w = norms["post_attention_layernorm"].data_ptr()
    ly.pre_ffn_ln_w = norms["pre_feedforward_layernorm"].data_ptr()
    ly.post_ffn_ln_w = norms["post_feedforward_layernorm"].data_ptr()
    ly.kv = kv.make_layer_desc(0)
    ly.rope_theta = 500000.0
    ly.sliding_window = 0
    ly.has_attn_gate = 1
    ly.has_qk_norm = 1
    lib.krt_engine_set_layer(eng, 0, ctypes.byref(ly))
    lib.krt_engine_set_final_and_lmhead(eng, final_w.data_ptr(), 0)

    emb1 = torch.randn((1, H), device=dev, dtype=torch.bfloat16)
    kv.pos_gpu.fill_(255); kv.cur_len_gpu.fill_(256)
    s_cap = torch.cuda.Stream(device=dev)
    s_cap.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s_cap):
        for _ in range(2):
            lib.krt_engine_decode_step(eng, emb1.data_ptr(), kv.block_table.data_ptr(), kv.pos_gpu.data_ptr(), kv.cur_len_gpu.data_ptr(), 0, 0, s_cap.cuda_stream)
    torch.cuda.current_stream(dev).wait_stream(s_cap)
    torch.cuda.synchronize(dev)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        lib.krt_engine_decode_step(eng, emb1.data_ptr(), kv.block_table.data_ptr(), kv.pos_gpu.data_ptr(), kv.cur_len_gpu.data_ptr(), 0, 0, torch.cuda.current_stream(dev).cuda_stream)
    torch.cuda.synchronize(dev)
    us_1l_dec = bench_cuda_us(lambda: g.replay(), dev, warmup=10, iters=60)
    proj_52l_dec_ms = (52.0 * us_1l_dec + est_202k_us) / 1000.0
    proj_dec_toks = 1000.0 / proj_52l_dec_ms

    emb512 = torch.randn((512, H), device=dev, dtype=torch.bfloat16)
    us_1l_pf512 = bench_cuda_us(
        lambda: lib.krt_engine_forward_batch(eng, emb512.data_ptr(), 512, kv.block_table.data_ptr(), 0, 0, 0, 0, 0, 0, 1, stream),
        dev, warmup=3, iters=10,
    )
    proj_52l_pf512_ms = (52.0 * us_1l_pf512) / 1000.0
    proj_pf512_toks = 512.0 / (proj_52l_pf512_ms / 1000.0)

    results["engine_1layer"] = {
        "decode_1l_us": round(us_1l_dec, 1),
        "decode_1l_eff_gb_s": round((layer_rt_bytes / 1e9) / (us_1l_dec * 1e-6), 1),
        "proj_52l_decode_ms": round(proj_52l_dec_ms, 2),
        "proj_52l_decode_tok_s": round(proj_dec_toks, 2),
        "prefill512_1l_us": round(us_1l_pf512, 1),
        "proj_52l_prefill512_ms": round(proj_52l_pf512_ms, 1),
        "proj_52l_prefill512_tok_s": round(proj_pf512_toks, 1),
    }
    print(f"  1L Decode (CUDA Graph, T=256): {us_1l_dec:6.1f} us ({results['engine_1layer']['decode_1l_eff_gb_s']:.1f} GB/s) -> proj 52L+LM = {proj_52l_dec_ms:.2f} ms ({proj_dec_toks:.2f} tok/s)", flush=True)
    print(f"  1L Prefill M=512 (T=512):      {us_1l_pf512:7.1f} us -> proj 52L = {proj_52l_pf512_ms:.1f} ms ({proj_pf512_toks:.1f} tok/s)", flush=True)

    lib.krt_engine_destroy(eng)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
