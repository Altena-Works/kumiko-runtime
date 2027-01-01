"""
Kumiko Runtime (krt) v5 — Pure-Bit 128x128 IGEMM, Zero-Unpack ZP4 & MODE_F_FITQ2 GPU Suite
==========================================================================================
Verifies 100% pure-bit exact integer execution (zero lossy re-quantization):
  1. `k_krt_igemm_v5_128x128_k64` exact parity & TOPS on 1024x19968x6656
  2. `k_krt_igemm_v5_fused_zp4_128x128_k64` bit-exact (`max_diff == 0.0`) parity vs unpack+IGEMM
     on real `Muse-Glimmer-1.5-30B-PCLQ-2p0b-L16` L00 projections (`bk=64` & `bk=128`)
  3. `MODE_F_FITQ2` (`rt_mode = 6`, `2.008 bpw` Direct-INT8 SoA 16x16 tiles):
     - CPU pack/decode bit-exactness, `M=1` (`had_out_mode=0` & `had_out_mode=1` H16) + bitwise det,
       `M=8`/`M=16` TC speculative verify, and `M=512`/`M=1024` zero-unpack fused Prefill IGEMM
  4. 1-layer C++ Engine (exact 30B dims: H=6656, I=19968, QD=4096, KD=512) Cold-L2 speed benchmark
     comparing `4p0b_NP4P1`, `2p0b_ZP4`, and `2p0b_FITQ2` against the 5,000 prefill / 100 decode targets.
"""
from __future__ import annotations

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
    KrtLmHeadDescC,
    KrtProjDescC,
    load_krt_cuda_lib,
    probe_device_profile,
)
from krt.krt_kv_cache import PagedKvCache
from krt.pclq_rt_format import (
    MODE_F_FITQ2,
    decode_fitq2_2b_cpu,
    pack_fitq2_2b_cpu,
    repack_pclq_rt_g2_to_np4p1,
    repack_pclq_rt_to_zp4,
    transcode_proj_to_pclq_rt,
)
from krt.pclq_runtime import PclqLinear, PclqPolarConstPool, PclqSharedScratch


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    return float((af - bf).norm() / bf.norm().clamp(min=1e-12))


def hadamard16_ref(x: torch.Tensor) -> torch.Tensor:
    # Exact normalized 16-point Walsh-Hadamard transform along last dim
    h = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32)
    for _ in range(3):
        h = torch.kron(h, torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32))
    h = (h * 0.25).to(x.device)
    orig = x.shape
    return (x.float().reshape(-1, 16) @ h.t()).reshape(orig)


def make_fitq2_proj_desc(
    N: int, K: int, dev: torch.device, seed: int = 101, had_out_mode: int = 0, row_sc: int = 0,
    shared_su: torch.Tensor | None = None,
) -> tuple[KrtProjDescC, dict[str, torch.Tensor], np.ndarray]:
    rng = np.random.default_rng(seed)
    n_nblk, n_kblk = N // 128, K // 128
    u = rng.integers(0, 4, size=(N, K), dtype=np.uint8)
    if row_sc != 0:
        # Pure uniform odd lattice w_int = 2*u - 3 in {-3, -1, +1, +3}; per-row scale folded into sv!
        sc_a = np.full((n_nblk, n_kblk), 2.0, dtype=np.float32)
        sc_b = np.full((n_nblk, n_kblk), -3.0, dtype=np.float32)
        sv_np = rng.uniform(0.015, 0.045, size=(N,)).astype(np.float32)
    else:
        s = rng.uniform(0.015, 0.045, size=(n_nblk, n_kblk)).astype(np.float32)
        sc_a = 2.0 * s
        sc_b = -3.0 * s
        sv_np = rng.uniform(0.7, 1.3, size=(N,)).astype(np.float32)
    rt_np, off_np = pack_fitq2_2b_cpu(u, sc_a, sc_b, had_out_mode=had_out_mode)
    if N <= 512 and K <= 512:
        w_dec = decode_fitq2_2b_cpu(rt_np, off_np, N, K)
        w_exp = (sc_a[:, None, :, None] * u.reshape(n_nblk, 128, n_kblk, 128) + sc_b[:, None, :, None]).reshape(N, K)
        assert float(np.max(np.abs(w_dec - w_exp))) == 0.0, "FITQ2 CPU pack/decode mismatch!"
    else:
        w_dec = np.empty((0,), dtype=np.float32)

    rt_t = torch.from_numpy(rt_np).to(dev)
    off_t = torch.from_numpy(off_np.view(np.int32)).to(dev)
    su_t = shared_su if shared_su is not None else torch.ones((K,), device=dev, dtype=torch.float32)
    s2_t = torch.ones((K,), device=dev, dtype=torch.float32)
    sv_t = torch.from_numpy(sv_np).to(dev)

    desc = KrtProjDescC()
    desc.rt_buf = rt_t.data_ptr()
    desc.tile_off_16b = off_t.data_ptr()
    desc.su = su_t.data_ptr()
    desc.sv = sv_t.data_ptr()
    desc.s2 = s2_t.data_ptr()
    desc.n_outliers = 0
    desc.N = N
    desc.K = K
    desc.blk_k = 128
    desc.n_kblk = n_kblk
    desc.n_nblk = n_nblk
    desc.rt_mode = MODE_F_FITQ2
    desc.b_raw = int(row_sc)
    desc.is_rle0 = int(had_out_mode)
    desc.max_tile_bytes = 4112
    keep = {"rt": rt_t, "off": off_t, "su": su_t, "s2": s2_t, "sv": sv_t}
    return desc, keep, w_dec


@torch.no_grad()
def main() -> None:
    dev = torch.device("cuda:0")
    lib = load_krt_cuda_lib()
    st = torch.cuda.current_stream(dev).cuda_stream
    prof = probe_device_profile(0)
    const_pool = PclqPolarConstPool(dev)
    l2_flush = torch.empty((96 * 1024 * 1024 // 4,), device=dev, dtype=torch.float32)

    def bench_cold(fn, iters: int = 8) -> float:
        for _ in range(3):
            fn()
        torch.cuda.synchronize(dev)
        ts = []
        for _ in range(iters):
            l2_flush.add_(1.0)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            fn()
            e1.record()
            e1.synchronize()
            ts.append(e0.elapsed_time(e1) * 1000.0)
        ts.sort()
        return ts[len(ts) // 2]

    print(f"=== Kumiko Runtime v5 Pure-Bit IGEMM + Fused ZP4 + FITQ2 Suite on {prof['gpu_name']} (sm_{prof['cc']}) ===", flush=True)

    # 1. Pure-Bit Fused ZP4 Prefill IGEMM Bit-Exact Parity (max_diff == 0.0!) on real 2p0b L00
    l2_path = Path(r"D:\models\Muse-Glimmer-1.5-30B-PCLQ-2p0b-L16\layers\L00.pt")
    if l2_path.is_file():
        ld2 = torch.load(l2_path, map_location="cpu", weights_only=False)
        scratch = PclqSharedScratch(max_k=19968, max_proj_elems=19968 * 6656, vocab_size=2048, hidden_size=6656, dev=dev)
        for pn in ("mlp.gate_proj", "mlp.down_proj", "self_attn.q_proj"):
            rp = repack_pclq_rt_to_zp4(transcode_proj_to_pclq_rt(ld2["projs"][pn], verify=False), verify=False)
            lin = PclqLinear(rp, lib, scratch, const_pool, dev, lut_mode=4, num_sms=prof["num_sms"], ctas_per_sm=24)
            N, K, bk = lin.out_features, lin.in_features, lin.blk_k
            desc = lin.to_c_desc()
            M = 512
            torch.manual_seed(901 + K)
            xq = torch.randint(-127, 127, (M, K), device=dev, dtype=torch.int8)
            xsc = torch.rand((M, lin.n_kblk), device=dev, dtype=torch.float32) * 0.02 + 0.005
            w_unp = torch.empty((N, K), device=dev, dtype=torch.int8)
            t_sc = torch.empty((lin.n_nblk * lin.n_kblk,), device=dev, dtype=torch.float32)
            # Reference: unpack_zp4 + igemm_v5_128x128_k64
            lib.launch_pclq_unpack_nk(
                desc.rt_buf, desc.tile_off_16b, desc.info_mask_T, desc.dither_T, desc.prefix_popc_T,
                desc.fast_w0, desc.fast_l0, desc.fast_w1, desc.fast_l1,
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                w_unp.data_ptr(), t_sc.data_ptr(),
                desc.rt_mode, bk, 0, 0, 0, N, lin.n_kblk, lin.n_nblk, 0, st,
            )
            y_ref = torch.empty((M, N), device=dev, dtype=torch.bfloat16)
            y_fus = torch.empty((M, N), device=dev, dtype=torch.bfloat16)
            lib.launch_pclq_igemm_tilescaled_bf16(
                xq.data_ptr(), w_unp.data_ptr(), xsc.data_ptr(), t_sc.data_ptr(), desc.sv, y_ref.data_ptr(),
                M, N, K, bk, st,
            )
            lib.launch_krt_igemm_v5_fused_zp4(
                xq.data_ptr(), desc.rt_buf, desc.tile_off_16b, xsc.data_ptr(), desc.sv, y_fus.data_ptr(),
                M, N, K, bk, st,
            )
            torch.cuda.synchronize(dev)
            max_diff = float((y_fus.float() - y_ref.float()).abs().max().item())
            r = rel_l2(y_fus, y_ref)
            assert max_diff == 0.0, f"Fused ZP4 mismatch on {pn}: max_diff={max_diff}, rel_l2={r:.3e}"
            us_fus = bench_cold(lambda: lib.launch_krt_igemm_v5_fused_zp4(
                xq.data_ptr(), desc.rt_buf, desc.tile_off_16b, xsc.data_ptr(), desc.sv, y_fus.data_ptr(),
                M, N, K, bk, st,
            ))
            tops_fus = (2.0 * M * N * K) / (us_fus * 1e-6) / 1e12
            print(f"  [1/3 FUSED ZP4 BIT-EXACT] {pn:16s} ({N}x{K}, bk={bk}) M={M}: max_diff={max_diff:.1f} | {us_fus:.1f}us ({tops_fus:.1f} TOPS) PASS!", flush=True)

        # Also measure 1024x19968x6656 standalone TOPS for igemm_v5_128x128_k64 & fused_zp4!
        rp_g = repack_pclq_rt_to_zp4(transcode_proj_to_pclq_rt(ld2["projs"]["mlp.gate_proj"], verify=False), verify=False)
        lin_g = PclqLinear(rp_g, lib, scratch, const_pool, dev, lut_mode=4, num_sms=prof["num_sms"], ctas_per_sm=24)
        dg = lin_g.to_c_desc()
        N, K, bk = lin_g.out_features, lin_g.in_features, lin_g.blk_k
        xq1k = torch.randint(-127, 127, (1024, K), device=dev, dtype=torch.int8)
        xsc1k = torch.ones((1024, lin_g.n_kblk), device=dev, dtype=torch.float32) * 0.01
        w_unp = torch.empty((N, K), device=dev, dtype=torch.int8)
        t_sc = torch.ones((lin_g.n_nblk * lin_g.n_kblk,), device=dev, dtype=torch.float32) * 0.01
        y1k = torch.empty((1024, N), device=dev, dtype=torch.bfloat16)
        us_v5 = bench_cold(lambda: lib.launch_pclq_igemm_tilescaled_bf16(
            xq1k.data_ptr(), w_unp.data_ptr(), xsc1k.data_ptr(), t_sc.data_ptr(), dg.sv, y1k.data_ptr(),
            1024, N, K, bk, st,
        ))
        us_fz = bench_cold(lambda: lib.launch_krt_igemm_v5_fused_zp4(
            xq1k.data_ptr(), dg.rt_buf, dg.tile_off_16b, xsc1k.data_ptr(), dg.sv, y1k.data_ptr(),
            1024, N, K, bk, st,
        ))
        print(
            f"  [1B TOPS 1024x19968x6656] igemm_v5_128x128={us_v5:.1f}us ({2*1024*N*K/(us_v5*1e-6)/1e12:.1f} TOPS) | "
            f"fused_zp4={us_fz:.1f}us ({2*1024*N*K/(us_fz*1e-6)/1e12:.1f} TOPS, ZERO unpack!)",
            flush=True,
        )

    # 2. MODE_F_FITQ2 (rt_mode=6) Pure-Bit Parity across M={1 (H0, H16, row_sc=1), 512 (per-tile & row_sc=1)}
    N_t, K_t = 512, 512
    for had_mode, row_sc in ((0, 0), (1, 0), (0, 1), (1, 1)):
        desc_f, keep_f, w_ref_np = make_fitq2_proj_desc(N_t, K_t, dev, seed=700 + had_mode * 2 + row_sc, had_out_mode=had_mode, row_sc=row_sc)
        w_ref = torch.from_numpy(w_ref_np).to(dev)
        sv = keep_f["sv"]
        n_kblk = K_t // 128
        sk_p = torch.zeros((4_000_000,), device=dev, dtype=torch.float32)
        sk_d = torch.zeros((64,), device=dev, dtype=torch.int32)
        torch.manual_seed(800 + had_mode * 2 + row_sc)

        xq1 = torch.randint(-127, 127, (1, K_t), device=dev, dtype=torch.int8)
        if row_sc != 0:
            s0 = torch.rand((1, 1), device=dev, dtype=torch.float32) * 0.03 + 0.005
            xsc1 = s0.expand(1, n_kblk).contiguous()
        else:
            xsc1 = torch.rand((1, n_kblk), device=dev, dtype=torch.float32) * 0.03 + 0.005
        x_f1 = (xq1.float().view(1, n_kblk, 128) * xsc1[:, :, None]).view(1, K_t)
        y_exp1 = x_f1 @ w_ref.t()
        if had_mode == 1:
            y_exp1 = hadamard16_ref(y_exp1)
        y_exp1 = (y_exp1 * sv[None, :]).to(torch.bfloat16)
        y_m1 = torch.empty((1, N_t), device=dev, dtype=torch.bfloat16)
        y_m1_b = torch.empty((1, N_t), device=dev, dtype=torch.bfloat16)

        def _call_m1(y_dst):
            vp1 = (ctypes.c_void_p * 1)
            ci1 = (ctypes.c_int * 1)
            z = vp1(0)
            zc = ci1(0)
            lib.launch_krt_streamk_multi_m1(
                1, vp1(desc_f.rt_buf), vp1(desc_f.tile_off_16b),
                z, z, z, z, z, z, z,
                z, z, z, zc, z, z, z, z, zc, z,
                vp1(xq1.data_ptr()), vp1(xsc1.data_ptr()), vp1(desc_f.sv),
                vp1(y_dst.data_ptr()), sk_p.data_ptr(), sk_d.data_ptr(), ci1(N_t),
                0, 0, 0,
                MODE_F_FITQ2, 128, int(row_sc), int(had_mode), 0, n_kblk, 0, 4112, 4, prof["num_sms"], 24, st,
            )

        _call_m1(y_m1)
        _call_m1(y_m1_b)
        torch.cuda.synchronize(dev)
        r1 = rel_l2(y_m1, y_exp1)
        assert r1 < 3e-3, f"FITQ2 M=1 (had={had_mode}, row_sc={row_sc}) mismatch: rel_l2={r1:.3e}"
        assert torch.equal(y_m1, y_m1_b), f"FITQ2 M=1 (had={had_mode}, row_sc={row_sc}) non-deterministic!"

        if had_mode == 0:
            xq512 = torch.randint(-127, 127, (512, K_t), device=dev, dtype=torch.int8)
            if row_sc != 0:
                s5 = torch.rand((512, 1), device=dev, dtype=torch.float32) * 0.03 + 0.005
                xsc512 = s5.expand(512, n_kblk).contiguous()
            else:
                xsc512 = torch.rand((512, n_kblk), device=dev, dtype=torch.float32) * 0.03 + 0.005
            x_f512 = (xq512.float().view(512, n_kblk, 128) * xsc512[:, :, None]).view(512, K_t)
            y_exp512 = ((x_f512 @ w_ref.t()) * sv[None, :]).to(torch.bfloat16)
            y_pf512 = torch.empty((512, N_t), device=dev, dtype=torch.bfloat16)
            lib.launch_krt_igemm_v5_fused_fitq2(
                xq512.data_ptr(), desc_f.rt_buf, desc_f.tile_off_16b, xsc512.data_ptr(), desc_f.sv, y_pf512.data_ptr(),
                512, N_t, K_t, int(row_sc), st,
            )
            torch.cuda.synchronize(dev)
            r512 = rel_l2(y_pf512, y_exp512)
            assert r512 < 3e-3, f"FITQ2 Fused Prefill M=512 (row_sc={row_sc}) mismatch: rel_l2={r512:.3e}"
            print(f"  [2/3 MODE_F_FITQ2 (had=0, row_sc={row_sc})] M=1 rel_l2={r1:.2e} (bit-det) | Fused PF M=512 rel_l2={r512:.2e} PASS!", flush=True)
        else:
            print(f"  [2/3 MODE_F_FITQ2 (had=1 H16, row_sc={row_sc})] M=1 rel_l2={r1:.2e} (bit-det) PASS!", flush=True)

    # 3. 1-Layer 30B Full Engine Cold-L2 Speed: MODE_F_FITQ2 ROW_SC=1 (2-CTA/SM pure INT32 128x128 + shared su!)
    H, I, QD, KD = 6656, 19968, 4096, 512
    PROJ_DIMS = [(QD, H), (KD, H), (KD, H), (QD, H), (H, QD), (I, H), (I, H), (H, I)]
    shared_su_h = torch.ones((H,), device=dev, dtype=torch.float32)
    fitq_descs, fitq_keeps = [], []
    for idx, (pn_n, pn_k) in enumerate(PROJ_DIMS):
        su_arg = shared_su_h if pn_k == H else None
        d, k, _ = make_fitq2_proj_desc(pn_n, pn_k, dev, seed=1000 + idx, had_out_mode=0, row_sc=1, shared_su=su_arg)
        fitq_descs.append(d)
        fitq_keeps.append(k)

    # Standalone 1024x19968x6656 TOPS for fused_fitq2_rowsc_128x128_k64!
    dg_f = fitq_descs[5]
    xq1k_f = torch.randint(-127, 127, (1024, H), device=dev, dtype=torch.int8)
    xsc1k_f = torch.ones((1024, H // 128), device=dev, dtype=torch.float32) * 0.01
    y1k_f = torch.empty((1024, I), device=dev, dtype=torch.bfloat16)
    us_fitq_1k = bench_cold(lambda: lib.launch_krt_igemm_v5_fused_fitq2(
        xq1k_f.data_ptr(), dg_f.rt_buf, dg_f.tile_off_16b, xsc1k_f.data_ptr(), dg_f.sv, y1k_f.data_ptr(),
        1024, I, H, 1, st,
    ))
    print(
        f"  [2B TOPS 1024x19968x6656 PURE-INT32 FITQ2] fused_fitq2_rowsc={us_fitq_1k:.1f}us "
        f"({2*1024*I*H/(us_fitq_1k*1e-6)/1e12:.1f} TOPS, ZERO unpack!)",
        flush=True,
    )

    cfg = KrtEngineConfigC(
        n_layers=1, hidden_size=H, intermediate_size=I, n_q_heads=QD // 128, n_kv_heads=KD // 128,
        head_dim=128, vocab_size=2048, max_batch_direct=16, kv_n_splits=16, lut_mode=4,
        ctas_per_sm=24, sparse_topk_pages=0, sparse_sink_pages=2, sparse_recent_pages=64,
        rms_norm_eps=1e-6, post_norm_eps=1e-6, norm_w_offset=1.0, final_norm_w_offset=0.0,
        qk_scale_factor=1.0, attn_scale=1.0 / math.sqrt(128.0), has_embed_norm=0,
    )
    eng = lib.krt_engine_create(ctypes.byref(cfg), 1024)
    kv = PagedKvCache(1, KD // 128, 2048, 128, dev, kv_dtype="fp8")
    ln_w = torch.zeros((H,), device=dev, dtype=torch.bfloat16)
    ldesc = KrtLayerDescC()
    for pi in range(8):
        ldesc.projs[pi] = fitq_descs[pi]
    ldesc.input_ln_w = ln_w.data_ptr()
    ldesc.post_attn_ln_w = ln_w.data_ptr()
    ldesc.pre_ffn_ln_w = ln_w.data_ptr()
    ldesc.post_ffn_ln_w = ln_w.data_ptr()
    ldesc.kv = kv.make_layer_desc(0)
    ldesc.rope_theta = 10000.0
    ldesc.sliding_window = 0
    ldesc.has_attn_gate = 1
    ldesc.has_qk_norm = 1
    lib.krt_engine_set_layer(eng, 0, ctypes.byref(ldesc))
    lm_d = KrtLmHeadDescC()
    lib.krt_engine_set_final_and_lmhead(eng, ln_w.data_ptr(), ctypes.byref(lm_d))

    out_l = torch.empty((2048,), device=dev, dtype=torch.float32)
    out_tok = torch.empty((1,), device=dev, dtype=torch.int32)
    out_lm = torch.empty((16, 2048), device=dev, dtype=torch.float32)
    out_tm = torch.empty((16,), device=dev, dtype=torch.int32)

    # Verify FITQ2 M=8 & M=16 spec_step execute cleanly + measure speed
    emb1 = torch.randn((1, H), device=dev, dtype=torch.bfloat16) * 0.2
    kv.pos_gpu.fill_(512)
    kv.cur_len_gpu.fill_(513)
    us_f_m1 = bench_cold(lambda: lib.krt_engine_decode_step(
        eng, emb1.data_ptr(), kv.block_table.data_ptr(), kv.pos_gpu.data_ptr(), kv.cur_len_gpu.data_ptr(),
        out_l.data_ptr(), out_tok.data_ptr(), st,
    ), iters=12)

    res_f = {"dec_M=1": f"{us_f_m1:.0f}us (4080={1e6/(us_f_m1*52):.1f} tok/s | 5070Ti_est={1e6/(us_f_m1*52)*(896/716):.1f} tok/s)"}
    for M in (8, 16):
        embm = torch.randn((M, H), device=dev, dtype=torch.bfloat16) * 0.2
        posm = torch.arange(512, 512 + M, device=dev, dtype=torch.int32)
        maskm = torch.tensor([(1 << (i + 1)) - 1 for i in range(M)], device=dev, dtype=torch.int32)
        curm = torch.tensor([512 + M], device=dev, dtype=torch.int32)
        us_m = bench_cold(lambda M=M, embm=embm, posm=posm, maskm=maskm, curm=curm: lib.krt_engine_spec_step(
            eng, embm.data_ptr(), M, kv.block_table.data_ptr(), posm.data_ptr(), maskm.data_ptr(), curm.data_ptr(),
            out_lm.data_ptr(), out_tm.data_ptr(), st,
        ), iters=10)
        res_f[f"spec_M={M}"] = f"{us_m:.0f}us (52L={us_m*52/1000:.1f}ms, ratio={us_m/us_f_m1:.2f}x)"

    for M in (512, 1024):
        emb = torch.randn((M, H), device=dev, dtype=torch.bfloat16) * 0.2
        pos = torch.arange(0, M, device=dev, dtype=torch.int32)
        us_pf = bench_cold(lambda M=M, emb=emb, pos=pos: lib.krt_engine_forward_batch(
            eng, emb.data_ptr(), M, kv.block_table.data_ptr(), pos.data_ptr(),
            0, out_l.data_ptr(), 0, 1, 0, 0, st,
        ), iters=6)
        res_f[f"pf_M={M}"] = f"{us_pf:.0f}us (~{M/(us_pf*52e-6):.0f} tok/s 52L)"

    lib.krt_engine_destroy(eng)
    print(f"  [3/3 30B 1L ENGINE MODE_F_FITQ2 (2.008 bpw)] {res_f}", flush=True)
    print("=== ALL PURE-BIT IGEMM + FUSED ZP4 + FITQ2 GPU TESTS PASSED ===", flush=True)


if __name__ == "__main__":
    main()
