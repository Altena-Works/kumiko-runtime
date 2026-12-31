"""
Kumiko Runtime (krt) v1 — Dedicated Single-GPU Blackwell sm_120 Inference Runtime
=================================================================================
Pure PCLQ (N=16,384, G_4 x G_4096, 0-ANS / 0-Mul).
Supports all PCLQ bitrates (1.50b, 2.00b, 3.00b, 4.00b, 8.00b) on a single GPU:
  - M = 1      : 2-Warp cp.async double-buffered DP4A GEMV + Multi-Proj Fusion + Deterministic Split-K
  - M = 2..16  : 1-Warp cp.async double-buffered 5th-Gen Tensor Core mma.m16n8k32.s8
  - M > 16     : High-throughput PCLQ-RT -> INT8 unpack + Tile-Scaled TC mma.m16n8k32 IGEMM
                 (and exact BF16 unpack + cuBLAS for b_raw > 0 e.g. 8.00b)
  - Layer Fusion: Fused RMSNorm + 2-Pass Q_L + per-blk_k INT8 prep, SiLU*Up, Sigmoid*Attn
  - Full-layer CUDA Graph capture & StaticMuseCache for single-GPU 16 GB residency
  - Transparent on-disk `<model_dir>/rt_cache/L{li:02d}.pclq_rt` cache (transcodes once)
"""
from __future__ import annotations

import ctypes
import gc
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    ALL_ATTENTION_FUNCTIONS,
    MuseGlimmerRMSNorm,
    MuseGlimmerTextDecoderLayer,
    MuseGlimmerTextRotaryEmbedding,
    apply_rotary_pos_emb,
    eager_attention_forward,
)

try:
    from .pclq_math import make_s2_signs
    from .pclq_muse_io import MUSE_PROJ_SPECS, ShardWeightLoader
    from .pclq_rt_format import _resolve_native_lib, transcode_proj_to_pclq_rt
except ImportError:
    from pclq_math import make_s2_signs
    from pclq_muse_io import MUSE_PROJ_SPECS, ShardWeightLoader
    from pclq_rt_format import _resolve_native_lib, transcode_proj_to_pclq_rt

_LIB_SM120: ctypes.CDLL | None = None


def load_pclq_sm120_dll() -> ctypes.CDLL:
    global _LIB_SM120
    if _LIB_SM120 is not None:
        return _LIB_SM120
    lib_p = _resolve_native_lib("pclq_sm120", "PCLQ_SM120_LIB")
    lib = ctypes.CDLL(str(lib_p))
    vp, ci, cf = ctypes.c_void_p, ctypes.c_int, ctypes.c_float

    lib.launch_pclq_prep_i8_blk_bf16.argtypes = [vp, vp, vp, vp, vp, ci, ci, ci, vp]
    lib.launch_pclq_silu_mul_prep_i8_blk_bf16.argtypes = [vp, vp, vp, vp, vp, vp, ci, ci, ci, vp]
    lib.launch_pclq_sigmoid_mul_prep_i8_blk_bf16.argtypes = [vp, vp, vp, vp, vp, vp, ci, ci, ci, vp]
    lib.launch_pclq_prep_multi_i8_blk_bf16.argtypes = [
        vp, vp, cf,
        vp, vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp, ci, ci, ci, ci, vp,
    ]
    lib.launch_pclq_gemv_m1.argtypes = (
        [vp] * 9
        + [vp, vp, vp, ci, vp] * 2
        + [vp] * 5
        + [ci] * 10
        + [vp]
    )
    lib.launch_pclq_multi_m1.argtypes = (
        [ci]
        + [vp] * 22
        + [vp] * 3
        + [ci] * 9
        + [vp]
    )
    lib.launch_pclq_mma_m16.argtypes = (
        [vp] * 9
        + [vp, vp, vp, ci, vp] * 2
        + [vp] * 5
        + [ci] * 10
        + [vp]
    )
    lib.launch_pclq_unpack_nk.argtypes = (
        [vp] * 9
        + [vp, vp, vp, ci, vp] * 2
        + [vp, vp]
        + [ci] * 9
        + [vp]
    )
    lib.launch_pclq_igemm_tilescaled_bf16.argtypes = [vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, vp]
    lib.launch_pclq_int8_lmhead_softcap.argtypes = [vp, vp, vp, vp, vp, vp, cf, cf, ci, ci, ci, vp]
    lib.launch_pclq_outlier_fixup.argtypes = [vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, vp]
    _LIB_SM120 = lib
    return lib


class PclqSharedScratch:
    """Reusable single-GPU scratch arena (zero dynamic large allocations during decode/prefill)."""

    def __init__(
        self,
        max_k: int,
        max_proj_elems: int,
        vocab_size: int,
        hidden_size: int,
        dev: torch.device,
        max_direct_b: int = 16,
        need_bf16_unpack: bool = False,
    ):
        self.dev = dev
        self.max_direct_b = max_direct_b
        max_kblk = max_k // 64
        self.xq_bat = torch.empty((max_direct_b, max_k), device=dev, dtype=torch.int8)
        self.sc_bat = torch.empty((max_direct_b, max_kblk), device=dev, dtype=torch.float32)
        self.xq_multi = torch.empty((4, max_direct_b, hidden_size), device=dev, dtype=torch.int8)
        self.sc_multi = torch.empty((4, max_direct_b, hidden_size // 64), device=dev, dtype=torch.float32)
        self.lm_xq = torch.empty((max_direct_b, hidden_size), device=dev, dtype=torch.int8)
        self.lm_xsc = torch.empty((max_direct_b,), device=dev, dtype=torch.float32)
        self.logits_bat = torch.empty((max_direct_b, vocab_size), device=dev, dtype=torch.float32)
        self.sk_buf = torch.empty((4 * max_direct_b * max(19968, hidden_size),), device=dev, dtype=torch.float32)
        self.w_i8 = torch.empty((max_proj_elems,), device=dev, dtype=torch.int8)
        self.w_bf16 = torch.empty((max_proj_elems if need_bf16_unpack else 0,), device=dev, dtype=torch.bfloat16)
        self.tile_scales = torch.empty((max_proj_elems // 16384 + 16,), device=dev, dtype=torch.float32)
        self._xq_pf = torch.empty((0,), device=dev, dtype=torch.int8)
        self._sc_pf = torch.empty((0,), device=dev, dtype=torch.float32)

    def get_pf_xq(self, m: int, k: int, blk_k: int) -> tuple[torch.Tensor, torch.Tensor]:
        need_x = m * k
        n_kblk = k // blk_k
        need_s = m * n_kblk
        if self._xq_pf.numel() < need_x:
            self._xq_pf = torch.empty((need_x,), device=self.dev, dtype=torch.int8)
        if self._sc_pf.numel() < need_s:
            self._sc_pf = torch.empty((need_s,), device=self.dev, dtype=torch.float32)
        return self._xq_pf[:need_x].view(m, k), self._sc_pf[:need_s].view(m, n_kblk)

    def get_w_bf16(self, need: int) -> torch.Tensor:
        if self.w_bf16.numel() < need:
            self.w_bf16 = torch.empty((need,), device=self.dev, dtype=torch.bfloat16)
        return self.w_bf16[:need]


class StaticMuseCache:
    """Zero-fragmentation, CUDA-Graph-compatible static BF16 KV cache."""

    def __init__(self, n_layers: int, batch_size: int, n_kv_heads: int, max_seq: int, head_dim: int, dev: torch.device):
        self.n_layers = n_layers
        self.batch_size = batch_size
        self.max_seq = max_seq
        self.k_caches = [
            torch.zeros((batch_size, n_kv_heads, max_seq, head_dim), device=dev, dtype=torch.bfloat16)
            for _ in range(n_layers)
        ]
        self.v_caches = [
            torch.zeros((batch_size, n_kv_heads, max_seq, head_dim), device=dev, dtype=torch.bfloat16)
            for _ in range(n_layers)
        ]
        self.mode = "prefill"
        self.prefill_len = 0
        self.write_pos_gpu = torch.zeros((1,), device=dev, dtype=torch.long)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.prefill_len

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, cache_kwargs=None):
        kc = self.k_caches[layer_idx]
        vc = self.v_caches[layer_idx]
        if self.mode == "prefill":
            t = key_states.shape[2]
            kc[:, :, :t, :].copy_(key_states)
            vc[:, :, :t, :].copy_(value_states)
            return kc[:, :, :t, :], vc[:, :, :t, :]
        kc.index_copy_(2, self.write_pos_gpu, key_states)
        vc.index_copy_(2, self.write_pos_gpu, value_states)
        return kc, vc


class PclqPolarConstPool:
    """Shares constant per-(rate, blk_k, blk_n) Polar masks & modal LUTs across all layers (<40 KB GPU)."""

    def __init__(self, dev: torch.device):
        self.dev = dev
        self._pol: dict[tuple[float, int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._dec: dict[tuple[float, int], dict] = {}

    def get_polar(self, rt_proj: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (round(float(rt_proj["rate"]), 2), int(rt_proj["blk_k"]), int(rt_proj["blk_n"]))
        if key not in self._pol:
            self._pol[key] = (
                rt_proj["info_mask_T"].to(self.dev).contiguous(),
                rt_proj["dither_T"].to(self.dev).contiguous(),
                rt_proj["prefix_popc_T"].to(self.dev).contiguous(),
            )
        return self._pol[key]

    def get_dec_gpu(self, rt_proj: dict) -> dict:
        key = (round(float(rt_proj["rate"]), 2), int(rt_proj["modal_di"]))
        if key not in self._dec:
            d0, d1 = rt_proj["dec0"], rt_proj["dec1"]
            self._dec[key] = {
                "fw0": torch.from_numpy(d0["fast_w"]).to(self.dev).contiguous(),
                "fl0": torch.from_numpy(d0["fast_l"]).to(self.dev).contiguous(),
                "fc0": torch.from_numpy(d0["first_code"]).to(self.dev).contiguous(),
                "fi0": torch.from_numpy(d0["first_idx"]).to(self.dev).contiguous(),
                "cl0": torch.from_numpy(d0["count_len"]).to(self.dev).contiguous(),
                "sp0": torch.from_numpy(d0["sorted_payload"]).to(self.dev).contiguous(),
                "ml0": int(d0["max_len"]),
                "is_rle0": int(d0["is_rle"]),
                "fw1": torch.from_numpy(d1["fast_w"]).to(self.dev).contiguous(),
                "fl1": torch.from_numpy(d1["fast_l"]).to(self.dev).contiguous(),
                "fc1": torch.from_numpy(d1["first_code"]).to(self.dev).contiguous(),
                "fi1": torch.from_numpy(d1["first_idx"]).to(self.dev).contiguous(),
                "cl1": torch.from_numpy(d1["count_len"]).to(self.dev).contiguous(),
                "sp1": torch.from_numpy(d1["sorted_payload"]).to(self.dev).contiguous(),
                "ml1": int(d1["max_len"]),
                "is_rle1": int(d1["is_rle"]),
            }
        return self._dec[key]


class PclqLinear(nn.Module):
    """Dedicated single-GPU PCLQ-RT v1 Linear supporting M=1 DP4A, M=2..16 TC MMA, M>16 Prefill TC IGEMM."""

    def __init__(
        self,
        rt_proj: dict,
        lib: ctypes.CDLL,
        scratch: PclqSharedScratch,
        const_pool: PclqPolarConstPool,
        dev: torch.device,
    ):
        super().__init__()
        self.out_features = int(rt_proj["shape"][0])
        self.in_features = int(rt_proj["shape"][1])
        self.blk_k = int(rt_proj["blk_k"])
        self.blk_n = int(rt_proj["blk_n"])
        self.n_kblk = self.in_features // self.blk_k
        self.n_nblk = self.out_features // self.blk_n
        self.rt_mode = int(rt_proj["rt_mode"])
        self.b_raw = int(rt_proj["b_raw"])
        self.k0 = int(rt_proj["k0"])
        self.rate = float(rt_proj["rate"])
        self.max_tile_bytes = int(rt_proj["max_tile_bytes"])
        self.n_outliers = int(rt_proj["n_outliers"])
        self.lib = lib
        self.scratch = scratch

        # Adaptive deterministic Split-K (zero atomicAdd)
        if self.n_nblk <= 4 and self.n_kblk >= 16:
            self.outer_sk_m1, self.outer_sk_m16 = 8, 8
        elif self.n_nblk <= 40 and self.n_kblk >= 16:
            self.outer_sk_m1, self.outer_sk_m16 = 2, 2
        elif self.n_nblk <= 60 and self.n_kblk >= 64:
            self.outer_sk_m1, self.outer_sk_m16 = 3, 2
        elif self.n_nblk <= 60 and self.n_kblk >= 16:
            self.outer_sk_m1, self.outer_sk_m16 = 2, 2
        else:
            self.outer_sk_m1, self.outer_sk_m16 = 1, 1

        self.register_buffer("rt_buf", rt_proj["rt_buf"].to(dev).contiguous(), persistent=False)
        self.register_buffer("tile_off_16b", rt_proj["tile_off_16b"].to(dev).contiguous(), persistent=False)
        self.register_buffer("su_f32", rt_proj["su"].to(dev, torch.float32).contiguous(), persistent=False)
        self.register_buffer("sv_f32", rt_proj["sv"].to(dev, torch.float32).contiguous(), persistent=False)
        self.register_buffer("s2_f32", make_s2_signs(self.in_features, int(rt_proj["seed"]), dev).contiguous(), persistent=False)
        if self.n_outliers > 0:
            self.register_buffer("ol_n", rt_proj["ol_n"].to(dev).contiguous(), persistent=False)
            self.register_buffer("ol_k", rt_proj["ol_k"].to(dev).contiguous(), persistent=False)
            self.register_buffer("ol_dv", rt_proj["ol_dv"].to(dev).contiguous(), persistent=False)
        else:
            self.ol_n = self.ol_k = self.ol_dv = None

        self.info_mask_T, self.dither_T, self.prefix_popc_T = const_pool.get_polar(rt_proj)
        self.dec = const_pool.get_dec_gpu(rt_proj)

    def _apply_outliers(self, xq: torch.Tensor, xsc: torch.Tensor, y: torch.Tensor, M: int, stream: int) -> None:
        if self.n_outliers > 0:
            self.lib.launch_pclq_outlier_fixup(
                self.ol_n.data_ptr(), self.ol_k.data_ptr(), self.ol_dv.data_ptr(),
                xq.data_ptr(), xsc.data_ptr(), self.sv_f32.data_ptr(),
                y.data_ptr(), self.n_outliers, M, self.out_features, self.in_features, self.blk_k, stream,
            )

    def forward_prepped(self, xq: torch.Tensor, xsc: torch.Tensor, M: int, orig_shape: tuple, device: torch.device) -> torch.Tensor:
        sc = self.scratch
        d = self.dec
        stream = torch.cuda.current_stream(device).cuda_stream
        y_out = torch.empty((M, self.out_features), device=device, dtype=torch.bfloat16)

        if M == 1:
            self.lib.launch_pclq_gemv_m1(
                self.rt_buf.data_ptr(), self.tile_off_16b.data_ptr(),
                self.info_mask_T.data_ptr(), self.dither_T.data_ptr(), self.prefix_popc_T.data_ptr(),
                d["fw0"].data_ptr(), d["fl0"].data_ptr(), d["fw1"].data_ptr(), d["fl1"].data_ptr(),
                d["fc0"].data_ptr(), d["fi0"].data_ptr(), d["cl0"].data_ptr(), d["ml0"], d["sp0"].data_ptr(),
                d["fc1"].data_ptr(), d["fi1"].data_ptr(), d["cl1"].data_ptr(), d["ml1"], d["sp1"].data_ptr(),
                xq.data_ptr(), xsc.data_ptr(), self.sv_f32.data_ptr(),
                y_out.data_ptr(), sc.sk_buf.data_ptr(),
                self.rt_mode, self.blk_k, self.b_raw, d["is_rle0"], d["is_rle1"],
                self.out_features, self.n_kblk, self.k0, self.max_tile_bytes, self.outer_sk_m1, stream,
            )
            self._apply_outliers(xq, xsc, y_out, 1, stream)
            return y_out.view(*orig_shape, self.out_features)

        if M <= sc.max_direct_b and self.b_raw == 0:
            self.lib.launch_pclq_mma_m16(
                self.rt_buf.data_ptr(), self.tile_off_16b.data_ptr(),
                self.info_mask_T.data_ptr(), self.dither_T.data_ptr(), self.prefix_popc_T.data_ptr(),
                d["fw0"].data_ptr(), d["fl0"].data_ptr(), d["fw1"].data_ptr(), d["fl1"].data_ptr(),
                d["fc0"].data_ptr(), d["fi0"].data_ptr(), d["cl0"].data_ptr(), d["ml0"], d["sp0"].data_ptr(),
                d["fc1"].data_ptr(), d["fi1"].data_ptr(), d["cl1"].data_ptr(), d["ml1"], d["sp1"].data_ptr(),
                xq.data_ptr(), xsc.data_ptr(), self.sv_f32.data_ptr(),
                y_out.data_ptr(), sc.sk_buf.data_ptr(),
                self.rt_mode, self.blk_k, d["is_rle0"], d["is_rle1"],
                M, self.out_features, self.n_kblk, self.k0, self.max_tile_bytes, self.outer_sk_m16, stream,
            )
            self._apply_outliers(xq, xsc, y_out, M, stream)
            return y_out.view(*orig_shape, self.out_features)

        if self.b_raw == 0:
            w_i8 = sc.w_i8[: self.out_features * self.in_features].view(self.out_features, self.in_features)
            ts = sc.tile_scales[: self.n_nblk * self.n_kblk]
            self.lib.launch_pclq_unpack_nk(
                self.rt_buf.data_ptr(), self.tile_off_16b.data_ptr(),
                self.info_mask_T.data_ptr(), self.dither_T.data_ptr(), self.prefix_popc_T.data_ptr(),
                d["fw0"].data_ptr(), d["fl0"].data_ptr(), d["fw1"].data_ptr(), d["fl1"].data_ptr(),
                d["fc0"].data_ptr(), d["fi0"].data_ptr(), d["cl0"].data_ptr(), d["ml0"], d["sp0"].data_ptr(),
                d["fc1"].data_ptr(), d["fi1"].data_ptr(), d["cl1"].data_ptr(), d["ml1"], d["sp1"].data_ptr(),
                w_i8.data_ptr(), ts.data_ptr(),
                self.rt_mode, self.blk_k, 0, d["is_rle0"], d["is_rle1"],
                self.out_features, self.n_kblk, self.k0, self.max_tile_bytes, stream,
            )
            self.lib.launch_pclq_igemm_tilescaled_bf16(
                xq.data_ptr(), w_i8.data_ptr(), xsc.data_ptr(), ts.data_ptr(), self.sv_f32.data_ptr(),
                y_out.data_ptr(), M, self.out_features, self.in_features, self.blk_k, stream,
            )
            self._apply_outliers(xq, xsc, y_out, M, stream)
            return y_out.view(*orig_shape, self.out_features)
        else:
            w_bf = sc.get_w_bf16(self.out_features * self.in_features).view(self.out_features, self.in_features)
            self.lib.launch_pclq_unpack_nk(
                self.rt_buf.data_ptr(), self.tile_off_16b.data_ptr(),
                self.info_mask_T.data_ptr(), self.dither_T.data_ptr(), self.prefix_popc_T.data_ptr(),
                d["fw0"].data_ptr(), d["fl0"].data_ptr(), d["fw1"].data_ptr(), d["fl1"].data_ptr(),
                d["fc0"].data_ptr(), d["fi0"].data_ptr(), d["cl0"].data_ptr(), d["ml0"], d["sp0"].data_ptr(),
                d["fc1"].data_ptr(), d["fi1"].data_ptr(), d["cl1"].data_ptr(), d["ml1"], d["sp1"].data_ptr(),
                w_bf.data_ptr(), 0,
                self.rt_mode, self.blk_k, self.b_raw, d["is_rle0"], d["is_rle1"],
                self.out_features, self.n_kblk, self.k0, self.max_tile_bytes, stream,
            )
            x_f = (xq.view(M, self.n_kblk, self.blk_k).float() * xsc.unsqueeze(-1)).view(M, self.in_features).to(torch.bfloat16)
            y_bf = (torch.matmul(x_f, w_bf.T).float() * self.sv_f32.unsqueeze(0)).to(torch.bfloat16)
            return y_bf.view(*orig_shape, self.out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features).contiguous()
        M = x2d.shape[0]
        stream = torch.cuda.current_stream(x.device).cuda_stream
        if M <= self.scratch.max_direct_b:
            xq = self.scratch.xq_bat[:M, : self.in_features]
            xsc = self.scratch.sc_bat[:M, : self.n_kblk]
        else:
            xq, xsc = self.scratch.get_pf_xq(M, self.in_features, self.blk_k)
        self.lib.launch_pclq_prep_i8_blk_bf16(
            x2d.data_ptr(), self.su_f32.data_ptr(), self.s2_f32.data_ptr(),
            xq.data_ptr(), xsc.data_ptr(), M, self.in_features, self.blk_k, stream,
        )
        return self.forward_prepped(xq, xsc, M, orig_shape, x.device)


def launch_pclq_multi_m1_py(
    projs: list[PclqLinear],
    xq_m: torch.Tensor,
    sc_m: torch.Tensor,
    y_outs: list[torch.Tensor],
    scratch: PclqSharedScratch,
    outer_sk: int,
    stream: int,
) -> None:
    """Invoke fused k_pclq_multi_m1 for 2 or 4 projections sharing (rt_mode, blk_k, b_raw)."""
    n = len(projs)
    p0 = projs[0]
    vp_arr = ctypes.c_void_p * 4
    i_arr = ctypes.c_int * 4

    def _ptrs(fn):
        return vp_arr(*([fn(projs[i]) for i in range(n)] + [0] * (4 - n)))

    def _ints(fn):
        return i_arr(*([fn(projs[i]) for i in range(n)] + [0] * (4 - n)))

    rt_bufs = _ptrs(lambda p: p.rt_buf.data_ptr())
    t_offs = _ptrs(lambda p: p.tile_off_16b.data_ptr())
    fw0s = _ptrs(lambda p: p.dec["fw0"].data_ptr())
    fl0s = _ptrs(lambda p: p.dec["fl0"].data_ptr())
    fw1s = _ptrs(lambda p: p.dec["fw1"].data_ptr())
    fl1s = _ptrs(lambda p: p.dec["fl1"].data_ptr())
    fc0s = _ptrs(lambda p: p.dec["fc0"].data_ptr())
    fi0s = _ptrs(lambda p: p.dec["fi0"].data_ptr())
    cl0s = _ptrs(lambda p: p.dec["cl0"].data_ptr())
    ml0s = _ints(lambda p: p.dec["ml0"])
    sp0s = _ptrs(lambda p: p.dec["sp0"].data_ptr())
    fc1s = _ptrs(lambda p: p.dec["fc1"].data_ptr())
    fi1s = _ptrs(lambda p: p.dec["fi1"].data_ptr())
    cl1s = _ptrs(lambda p: p.dec["cl1"].data_ptr())
    ml1s = _ints(lambda p: p.dec["ml1"])
    sp1s = _ptrs(lambda p: p.dec["sp1"].data_ptr())
    x_i8s = vp_arr(*([xq_m[i].data_ptr() for i in range(n)] + [0] * (4 - n)))
    x_scs = vp_arr(*([sc_m[i].data_ptr() for i in range(n)] + [0] * (4 - n)))
    svs = _ptrs(lambda p: p.sv_f32.data_ptr())
    ys = vp_arr(*([y_outs[i].data_ptr() for i in range(n)] + [0] * (4 - n)))
    Ns = _ints(lambda p: p.out_features)
    max_tb = max(p.max_tile_bytes for p in projs)

    p0.lib.launch_pclq_multi_m1(
        n,
        ctypes.byref(rt_bufs), ctypes.byref(t_offs),
        ctypes.byref(fw0s), ctypes.byref(fl0s), ctypes.byref(fw1s), ctypes.byref(fl1s),
        ctypes.byref(fc0s), ctypes.byref(fi0s), ctypes.byref(cl0s), ctypes.byref(ml0s), ctypes.byref(sp0s),
        ctypes.byref(fc1s), ctypes.byref(fi1s), ctypes.byref(cl1s), ctypes.byref(ml1s), ctypes.byref(sp1s),
        ctypes.byref(x_i8s), ctypes.byref(x_scs), ctypes.byref(svs),
        ctypes.byref(ys), scratch.sk_buf.data_ptr(), ctypes.byref(Ns),
        p0.info_mask_T.data_ptr(), p0.dither_T.data_ptr(), p0.prefix_popc_T.data_ptr(),
        p0.rt_mode, p0.blk_k, p0.b_raw, p0.dec["is_rle0"], p0.dec["is_rle1"],
        p0.n_kblk, p0.k0, max_tb, outer_sk, stream,
    )
    for i, p in enumerate(projs):
        if p.n_outliers > 0:
            p._apply_outliers(xq_m[i], sc_m[i], y_outs[i], 1, stream)


class PclqInt8LMHead(nn.Module):
    """Per-row INT8 LM Head with fused output_multiplier & logit softcapping."""

    def __init__(self, w_bf16_cpu: torch.Tensor, lib: ctypes.CDLL, scratch: PclqSharedScratch, dev: torch.device, text_cfg):
        super().__init__()
        self.vocab_size, self.in_features = w_bf16_cpu.shape
        self.lib = lib
        self.scratch = scratch
        self.out_mult = float(getattr(text_cfg, "output_multiplier", 1.0) or 1.0)
        self.softcap = float(getattr(text_cfg, "final_logit_softcapping", 0.0) or 0.0)
        w_f = w_bf16_cpu.float()
        amax = w_f.abs().amax(dim=1).clamp(min=1e-8)
        w_sc = (amax / 127.0).contiguous()
        w_i8 = (w_f / w_sc.unsqueeze(1)).round().clamp(-127, 127).to(torch.int8).contiguous()
        self.register_buffer("w_i8", w_i8.to(dev), persistent=False)
        self.register_buffer("w_sc", w_sc.to(dev), persistent=False)

    def forward(self, x: torch.Tensor, apply_cap: bool = True) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features).contiguous()
        M = x2d.shape[0]
        if M <= self.scratch.max_direct_b:
            stream = torch.cuda.current_stream(x.device).cuda_stream
            out = self.scratch.logits_bat[:M, : self.vocab_size]
            self.lib.launch_pclq_int8_lmhead_softcap(
                x2d.data_ptr(), self.scratch.lm_xq[:M].data_ptr(), self.scratch.lm_xsc[:M].data_ptr(),
                self.w_i8.data_ptr(), self.w_sc.data_ptr(), out.data_ptr(),
                self.out_mult if apply_cap else 1.0,
                self.softcap if apply_cap else 0.0,
                M, self.vocab_size, self.in_features, stream,
            )
            return out.view(*orig_shape, self.vocab_size)
        logits = torch.matmul(x2d.to(torch.bfloat16), (self.w_i8.to(torch.bfloat16) * self.w_sc.to(torch.bfloat16).unsqueeze(1)).T).float()
        if apply_cap:
            if self.out_mult != 1.0:
                logits = logits * self.out_mult
            if self.softcap > 0.0:
                logits = torch.tanh(logits / self.softcap) * self.softcap
        return logits.view(*orig_shape, self.vocab_size)


def bind_fused_pclq_layer_forwards(ly: MuseGlimmerTextDecoderLayer, scratch: PclqSharedScratch, lib: ctypes.CDLL) -> None:
    """Bind fused Multi-Proj + SiLU*Up + Sigmoid*Attn forward paths onto MuseGlimmerTextDecoderLayer."""
    mlp = ly.mlp
    orig_mlp_fwd = mlp.forward

    def _fused_mlp_fwd(x: torch.Tensor) -> torch.Tensor:
        gp: PclqLinear = mlp.gate_proj
        up: PclqLinear = mlp.up_proj
        dn: PclqLinear = mlp.down_proj
        k = gp.in_features
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, k).contiguous()
        M = x2d.shape[0]
        if M <= scratch.max_direct_b:
            stream = torch.cuda.current_stream(x.device).cuda_stream
            xq_m = scratch.xq_multi[:2, :M, :k].contiguous()
            sc_m = scratch.sc_multi[:2, :M, : gp.n_kblk].contiguous()
            lib.launch_pclq_prep_multi_i8_blk_bf16(
                x2d.data_ptr(), 0, 0.0,
                gp.su_f32.data_ptr(), up.su_f32.data_ptr(), 0, 0,
                gp.s2_f32.data_ptr(), up.s2_f32.data_ptr(), 0, 0,
                xq_m.data_ptr(), sc_m.data_ptr(), 2, M, k, gp.blk_k, stream,
            )
            if M == 1 and gp.rt_mode == up.rt_mode and gp.blk_k == up.blk_k and gp.b_raw == up.b_raw:
                g_out = torch.empty((1, gp.out_features), device=x.device, dtype=torch.bfloat16)
                u_out = torch.empty((1, up.out_features), device=x.device, dtype=torch.bfloat16)
                launch_pclq_multi_m1_py([gp, up], xq_m, sc_m, [g_out, u_out], scratch, outer_sk=1, stream=stream)
            else:
                g_out = gp.forward_prepped(xq_m[0], sc_m[0], M, (M,), x.device)
                u_out = up.forward_prepped(xq_m[1], sc_m[1], M, (M,), x.device)
            k_m = dn.in_features
            xq_d = scratch.xq_bat[:M, :k_m]
            sc_d = scratch.sc_bat[:M, : dn.n_kblk]
            lib.launch_pclq_silu_mul_prep_i8_blk_bf16(
                g_out.data_ptr(), u_out.data_ptr(), dn.su_f32.data_ptr(), dn.s2_f32.data_ptr(),
                xq_d.data_ptr(), sc_d.data_ptr(), M, k_m, dn.blk_k, stream,
            )
            return dn.forward_prepped(xq_d, sc_d, M, orig_shape, x.device)
        return orig_mlp_fwd(x)

    mlp.forward = _fused_mlp_fwd

    attn = ly.self_attn
    orig_attn_fwd = attn.forward

    def _fused_attn_fwd(hidden_states: torch.Tensor, position_embeddings=None, attention_mask=None, past_key_values=None, **kwargs):
        qp: PclqLinear = attn.q_proj
        kp: PclqLinear = attn.k_proj
        vp: PclqLinear = attn.v_proj
        gp: PclqLinear = attn.gate_proj
        op: PclqLinear = attn.o_proj
        k = qp.in_features
        input_shape = hidden_states.shape[:-1]
        x2d = hidden_states.reshape(-1, k).contiguous()
        M = x2d.shape[0]
        if M <= scratch.max_direct_b:
            stream = torch.cuda.current_stream(hidden_states.device).cuda_stream
            hidden_shape = (*input_shape, -1, attn.head_dim)
            xq_m = scratch.xq_multi[:4, :M, :k].contiguous()
            sc_m = scratch.sc_multi[:4, :M, : qp.n_kblk].contiguous()
            lib.launch_pclq_prep_multi_i8_blk_bf16(
                x2d.data_ptr(), 0, 0.0,
                qp.su_f32.data_ptr(), kp.su_f32.data_ptr(), vp.su_f32.data_ptr(), gp.su_f32.data_ptr(),
                qp.s2_f32.data_ptr(), kp.s2_f32.data_ptr(), vp.s2_f32.data_ptr(), gp.s2_f32.data_ptr(),
                xq_m.data_ptr(), sc_m.data_ptr(), 4, M, k, qp.blk_k, stream,
            )
            if M == 1 and len({(p.rt_mode, p.blk_k, p.b_raw) for p in (qp, kp, vp, gp)}) == 1:
                q_buf = torch.empty((1, qp.out_features), device=hidden_states.device, dtype=torch.bfloat16)
                k_buf = torch.empty((1, kp.out_features), device=hidden_states.device, dtype=torch.bfloat16)
                v_buf = torch.empty((1, vp.out_features), device=hidden_states.device, dtype=torch.bfloat16)
                g_buf = torch.empty((1, gp.out_features), device=hidden_states.device, dtype=torch.bfloat16)
                launch_pclq_multi_m1_py([qp, kp, vp, gp], xq_m, sc_m, [q_buf, k_buf, v_buf, g_buf], scratch, outer_sk=2, stream=stream)
            else:
                q_buf = qp.forward_prepped(xq_m[0], sc_m[0], M, (M,), hidden_states.device)
                k_buf = kp.forward_prepped(xq_m[1], sc_m[1], M, (M,), hidden_states.device)
                v_buf = vp.forward_prepped(xq_m[2], sc_m[2], M, (M,), hidden_states.device)
                g_buf = gp.forward_prepped(xq_m[3], sc_m[3], M, (M,), hidden_states.device)

            query_states = q_buf.view(hidden_shape).transpose(1, 2)
            key_states = k_buf.view(hidden_shape).transpose(1, 2)
            value_states = v_buf.view(hidden_shape).transpose(1, 2)
            query_states = attn.qk_norm(query_states) * attn.qk_scale_factor
            key_states = attn.qk_norm(key_states)
            if position_embeddings is not None:
                cos, sin = position_embeddings
                query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
            if past_key_values is not None:
                key_states, value_states = past_key_values.update(key_states, value_states, attn.layer_idx, {})

            attn_iface = ALL_ATTENTION_FUNCTIONS.get_interface(attn.config._attn_implementation, eager_attention_forward)
            attn_output, attn_weights = attn_iface(
                attn, query_states, key_states, value_states, attention_mask,
                dropout=0.0, scaling=attn.scaling, sliding_window=attn.sliding_window, **kwargs,
            )
            attn_flat = attn_output.reshape(M, op.in_features).contiguous()
            xq_o = scratch.xq_bat[:M, : op.in_features]
            sc_o = scratch.sc_bat[:M, : op.n_kblk]
            lib.launch_pclq_sigmoid_mul_prep_i8_blk_bf16(
                attn_flat.data_ptr(), g_buf.data_ptr(), op.su_f32.data_ptr(), op.s2_f32.data_ptr(),
                xq_o.data_ptr(), sc_o.data_ptr(), M, op.in_features, op.blk_k, stream,
            )
            out = op.forward_prepped(xq_o, sc_o, M, input_shape, hidden_states.device)
            return out, attn_weights
        return orig_attn_fwd(hidden_states, position_embeddings=position_embeddings, attention_mask=attention_mask, past_key_values=past_key_values, **kwargs)

    attn.forward = _fused_attn_fwd


class PclqRuntime:
    """Dedicated single-GPU Kumiko Runtime (krt) v1 for dense PCLQ Transformer checkpoints."""

    def __init__(
        self,
        model_dir: Path,
        base_bf16_dir: Path,
        dev: torch.device,
        use_cuda_graph: bool = True,
        cache_rt_to_disk: bool = True,
        tables_dir: Path | str | None = None,
    ):
        t0 = time.time()
        self.model_dir = Path(model_dir)
        self.base_bf16_dir = Path(base_bf16_dir)
        self.dev = dev
        self.use_cuda_graph = bool(use_cuda_graph)

        self.cfg = MuseGlimmerConfig.from_pretrained(str(base_bf16_dir))
        self.text_cfg = self.cfg.text_config
        self.text_cfg._attn_implementation = "sdpa"
        self.tok = AutoTokenizer.from_pretrained(str(base_bf16_dir), trust_remote_code=False)
        self.eos_ids = {200001, 200008}
        self.sliding_window = int(self.text_cfg.sliding_window)

        self.lib = load_pclq_sm120_dll()
        self.const_pool = PclqPolarConstPool(dev)

        l00_path = self.model_dir / "layers" / "L00.pt"
        assert l00_path.is_file(), f"Missing PCLQ layer checkpoint: {l00_path}"
        l00_peek = torch.load(l00_path, map_location="cpu", weights_only=False)
        rate0 = float(l00_peek["rate"])
        need_bf16 = rate0 >= 5.5
        del l00_peek

        max_proj_elems = self.text_cfg.intermediate_size * self.text_cfg.hidden_size
        self.scratch = PclqSharedScratch(
            max_k=self.text_cfg.intermediate_size,
            max_proj_elems=max_proj_elems,
            vocab_size=self.text_cfg.vocab_size,
            hidden_size=self.text_cfg.hidden_size,
            dev=dev,
            need_bf16_unpack=need_bf16,
        )

        self.embed_norm = MuseGlimmerRMSNorm(eps=self.text_cfg.rms_norm_eps, with_scale=False).to(dev)
        self.rotary_emb = MuseGlimmerTextRotaryEmbedding(self.text_cfg).to(dev)

        # Optional continuous scale overlay (updates su, sv, tile_rms, norms; compressed pkt untouched)
        overlay = None
        ov_p = self.model_dir / "scale_overlay.pt"
        if ov_p.is_file():
            overlay = torch.load(ov_p, map_location="cpu", weights_only=False)
        self.has_scale_overlay = overlay is not None

        loader = ShardWeightLoader(base_bf16_dir)
        self.embed_w_cpu = loader.get_tensor("model.language_model.embed_tokens.weight").to(torch.bfloat16)
        self.final_norm = MuseGlimmerRMSNorm(self.text_cfg.hidden_size, eps=self.text_cfg.rms_norm_eps).to(dev, torch.bfloat16)
        fn_pt = self.model_dir / "final_norm.pt"
        if overlay is not None and "final_norm" in overlay:
            self.final_norm.weight.data.copy_(overlay["final_norm"].to(dev, torch.bfloat16))
        elif fn_pt.is_file():
            fn_sd = torch.load(fn_pt, map_location="cpu", weights_only=False)
            self.final_norm.weight.data.copy_(fn_sd["model.language_model.norm.weight"].to(dev, torch.bfloat16))
        else:
            self.final_norm.weight.data.copy_(loader.get_tensor("model.language_model.norm.weight").to(dev, torch.bfloat16))
        lm_cpu = loader.get_tensor("lm_head.weight")
        self.lm_head = PclqInt8LMHead(lm_cpu, self.lib, self.scratch, dev, self.text_cfg)
        del lm_cpu
        loader.close()

        rt_cache_dir = self.model_dir / ("rt_cache_overlay" if self.has_scale_overlay else "rt_cache")
        if cache_rt_to_disk:
            rt_cache_dir.mkdir(parents=True, exist_ok=True)

        self.layers = nn.ModuleList()
        for li in range(self.text_cfg.num_hidden_layers):
            rt_file = rt_cache_dir / f"L{li:02d}.pclq_rt"
            if cache_rt_to_disk and rt_file.is_file():
                rt_layer = torch.load(rt_file, map_location="cpu", weights_only=False)
            else:
                ld_layer = torch.load(self.model_dir / "layers" / f"L{li:02d}.pt", map_location="cpu", weights_only=False)
                ly_ov = overlay["layers"][li] if (overlay is not None and li in overlay.get("layers", {})) else None
                rt_projs = {
                    k: transcode_proj_to_pclq_rt(
                        pd,
                        verify=False,
                        proj_overlay=(ly_ov["projs"].get(k) if ly_ov is not None else None),
                        tables_dir=tables_dir,
                    )
                    for k, pd in ld_layer["projs"].items()
                }
                norms_src = ly_ov["norms"] if (ly_ov is not None and "norms" in ly_ov) else ld_layer["norms"]
                rt_layer = {"layer_idx": li, "norms": norms_src, "projs": rt_projs}
                if cache_rt_to_disk:
                    tmp = rt_file.with_suffix(".pclq_rt.tmp")
                    torch.save(rt_layer, tmp)
                    tmp.replace(rt_file)
                del ld_layer

            with torch.device("meta"):
                ly = MuseGlimmerTextDecoderLayer(self.text_cfg, li)
            for nk, nv in rt_layer["norms"].items():
                getattr(ly, nk).weight = nn.Parameter(nv.to(dev, torch.bfloat16), requires_grad=False)
            ly.self_attn.qk_norm = MuseGlimmerRMSNorm(eps=self.text_cfg.rms_norm_eps, with_scale=False).to(dev)
            for blk, pn in MUSE_PROJ_SPECS:
                sub = getattr(ly, blk)
                setattr(sub, pn, PclqLinear(rt_layer["projs"][f"{blk}.{pn}"], self.lib, self.scratch, self.const_pool, dev))
            bind_fused_pclq_layer_forwards(ly, self.scratch, self.lib)
            self.layers.append(ly.eval())
            del rt_layer

        gc.collect()
        torch.cuda.empty_cache()
        self.load_s = round(time.time() - t0, 2)
        self.vram_gb = round(torch.cuda.memory_allocated(dev) / (1024**3), 3)
        print(
            f"[krt] Loaded {self.model_dir.name} (rate={rate0:.2f}b) in {self.load_s:.1f}s | "
            f"VRAM={self.vram_gb:.2f} GB | graph={self.use_cuda_graph}",
            flush=True,
        )

    @torch.no_grad()
    def generate_greedy(self, prompt_ids: list[int], max_new_tokens: int = 128, max_seq: int = 4096) -> tuple[list[int], dict]:
        """Single-GPU prefill + CUDA-Graph-captured M=1 greedy generation."""
        t_start = time.perf_counter()
        cache = StaticMuseCache(
            self.text_cfg.num_hidden_layers, 1, self.text_cfg.num_key_value_heads, max_seq, self.text_cfg.head_dim, self.dev,
        )
        t_pf0 = time.perf_counter()
        n_prompt = len(prompt_ids)
        ids_t = torch.tensor([prompt_ids], dtype=torch.long)
        emb = F.embedding(ids_t, self.embed_w_cpu).to(self.dev, torch.bfloat16)
        h = self.embed_norm(emb)
        pos_ids = torch.arange(n_prompt, device=self.dev, dtype=torch.long).unsqueeze(0)
        pos_emb = self.rotary_emb(h, pos_ids)
        cache.mode = "prefill"
        cache.prefill_len = n_prompt
        mk = {"config": self.text_cfg, "inputs_embeds": h, "attention_mask": None, "cache_position": pos_ids[0], "past_key_values": None}
        masks = {"full_attention": create_causal_mask(**mk), "sliding_attention": create_sliding_window_causal_mask(**mk)}
        for li, ly in enumerate(self.layers):
            pe = pos_emb if self.text_cfg.layer_rope_theta[li] else None
            h = ly(h, position_embeddings=pe, attention_mask=masks[self.text_cfg.layer_types[li]], position_ids=pos_ids, past_key_values=cache)
        logits = self.lm_head(self.final_norm(h[:, -1:, :]))[0, 0]
        torch.cuda.synchronize(self.dev)
        dt_pf = time.perf_counter() - t_pf0

        next_tok = int(logits.argmax().item())
        gen = [next_tok]

        emb_buf = torch.zeros((1, 1, self.text_cfg.hidden_size), device=self.dev, dtype=torch.bfloat16)
        mask_full = torch.full((1, 1, 1, max_seq), float("-inf"), device=self.dev, dtype=torch.bfloat16)
        mask_sl = torch.full((1, 1, 1, max_seq), float("-inf"), device=self.dev, dtype=torch.bfloat16)
        mask_full[:, :, :, :n_prompt] = 0.0
        sl0 = max(0, n_prompt - self.sliding_window)
        mask_sl[:, :, :, sl0:n_prompt] = 0.0
        pos_dec = torch.zeros((1, 1), device=self.dev, dtype=torch.long)
        out_tok_gpu = torch.zeros((1,), device=self.dev, dtype=torch.long)

        def _dec_step():
            hd = self.embed_norm(emb_buf)
            pe_d = self.rotary_emb(hd, pos_dec)
            md = {"full_attention": mask_full, "sliding_attention": mask_sl}
            for li, ly in enumerate(self.layers):
                pe = pe_d if self.text_cfg.layer_rope_theta[li] else None
                hd = ly(hd, position_embeddings=pe, attention_mask=md[self.text_cfg.layer_types[li]], position_ids=pos_dec, past_key_values=cache)
            lg = self.lm_head(self.final_norm(hd))[0, 0]
            out_tok_gpu.copy_(lg.argmax().unsqueeze(0))

        cache.mode = "decode"
        graph = None
        if self.use_cuda_graph:
            cache.write_pos_gpu.fill_(n_prompt)
            pos_dec.fill_(n_prompt)
            mask_full[:, :, :, n_prompt] = 0.0
            mask_sl[:, :, :, n_prompt] = 0.0
            emb_buf.copy_(self.embed_w_cpu[next_tok].view(1, 1, -1))
            s = torch.cuda.Stream(device=self.dev)
            s.wait_stream(torch.cuda.current_stream(self.dev))
            with torch.cuda.stream(s):
                _dec_step()
                _dec_step()
            torch.cuda.current_stream(self.dev).wait_stream(s)
            torch.cuda.synchronize(self.dev)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                _dec_step()
            torch.cuda.synchronize(self.dev)

        t_dec0 = time.perf_counter()
        cur_pos = n_prompt
        for _ in range(1, max_new_tokens):
            if next_tok in self.eos_ids or cur_pos >= max_seq - 1:
                break
            emb_buf.copy_(self.embed_w_cpu[next_tok].view(1, 1, -1), non_blocking=True)
            cache.write_pos_gpu.fill_(cur_pos)
            pos_dec.fill_(cur_pos)
            mask_full[:, :, :, cur_pos] = 0.0
            mask_sl[:, :, :, cur_pos] = 0.0
            if cur_pos >= self.sliding_window:
                mask_sl[:, :, :, cur_pos - self.sliding_window] = float("-inf")
            if graph is not None:
                graph.replay()
            else:
                _dec_step()
            next_tok = int(out_tok_gpu.item())
            gen.append(next_tok)
            cur_pos += 1
        torch.cuda.synchronize(self.dev)
        dt_dec = time.perf_counter() - t_dec0
        return gen, {
            "prompt_tokens": n_prompt,
            "gen_tokens": len(gen),
            "prefill_tok_s": n_prompt / max(dt_pf, 1e-6),
            "decode_tok_s": max(len(gen) - 1, 1) / max(dt_dec, 1e-6),
            "total_s": time.perf_counter() - t_start,
        }
