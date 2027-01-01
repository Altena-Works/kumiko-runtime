"""
Kumiko Runtime (krt) v2 — Cross-GPU Hardware-Adaptive Speed-of-Light PCLQ Runtime
=================================================================================
Portable across NVIDIA Ampere (sm_80/86), Ada (sm_89), Hopper (sm_90a), and
Blackwell (sm_100a/120). Pure PCLQ (N = 16,384, G_4 x G_4096, 0-ANS / 0-Mul).

v2 Architecture:
  - Cross-GPU Hardware Abstraction (`KrtDeviceProfile`) + Persisting L2 + `cp.async.cg` + `L2::evict_first`
  - R1 (`M = 1`):     Persistent Stream-K single-kernel deterministic decode (0% wave quant, 0 float atomicAdd,
                      4 LUT backends incl. Reg-L0 + SMEM/TMU Dual-Port + Multi-Symbol 2-Pair LUT)
  - R2 (`M = 2..16`): Speculative Tree / Small-Batch on-the-fly TC `mma.m16n8k32.s8`
  - R3 (`M = 17..64`):Fused Medium-Batch on-the-fly TC MMA (ZERO global DRAM unpack!)
  - R4 (`M > 64`):    Unpack + 128x128 3-stage `cp.async.cg` + L2 Z-Swizzle Tile-Scaled TC IGEMM
  - Option 1 Full O(T) Paged KV Cache (`fp8` / `int8` / `q4` / `bf16`) + GQA Split-KV Flash Decode
    + optional Long-Context Sparse KV Page Pruner (zero dense attention mask!)
  - Pure C++/CUDA Layer Engine (`krt_engine_*`, zero PyTorch ops in decode/verify/prefill!)
  - Q4_0 Group-64 or INT8 LM-Head + GPU Argmax + Built-in Zero-VRAM N-gram Speculative Decoding
"""
from __future__ import annotations

import ctypes
import gc
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig

try:
    from .krt_device import (
        CanonSlowDevC,
        KrtEngineConfigC,
        KrtLayerDescC,
        KrtLmHeadDescC,
        KrtProjDescC,
        LUT_ID_TO_NAME,
        LUT_NAME_TO_ID,
        LUT_SMEM_TEX_DUAL,
        configure_persisting_l2,
        load_cached_tuning,
        load_krt_cuda_lib,
        probe_device_profile,
        save_cached_tuning,
    )
    from .krt_kv_cache import PagedKvCache
    from .krt_noesis_halo import (
        HaloWorkingDeskKvCache,
        NoesisHaloBundleInfo,
        NoesisHaloNativeEngine,
        NoesisHaloV3LatticeBridge,
        detect_noesis_halo_bundle,
    )
    from .krt_speculative import (
        MultiBranchTreeDrafter,
        NgramPromptDrafter,
        SpecDraftTree,
        SpecDrafter,
        build_chain_tree_mask,
        verify_draft_chain_greedy,
        verify_draft_chain_greedy_from_preds,
        verify_draft_chain_sampled,
        verify_draft_tree_greedy_from_preds,
    )
    from .pclq_math import make_s2_signs
    from .pclq_muse_io import MUSE_PROJ_SPECS, ShardWeightLoader
    from .pclq_rt_format import (
        MODE_A_G2,
        MODE_A_G3,
        MODE_B_DUALPS,
        MODE_C_BP3E4,
        MODE_D_NP4P1,
        MODE_E_ZP4,
        build_fast_ps_polar_table,
        build_multisym_g2_lut,
        build_reg_lut32_from_fast_w,
        repack_pclq_rt_g2_to_bp3e4,
        repack_pclq_rt_g2_to_np4p1,
        repack_pclq_rt_to_zp4,
        transcode_proj_to_pclq_rt,
    )
except ImportError:
    from krt_device import (
        CanonSlowDevC,
        KrtEngineConfigC,
        KrtLayerDescC,
        KrtLmHeadDescC,
        KrtProjDescC,
        LUT_ID_TO_NAME,
        LUT_NAME_TO_ID,
        LUT_SMEM_TEX_DUAL,
        configure_persisting_l2,
        load_cached_tuning,
        load_krt_cuda_lib,
        probe_device_profile,
        save_cached_tuning,
    )
    from krt_kv_cache import PagedKvCache
    from krt_noesis_halo import (
        HaloWorkingDeskKvCache,
        NoesisHaloBundleInfo,
        NoesisHaloNativeEngine,
        NoesisHaloV3LatticeBridge,
        detect_noesis_halo_bundle,
    )
    from krt_speculative import (
        MultiBranchTreeDrafter,
        NgramPromptDrafter,
        SpecDraftTree,
        SpecDrafter,
        build_chain_tree_mask,
        verify_draft_chain_greedy,
        verify_draft_chain_greedy_from_preds,
        verify_draft_chain_sampled,
        verify_draft_tree_greedy_from_preds,
    )
    from pclq_math import make_s2_signs
    from pclq_muse_io import MUSE_PROJ_SPECS, ShardWeightLoader
    from pclq_rt_format import (
        MODE_A_G2,
        MODE_A_G3,
        MODE_B_DUALPS,
        MODE_C_BP3E4,
        MODE_D_NP4P1,
        MODE_E_ZP4,
        build_fast_ps_polar_table,
        build_multisym_g2_lut,
        build_reg_lut32_from_fast_w,
        repack_pclq_rt_g2_to_bp3e4,
        repack_pclq_rt_g2_to_np4p1,
        repack_pclq_rt_to_zp4,
        transcode_proj_to_pclq_rt,
    )


def load_pclq_sm120_dll() -> ctypes.CDLL:
    """Backward-compatible loader alias returning the v2 `krt_cuda` native library."""
    return load_krt_cuda_lib()


def quantize_lm_head_q4(w_bf16_cpu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Pack `[V, K]` BF16 LM-Head weights into Q4_0 group-64 zero-borrow format:
      - `w_q4_pack [V, K // 8]` int32 (containing uint32 nibbles `(q + 8) in [1..15]`)
      - `w_grp_sc  [V, K // 64]` float16 (`amax / 7.0`)
    Cuts LM-head VRAM & read bandwidth by ~2x vs INT8 (`0.68 GiB` vs `1.25 GiB` for 202K x 6656).
    """
    v, k = w_bf16_cpu.shape
    assert k % 64 == 0, f"Q4 LM-head requires K % 64 == 0, got K={k}"
    n_grp = k // 64
    w_q4_out = torch.empty((v, k // 8), dtype=torch.int32)
    w_sc_out = torch.empty((v, n_grp), dtype=torch.float16)

    # Chunk along V to bound peak host RAM during load
    chunk = 8192
    for v0 in range(0, v, chunk):
        v1 = min(v0 + chunk, v)
        wf = w_bf16_cpu[v0:v1].float().view(v1 - v0, n_grp, 64)
        amax = wf.abs().amax(dim=-1).clamp(min=1e-8)
        sc = amax / 7.0
        q = (wf / sc.unsqueeze(-1)).round().clamp(-7, 7).to(torch.int16) + 8  # [c, n_grp, 64] in [1..15]
        u = q.to(torch.uint8).view(v1 - v0, k // 8, 2, 4)
        pk_b = (u[:, :, 0, :] | (u[:, :, 1, :] << 4)).contiguous()
        w_q4_out[v0:v1] = pk_b.view(torch.int32).view(v1 - v0, k // 8)
        w_sc_out[v0:v1] = sc.to(torch.float16)
    return w_q4_out, w_sc_out


class PclqSharedScratch:
    """Reusable single-GPU scratch arena (zero dynamic large allocations during decode/prefill)."""

    def __init__(
        self,
        max_k: int,
        max_proj_elems: int,
        vocab_size: int,
        hidden_size: int,
        dev: torch.device,
        max_direct_b: int = 64,
        need_bf16_unpack: bool = False,
    ):
        self.dev = dev
        self.max_k = int(max_k)
        self.max_proj_elems = int(max_proj_elems)
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.max_direct_b = int(max_direct_b)
        self.need_bf16_unpack = bool(need_bf16_unpack)
        self._released = True
        self.ensure_allocated()

    def ensure_allocated(self) -> None:
        if not self._released:
            return
        dev = self.dev
        max_direct_b = self.max_direct_b
        max_k = self.max_k
        max_proj_elems = self.max_proj_elems
        vocab_size = self.vocab_size
        hidden_size = self.hidden_size
        max_kblk = max_k // 64
        self.xq_bat = torch.empty((max_direct_b, max_k), device=dev, dtype=torch.int8)
        self.sc_bat = torch.empty((max_direct_b, max_kblk), device=dev, dtype=torch.float32)
        self.xq_multi = torch.empty((4, max_direct_b, hidden_size), device=dev, dtype=torch.int8)
        self.sc_multi = torch.empty((4, max_direct_b, hidden_size // 64), device=dev, dtype=torch.float32)
        self.lm_xq = torch.empty((max_direct_b, hidden_size), device=dev, dtype=torch.int8)
        self.lm_xsc = torch.empty((max_direct_b,), device=dev, dtype=torch.float32)
        self.lm_gsum = torch.empty((max_direct_b, hidden_size // 64), device=dev, dtype=torch.int32)
        self.logits_bat = torch.empty((max_direct_b, vocab_size), device=dev, dtype=torch.float32)
        max_nb = ((4 * max_k + hidden_size) // 128) + 64
        sk_elems = max(max_nb * 16 * 256, 8 * 16 * max(max_k, hidden_size))
        self.sk_buf = torch.empty((sk_elems,), device=dev, dtype=torch.float32)
        self.sk_done = torch.zeros((max_nb,), device=dev, dtype=torch.int32)
        self.w_i8 = torch.empty((max_proj_elems,), device=dev, dtype=torch.int8)
        self.w_bf16 = torch.empty((max_proj_elems if self.need_bf16_unpack else 0,), device=dev, dtype=torch.bfloat16)
        self.tile_scales = torch.empty((max_proj_elems // 16384 + 64,), device=dev, dtype=torch.float32)
        self._xq_pf = torch.empty((0,), device=dev, dtype=torch.int8)
        self._sc_pf = torch.empty((0,), device=dev, dtype=torch.float32)
        self._released = False

    def release_unused(self) -> None:
        """Release heavy scratch buffers once the C++ `KrtEngine` owns its own scratch (~210 MiB VRAM saved)."""
        if self._released:
            return
        dev = self.dev
        self.xq_bat = torch.empty((0, 0), device=dev, dtype=torch.int8)
        self.sc_bat = torch.empty((0, 0), device=dev, dtype=torch.float32)
        self.xq_multi = torch.empty((0,), device=dev, dtype=torch.int8)
        self.sc_multi = torch.empty((0,), device=dev, dtype=torch.float32)
        self.lm_xq = torch.empty((0, 0), device=dev, dtype=torch.int8)
        self.lm_xsc = torch.empty((0,), device=dev, dtype=torch.float32)
        self.lm_gsum = torch.empty((0, 0), device=dev, dtype=torch.int32)
        self.logits_bat = torch.empty((0, 0), device=dev, dtype=torch.float32)
        self.sk_buf = torch.empty((0,), device=dev, dtype=torch.float32)
        self.sk_done = torch.empty((0,), device=dev, dtype=torch.int32)
        self.w_i8 = torch.empty((0,), device=dev, dtype=torch.int8)
        self.w_bf16 = torch.empty((0,), device=dev, dtype=torch.bfloat16)
        self.tile_scales = torch.empty((0,), device=dev, dtype=torch.float32)
        self._xq_pf = torch.empty((0,), device=dev, dtype=torch.int8)
        self._sc_pf = torch.empty((0,), device=dev, dtype=torch.float32)
        self._released = True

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


class PclqPolarConstPool:
    """Shares constant per-(rate, blk_k, blk_n) Polar masks, modal LUTs, Reg-L0 & Multi-Symbol LUTs."""

    def __init__(self, dev: torch.device):
        self.dev = dev
        self._pol: dict[tuple[float, int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._fast_ps: dict[tuple[float, int, int], torch.Tensor] = {}
        self._dec: dict[tuple[float, int, int, int], dict[str, Any]] = {}

    def get_polar(self, rt_proj: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (round(float(rt_proj["rate"]), 2), int(rt_proj["blk_k"]), int(rt_proj["blk_n"]))
        if key not in self._pol:
            self._pol[key] = (
                rt_proj["info_mask_T"].to(self.dev).contiguous(),
                rt_proj["dither_T"].to(self.dev).contiguous(),
                rt_proj["prefix_popc_T"].to(self.dev).contiguous(),
            )
        return self._pol[key]

    def get_fast_ps_tbl(self, rt_proj: dict) -> torch.Tensor:
        key = (round(float(rt_proj["rate"]), 2), int(rt_proj["blk_k"]), int(rt_proj["blk_n"]))
        if key not in self._fast_ps:
            im = rt_proj["info_mask_T"].numpy() if hasattr(rt_proj["info_mask_T"], "numpy") else np.asarray(rt_proj["info_mask_T"])
            di = rt_proj["dither_T"].numpy() if hasattr(rt_proj["dither_T"], "numpy") else np.asarray(rt_proj["dither_T"])
            pp = rt_proj["prefix_popc_T"].numpy() if hasattr(rt_proj["prefix_popc_T"], "numpy") else np.asarray(rt_proj["prefix_popc_T"])
            tbl_np, _ = build_fast_ps_polar_table(im, di, pp)
            self._fast_ps[key] = torch.from_numpy(tbl_np).to(self.dev).contiguous()
        return self._fast_ps[key]

    def get_dec_gpu(self, rt_proj: dict) -> dict[str, Any]:
        rt_mode = int(rt_proj["rt_mode"])
        b_raw = int(rt_proj["b_raw"])
        key = (round(float(rt_proj["rate"]), 2), int(rt_proj["modal_di"]), rt_mode, b_raw)
        if key not in self._dec:
            d0, d1 = rt_proj["dec0"], rt_proj["dec1"]
            reg_lut32_np = build_reg_lut32_from_fast_w(d0["fast_w"], rt_mode)
            if rt_mode == MODE_A_G2 and b_raw == 0:
                fw2_val_np, fw2_len_np = build_multisym_g2_lut(d0["fast_w"], b_raw)
                fw2_cov = float((fw2_len_np != 0).mean())
                fw2_val_t = torch.from_numpy(fw2_val_np).to(self.dev).contiguous()
                fw2_len_t = torch.from_numpy(fw2_len_np).to(self.dev).contiguous()
            else:
                fw2_cov = 0.0
                fw2_val_t = None
                fw2_len_t = None

            self._dec[key] = {
                "fw0": torch.from_numpy(d0["fast_w"]).to(self.dev).contiguous(),
                "fl0": torch.from_numpy(d0["fast_l"]).to(self.dev).contiguous(),
                "fc0_np": np.ascontiguousarray(d0["first_code"], dtype=np.uint32),
                "fi0_np": np.ascontiguousarray(d0["first_idx"], dtype=np.uint16),
                "cl0_np": np.ascontiguousarray(d0["count_len"], dtype=np.uint16),
                "fc0": torch.from_numpy(d0["first_code"]).to(self.dev).contiguous(),
                "fi0": torch.from_numpy(d0["first_idx"]).to(self.dev).contiguous(),
                "cl0": torch.from_numpy(d0["count_len"]).to(self.dev).contiguous(),
                "sp0": torch.from_numpy(d0["sorted_payload"]).to(self.dev).contiguous(),
                "ml0": int(d0["max_len"]),
                "is_rle0": int(d0["is_rle"]),
                "fw1": torch.from_numpy(d1["fast_w"]).to(self.dev).contiguous(),
                "fl1": torch.from_numpy(d1["fast_l"]).to(self.dev).contiguous(),
                "fc1_np": np.ascontiguousarray(d1["first_code"], dtype=np.uint32),
                "fi1_np": np.ascontiguousarray(d1["first_idx"], dtype=np.uint16),
                "cl1_np": np.ascontiguousarray(d1["count_len"], dtype=np.uint16),
                "fc1": torch.from_numpy(d1["first_code"]).to(self.dev).contiguous(),
                "fi1": torch.from_numpy(d1["first_idx"]).to(self.dev).contiguous(),
                "cl1": torch.from_numpy(d1["count_len"]).to(self.dev).contiguous(),
                "sp1": torch.from_numpy(d1["sorted_payload"]).to(self.dev).contiguous(),
                "ml1": int(d1["max_len"]),
                "is_rle1": int(d1["is_rle"]),
                "reg_lut32": torch.from_numpy(reg_lut32_np).to(self.dev).contiguous(),
                "fw2_val": fw2_val_t,
                "fw2_len": fw2_len_t,
                "fw2_cov": fw2_cov,
            }
        return self._dec[key]


def _make_canon_slow_c(fc_np: np.ndarray, fi_np: np.ndarray, cl_np: np.ndarray, ml: int, sp_ptr: int) -> CanonSlowDevC:
    s = CanonSlowDevC()
    for i in range(min(22, len(fc_np))):
        s.first_code[i] = int(fc_np[i])
        s.first_idx[i] = int(fi_np[i])
        s.count_len[i] = int(cl_np[i])
    s.max_len = int(ml)
    s.sorted_payload = int(sp_ptr)
    return s


class PclqLinear(nn.Module):
    """Cross-GPU Kumiko Runtime v2 PCLQ Linear (R1 Stream-K, R2 M16, R3 Fused M64, R4 128x128 IGEMM)."""

    def __init__(
        self,
        rt_proj: dict,
        lib: ctypes.CDLL,
        scratch: PclqSharedScratch,
        const_pool: PclqPolarConstPool,
        dev: torch.device,
        lut_mode: int = LUT_SMEM_TEX_DUAL,
        enable_multisym_lut: bool | str = "auto",
        num_sms: int = 0,
        ctas_per_sm: int = 3,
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
        self.lut_mode = int(lut_mode)
        self.enable_multisym_lut = enable_multisym_lut
        self.num_sms = int(num_sms)
        self.ctas_per_sm = int(ctas_per_sm)

        if self.n_nblk <= 4 and self.n_kblk >= 16:
            self.outer_sk_m16 = 8
        elif self.n_nblk <= 60 and self.n_kblk >= 16:
            self.outer_sk_m16 = 2
        else:
            self.outer_sk_m16 = 1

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

    def _use_multisym_fw2(self) -> bool:
        d = self.dec
        if d["fw2_val"] is None or d["fw2_len"] is None:
            return False
        if isinstance(self.enable_multisym_lut, str) and self.enable_multisym_lut == "auto":
            # Only enable 2-pair multi-symbol LUT when hit coverage >= 70% (avoids 99.96% warp divergence at 4.0b!)
            return float(d.get("fw2_cov", 0.0)) >= 0.70
        return bool(self.enable_multisym_lut)

    def to_c_desc(self) -> KrtProjDescC:
        d = self.dec
        use_fw2 = self._use_multisym_fw2()
        return KrtProjDescC(
            rt_buf=self.rt_buf.data_ptr(),
            tile_off_16b=self.tile_off_16b.data_ptr(),
            info_mask_T=self.info_mask_T.data_ptr(),
            dither_T=self.dither_T.data_ptr(),
            prefix_popc_T=self.prefix_popc_T.data_ptr(),
            fast_w0=d["fw0"].data_ptr(),
            fast_l0=d["fl0"].data_ptr(),
            fast_w1=d["fw1"].data_ptr(),
            fast_l1=d["fl1"].data_ptr(),
            reg_lut32=d["reg_lut32"].data_ptr(),
            fast_w2_val=d["fw2_val"].data_ptr() if use_fw2 else 0,
            fast_w2_len=d["fw2_len"].data_ptr() if use_fw2 else 0,
            slow0=_make_canon_slow_c(d["fc0_np"], d["fi0_np"], d["cl0_np"], d["ml0"], d["sp0"].data_ptr()),
            slow1=_make_canon_slow_c(d["fc1_np"], d["fi1_np"], d["cl1_np"], d["ml1"], d["sp1"].data_ptr()),
            su=self.su_f32.data_ptr(),
            sv=self.sv_f32.data_ptr(),
            s2=self.s2_f32.data_ptr(),
            ol_n=self.ol_n.data_ptr() if self.ol_n is not None else 0,
            ol_k=self.ol_k.data_ptr() if self.ol_k is not None else 0,
            ol_dv=self.ol_dv.data_ptr() if self.ol_dv is not None else 0,
            n_outliers=self.n_outliers,
            N=self.out_features,
            K=self.in_features,
            blk_k=self.blk_k,
            n_kblk=self.n_kblk,
            n_nblk=self.n_nblk,
            rt_mode=self.rt_mode,
            b_raw=self.b_raw,
            is_rle0=d["is_rle0"],
            is_rle1=d["is_rle1"],
            k0=self.k0,
            max_tile_bytes=self.max_tile_bytes,
        )

    def _apply_outliers(self, xq: torch.Tensor, xsc: torch.Tensor, y: torch.Tensor, M: int, stream: int) -> None:
        if self.n_outliers > 0:
            self.lib.launch_pclq_outlier_fixup(
                self.ol_n.data_ptr(), self.ol_k.data_ptr(), self.ol_dv.data_ptr(),
                xq.data_ptr(), xsc.data_ptr(), self.sv_f32.data_ptr(),
                y.data_ptr(), self.n_outliers, M, self.out_features, self.in_features, self.blk_k, stream,
            )

    def forward_prepped(self, xq: torch.Tensor, xsc: torch.Tensor, M: int, orig_shape: tuple, device: torch.device) -> torch.Tensor:
        sc = self.scratch
        sc.ensure_allocated()
        d = self.dec
        stream = torch.cuda.current_stream(device).cuda_stream
        y_out = torch.empty((M, self.out_features), device=device, dtype=torch.bfloat16)

        if M == 1:
            launch_krt_streamk_multi_m1_py(
                [self], xq.unsqueeze(0), xsc.unsqueeze(0), [y_out], sc,
                lut_mode=self.lut_mode, num_sms=self.num_sms, ctas_per_sm=self.ctas_per_sm,
                enable_multisym_lut=self._use_multisym_fw2(), stream=stream,
            )
            return y_out.view(*orig_shape, self.out_features)

        if self.rt_mode in (MODE_C_BP3E4, MODE_D_NP4P1, MODE_E_ZP4) and M <= 3:
            for m in range(M):
                launch_krt_streamk_multi_m1_py(
                    [self], xq[m : m + 1].unsqueeze(0), xsc[m : m + 1].unsqueeze(0), [y_out[m : m + 1]], sc,
                    lut_mode=self.lut_mode, num_sms=self.num_sms, ctas_per_sm=self.ctas_per_sm,
                    enable_multisym_lut=False, stream=stream,
                )
            return y_out.view(*orig_shape, self.out_features)

        if self.rt_mode not in (MODE_C_BP3E4, MODE_D_NP4P1, MODE_E_ZP4) and M <= 8 and self.b_raw == 0:
            self.lib.launch_pclq_mma_m16(
                self.rt_buf.data_ptr(), self.tile_off_16b.data_ptr(),
                self.info_mask_T.data_ptr(), self.dither_T.data_ptr(), self.prefix_popc_T.data_ptr(),
                d["fw0"].data_ptr(), d["fl0"].data_ptr(), d["fw1"].data_ptr(), d["fl1"].data_ptr(),
                d["fc0_np"].ctypes.data, d["fi0_np"].ctypes.data, d["cl0_np"].ctypes.data, d["ml0"], d["sp0"].data_ptr(),
                d["fc1_np"].ctypes.data, d["fi1_np"].ctypes.data, d["cl1_np"].ctypes.data, d["ml1"], d["sp1"].data_ptr(),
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
                d["fc0_np"].ctypes.data, d["fi0_np"].ctypes.data, d["cl0_np"].ctypes.data, d["ml0"], d["sp0"].data_ptr(),
                d["fc1_np"].ctypes.data, d["fi1_np"].ctypes.data, d["cl1_np"].ctypes.data, d["ml1"], d["sp1"].data_ptr(),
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
                d["fc0_np"].ctypes.data, d["fi0_np"].ctypes.data, d["cl0_np"].ctypes.data, d["ml0"], d["sp0"].data_ptr(),
                d["fc1_np"].ctypes.data, d["fi1_np"].ctypes.data, d["cl1_np"].ctypes.data, d["ml1"], d["sp1"].data_ptr(),
                w_bf.data_ptr(), 0,
                self.rt_mode, self.blk_k, self.b_raw, d["is_rle0"], d["is_rle1"],
                self.out_features, self.n_kblk, self.k0, self.max_tile_bytes, stream,
            )
            x_f = (xq.view(M, self.n_kblk, self.blk_k).float() * xsc.unsqueeze(-1)).view(M, self.in_features).to(torch.bfloat16)
            y_bf = (torch.matmul(x_f, w_bf.T).float() * self.sv_f32.unsqueeze(0)).to(torch.bfloat16)
            return y_bf.view(*orig_shape, self.out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.scratch.ensure_allocated()
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features).contiguous()
        M = x2d.shape[0]
        stream = torch.cuda.current_stream(x.device).cuda_stream
        if M <= self.scratch.max_direct_b and self.in_features <= self.scratch.xq_bat.shape[1]:
            xq = self.scratch.xq_bat.view(-1)[: M * self.in_features].view(M, self.in_features)
            xsc = self.scratch.sc_bat.view(-1)[: M * self.n_kblk].view(M, self.n_kblk)
        else:
            xq, xsc = self.scratch.get_pf_xq(M, self.in_features, self.blk_k)
        self.lib.launch_pclq_prep_i8_blk_bf16(
            x2d.data_ptr(), self.su_f32.data_ptr(), self.s2_f32.data_ptr(),
            xq.data_ptr(), xsc.data_ptr(), M, self.in_features, self.blk_k, stream,
        )
        return self.forward_prepped(xq, xsc, M, orig_shape, x.device)


def launch_krt_streamk_multi_m1_py(
    projs: list[PclqLinear],
    xq_m: torch.Tensor,
    sc_m: torch.Tensor,
    y_outs: list[torch.Tensor],
    scratch: PclqSharedScratch,
    lut_mode: int = LUT_SMEM_TEX_DUAL,
    num_sms: int = 0,
    ctas_per_sm: int = 3,
    enable_multisym_lut: bool = True,
    stream: int = 0,
) -> None:
    """Invoke v2 Persistent Stream-K `k_krt_streamk_multi_m1` for 1..4 projections."""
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
    reg_luts = _ptrs(lambda p: p.dec["reg_lut32"].data_ptr())
    fw2_vals = _ptrs(lambda p: p.dec["fw2_val"].data_ptr() if (enable_multisym_lut and p.dec["fw2_val"] is not None) else 0)
    fw2_lens = _ptrs(lambda p: p.dec["fw2_len"].data_ptr() if (enable_multisym_lut and p.dec["fw2_len"] is not None) else 0)
    fc0s = _ptrs(lambda p: p.dec["fc0_np"].ctypes.data)
    fi0s = _ptrs(lambda p: p.dec["fi0_np"].ctypes.data)
    cl0s = _ptrs(lambda p: p.dec["cl0_np"].ctypes.data)
    ml0s = _ints(lambda p: p.dec["ml0"])
    sp0s = _ptrs(lambda p: p.dec["sp0"].data_ptr())
    fc1s = _ptrs(lambda p: p.dec["fc1_np"].ctypes.data)
    fi1s = _ptrs(lambda p: p.dec["fi1_np"].ctypes.data)
    cl1s = _ptrs(lambda p: p.dec["cl1_np"].ctypes.data)
    ml1s = _ints(lambda p: p.dec["ml1"])
    sp1s = _ptrs(lambda p: p.dec["sp1"].data_ptr())
    x_i8s = vp_arr(*([xq_m[i].data_ptr() for i in range(n)] + [0] * (4 - n)))
    x_scs = vp_arr(*([sc_m[i].data_ptr() for i in range(n)] + [0] * (4 - n)))
    svs = _ptrs(lambda p: p.sv_f32.data_ptr())
    ys = vp_arr(*([y_outs[i].data_ptr() for i in range(n)] + [0] * (4 - n)))
    Ns = _ints(lambda p: p.out_features)
    max_tb = max(p.max_tile_bytes for p in projs)

    p0.lib.launch_krt_streamk_multi_m1(
        n,
        ctypes.byref(rt_bufs), ctypes.byref(t_offs),
        ctypes.byref(fw0s), ctypes.byref(fl0s), ctypes.byref(fw1s), ctypes.byref(fl1s),
        ctypes.byref(reg_luts), ctypes.byref(fw2_vals), ctypes.byref(fw2_lens),
        ctypes.byref(fc0s), ctypes.byref(fi0s), ctypes.byref(cl0s), ctypes.byref(ml0s), ctypes.byref(sp0s),
        ctypes.byref(fc1s), ctypes.byref(fi1s), ctypes.byref(cl1s), ctypes.byref(ml1s), ctypes.byref(sp1s),
        ctypes.byref(x_i8s), ctypes.byref(x_scs), ctypes.byref(svs),
        ctypes.byref(ys), scratch.sk_buf.data_ptr(), scratch.sk_done.data_ptr(), ctypes.byref(Ns),
        p0.info_mask_T.data_ptr(), p0.dither_T.data_ptr(), p0.prefix_popc_T.data_ptr(),
        p0.rt_mode, p0.blk_k, p0.b_raw, p0.dec["is_rle0"], p0.dec["is_rle1"],
        p0.n_kblk, p0.k0, max_tb, int(lut_mode), int(num_sms), int(ctas_per_sm), stream,
    )
    for i, p in enumerate(projs):
        if p.n_outliers > 0:
            p._apply_outliers(xq_m[i], sc_m[i], y_outs[i], 1, stream)


# Backward-compatible v1 helper name
def launch_pclq_multi_m1_py(projs, xq_m, sc_m, y_outs, scratch, outer_sk, stream) -> None:
    launch_krt_streamk_multi_m1_py(projs, xq_m, sc_m, y_outs, scratch, stream=stream)


class PclqQuantLMHead(nn.Module):
    """Quantized LM-Head supporting Q4_0 Group-64 (`0.68 GiB`) or per-row INT8 (`1.25 GiB`)."""

    def __init__(
        self,
        w_bf16_cpu: torch.Tensor,
        lib: ctypes.CDLL,
        scratch: PclqSharedScratch,
        dev: torch.device,
        text_cfg,
        lm_head_dtype: str = "q4",
    ):
        super().__init__()
        self.vocab_size, self.in_features = w_bf16_cpu.shape
        self.lib = lib
        self.scratch = scratch
        self.dtype_mode = 1 if lm_head_dtype.lower() in ("q4", "q4_0") else 0
        self.out_mult = float(getattr(text_cfg, "output_multiplier", 1.0) or 1.0)
        self.softcap = float(getattr(text_cfg, "final_logit_softcapping", 0.0) or 0.0)
        if self.dtype_mode == 1:
            w_q4, w_sc = quantize_lm_head_q4(w_bf16_cpu)
            self.register_buffer("w_pack", w_q4.to(dev).contiguous(), persistent=False)
            self.register_buffer("w_sc", w_sc.to(dev).contiguous(), persistent=False)
        else:
            w_f = w_bf16_cpu.float()
            amax = w_f.abs().amax(dim=1).clamp(min=1e-8)
            w_sc = (amax / 127.0).contiguous()
            w_i8 = (w_f / w_sc.unsqueeze(1)).round().clamp(-127, 127).to(torch.int8).contiguous()
            self.register_buffer("w_pack", w_i8.to(dev), persistent=False)
            self.register_buffer("w_sc", w_sc.to(dev), persistent=False)

    def to_c_desc(self) -> KrtLmHeadDescC:
        return KrtLmHeadDescC(
            mode=self.dtype_mode,
            w_pack=self.w_pack.data_ptr(),
            w_sc=self.w_sc.data_ptr(),
            out_mult=self.out_mult,
            softcap=self.softcap,
            vocab_size=self.vocab_size,
        )

    def forward(self, x: torch.Tensor, apply_cap: bool = True) -> torch.Tensor:
        self.scratch.ensure_allocated()
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features).contiguous()
        M = x2d.shape[0]
        stream = torch.cuda.current_stream(x.device).cuda_stream
        out = self.scratch.logits_bat[:M, : self.vocab_size] if M <= self.scratch.max_direct_b else torch.empty((M, self.vocab_size), device=x.device, dtype=torch.float32)
        xq = self.scratch.lm_xq[:M] if M <= self.scratch.max_direct_b else torch.empty((M, self.in_features), device=x.device, dtype=torch.int8)
        xsc = self.scratch.lm_xsc[:M] if M <= self.scratch.max_direct_b else torch.empty((M,), device=x.device, dtype=torch.float32)
        om = self.out_mult if apply_cap else 1.0
        sc = self.softcap if apply_cap else 0.0
        if self.dtype_mode == 1:
            gsum = self.scratch.lm_gsum[:M] if M <= self.scratch.max_direct_b else torch.empty((M, self.in_features // 64), device=x.device, dtype=torch.int32)
            self.lib.launch_krt_q4_lmhead_softcap(
                x2d.data_ptr(), xq.data_ptr(), xsc.data_ptr(), gsum.data_ptr(),
                self.w_pack.data_ptr(), self.w_sc.data_ptr(), out.data_ptr(),
                om, sc, M, self.vocab_size, self.in_features, stream,
            )
        else:
            self.lib.launch_pclq_int8_lmhead_softcap(
                x2d.data_ptr(), xq.data_ptr(), xsc.data_ptr(),
                self.w_pack.data_ptr(), self.w_sc.data_ptr(), out.data_ptr(),
                om, sc, M, self.vocab_size, self.in_features, stream,
            )
        return out.view(*orig_shape, self.vocab_size)


PclqInt8LMHead = PclqQuantLMHead


class HaloSession:
    """
    Strict Total-O(1) Noesis-Halo v2 / v3 session bound to a `KumikoRuntime` instance.

    Coordinates:
      - Fixed O(1) GPU Working Desk (`HaloWorkingDeskKvCache`: Global Halo + SWA Circular Ring)
      - Native C++17 `NoesisHaloNativeEngine` (v2 or v3 with Antipodal Quadrature + Tier-XL)
      - Optional v3 `EpistemicCrystalLattice` + `ChronoGrounder` (`NoesisHaloV3LatticeBridge`)
      - Zero-copy 70%-depth hidden tap & last-global query tap for TBCR turn routing
      - 100% CUDA-Graph-safe circular ring decode (0 recaptures across infinite wrap-around)
    """

    def __init__(
        self,
        rt: "KumikoRuntime",
        *,
        halo_version: str = "v3",
        window_size: int = 1024,
        sink_size: int = 4,
        system_prefix_slots: int = 0,
        recall_slots: int = 512,
        config_overrides: dict[str, Any] | None = None,
        lib_path: str | Path | None = None,
        gist_safetensors_path: str | Path | None = None,
        enable_v3_lattice: bool | str = "auto",
        epistemic_lattice_config: dict[str, Any] | None = None,
        enable_tier4_index: bool = False,
    ):
        self.rt = rt
        tc = rt.text_cfg
        self.hidden_size = int(tc.hidden_size)
        self.n_kv_heads = int(tc.num_key_value_heads)
        self.head_dim = int(tc.head_dim)
        self.global_layer_indices = list(rt.global_layer_indices)
        self.n_global_layers = len(self.global_layer_indices)
        self.halo_version = "v3" if str(halo_version).lower() in ("v3", "3", "noesis_halo_v3") else "v2"

        self.desk = HaloWorkingDeskKvCache(
            n_layers=int(tc.num_hidden_layers),
            global_layer_indices=self.global_layer_indices,
            n_kv_heads=self.n_kv_heads,
            head_dim=self.head_dim,
            dev=rt.dev,
            kv_dtype=rt.kv_dtype,
            sink_size=int(sink_size),
            system_prefix_slots=int(system_prefix_slots),
            recall_slots=int(recall_slots),
            window_size=int(window_size),
            sliding_window=int(rt.sliding_window),
            max_prefill_chunk=int(rt.max_prefill_chunk),
        )

        # Build RoPE inv_freq for global layers if they use RoPE (None for NoPE global layers like Muse-Glimmer)
        global_thetas = [float(tc.layer_rope_theta[li] or 0.0) for li in self.global_layer_indices]
        rope_theta_g = next((t for t in global_thetas if t > 0.0), 0.0)
        if rope_theta_g > 0.0:
            inv_freq = (rope_theta_g ** (-np.arange(0, self.head_dim, 2, dtype=np.float32) / self.head_dim)).astype(np.float32)
            rotary_dim = self.head_dim
        else:
            inv_freq = None
            rotary_dim = 0

        ov = dict(config_overrides or {})
        ov.setdefault("window_size", self.desk.window_size)
        ov.setdefault("sink_size", int(sink_size))
        ov.setdefault("system_prefix_slots", int(system_prefix_slots))
        ov.setdefault("recall_slots", self.desk.recall_slots)
        if rope_theta_g <= 0.0:
            ov.setdefault("rephase_recall_beyond", 0)

        self.halo = NoesisHaloNativeEngine(
            n_global_layers=self.n_global_layers,
            n_kv_heads=self.n_kv_heads,
            head_dim=self.head_dim,
            hidden_size=self.hidden_size,
            inv_freq=inv_freq,
            rotary_dim=rotary_dim,
            config_overrides=ov,
            lib_path=lib_path,
            halo_version=self.halo_version,
            gist_safetensors_path=gist_safetensors_path,
            rope_freq_base=rope_theta_g if rope_theta_g > 0.0 else None,
        )

        # Optional Noesis-Halo v3 Pillar 2/3 EpistemicCrystalLattice + ChronoGrounder
        want_lattice = (enable_v3_lattice is True) or (enable_v3_lattice == "auto" and self.halo_version == "v3")
        self.lattice: NoesisHaloV3LatticeBridge | None = None
        if want_lattice:
            lat_cfg = dict(epistemic_lattice_config or {})
            preset = str(lat_cfg.pop("preset", "compact"))
            d_emb = int(lat_cfg.pop("d_emb", self.halo.get_metrics().get("gist_d_vec", 0) or 256))
            br = NoesisHaloV3LatticeBridge(self.halo, preset=preset, d_emb=d_emb, config_overrides=lat_cfg)
            if br.available:
                self.lattice = br

        # Optional GPU Tier-4 FilteredAnnIndex sidecar
        self.tier4_index = None
        if enable_tier4_index:
            try:
                from .krt_spatial_index import FilteredAnnIndex
            except ImportError:
                from krt_spatial_index import FilteredAnnIndex
            d_t4 = int(self.halo.get_metrics().get("gist_d_vec", 0) or min(self.hidden_size, 256))
            self.tier4_index = FilteredAnnIndex(dim=d_t4, dev=rt.dev)

        # Strict O(1) host ring buffer for 70%-depth hidden states & token metadata
        self._ring_tok_ids = np.zeros((self.desk.window_size,), dtype=np.int32)
        self._ring_pos = np.full((self.desk.window_size,), -1, dtype=np.int64)
        self._ring_hidden = np.zeros((self.desk.window_size, self.hidden_size), dtype=np.float32)

        self.cur_pos = 0
        self.last_tap_hidden_f32: np.ndarray | None = None
        self.last_tap_query_q_f32: np.ndarray | None = None

        # Bind desk to C++ Layer Engine & fetch zero-copy tap device pointers
        self._tap_h_ptr = ctypes.c_void_p(0)
        self._tap_q_ptr = ctypes.c_void_p(0)
        self.rt.bind_halo_desk(self.desk)
        self.rt.lib.krt_engine_get_tap_ptrs(
            self.rt._engine_handle, ctypes.byref(self._tap_h_ptr), ctypes.byref(self._tap_q_ptr)
        )

    def _read_dev_bf16_as_f32(self, dev_ptr: int, shape: tuple[int, ...]) -> np.ndarray:
        """Read a BF16 device buffer at `dev_ptr` directly into a CPU FP32 numpy array."""
        nbytes = int(np.prod(shape)) * 2
        if not dev_ptr or nbytes <= 0:
            return np.zeros(shape, dtype=np.float32)
        arr_u16 = np.empty(shape, dtype=np.uint16)
        torch.cuda.synchronize(self.rt.dev)
        # Copy device memory -> host uint16 buffer via CUDA Driver API (cuMemcpyDtoH) or torch CUDA tensor wrap
        t_host = torch.from_numpy(arr_u16).view(torch.bfloat16)
        self._memcpy_d2h(dev_ptr, arr_u16.ctypes.data, nbytes)
        return t_host.float().numpy()

    def _read_dev_f32(self, dev_ptr: int, shape: tuple[int, ...]) -> np.ndarray:
        nbytes = int(np.prod(shape)) * 4
        if not dev_ptr or nbytes <= 0:
            return np.zeros(shape, dtype=np.float32)
        arr = np.empty(shape, dtype=np.float32)
        torch.cuda.synchronize(self.rt.dev)
        self._memcpy_d2h(dev_ptr, arr.ctypes.data, nbytes)
        return arr

    def _memcpy_d2h(self, src_dev_ptr: int, dst_host_ptr: int, nbytes: int) -> None:
        if not hasattr(self, "_cu_memcpy_dtoh"):
            drv = ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
            fn = drv.cuMemcpyDtoH_v2
            fn.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
            fn.restype = ctypes.c_int
            self._cu_memcpy_dtoh = fn
        rc = self._cu_memcpy_dtoh(ctypes.c_void_p(dst_host_ptr), ctypes.c_uint64(src_dev_ptr), ctypes.c_size_t(nbytes))
        if rc != 0:
            raise RuntimeError(f"cuMemcpyDtoH_v2 failed rc={rc}")

    def reset(self) -> None:
        self.desk.reset()
        self.halo.reset()
        if self.lattice is not None:
            self.lattice.reset()
        self._ring_pos.fill(-1)
        self.cur_pos = 0
        self.last_tap_hidden_f32 = None
        self.last_tap_query_q_f32 = None

    def _evict_ring_indices(self, ring_indices: list[int]) -> None:
        """Extract GPU KV for occupied `ring_indices` (in chronological order) and ingest into Noesis-Halo."""
        occ = [ri for ri in ring_indices if self._ring_pos[ri] >= 0]
        if not occ:
            return
        # Sort by original monotonic position to guarantee exact causal ingestion order
        occ.sort(key=lambda ri: int(self._ring_pos[ri]))
        # Split into contiguous monotonic runs
        runs: list[list[int]] = []
        cur_run: list[int] = [occ[0]]
        for ri in occ[1:]:
            if int(self._ring_pos[ri]) == int(self._ring_pos[cur_run[-1]]) + 1:
                cur_run.append(ri)
            else:
                runs.append(cur_run)
                cur_run = [ri]
        runs.append(cur_run)

        for run in runs:
            slots = [self.desk.window_base + ri for ri in run]
            k_ev, v_ev = self.desk.extract_slots_f32(slots)
            h_ev = self._ring_hidden[run]
            toks_ev = self._ring_tok_ids[run]
            start_pos = int(self._ring_pos[run[0]])
            txt = None
            if getattr(self.rt, "tok", None) is not None:
                try:
                    txt = self.rt.tok.decode(toks_ev.tolist(), skip_special_tokens=True)
                except Exception:
                    txt = None
            self.halo.ingest_evicted_ex(k_ev, v_ev, h_ev, toks_ev, start_pos=start_pos, utf8_text=txt)
            self._ring_pos[run] = -1

    @torch.no_grad()
    def prefill_tokens(self, token_ids: list[int], out_logits: torch.Tensor) -> torch.Tensor:
        """Stream arbitrarily long `token_ids` into strict O(1) GPU Working Desk + Host Pyramid."""
        idx = 0
        total = len(token_ids)
        stream = torch.cuda.current_stream(self.rt.dev).cuda_stream
        wb = self.desk.window_base
        ws = self.desk.window_size
        sl = self.desk.sink_len

        while idx < total:
            p0 = self.cur_pos
            rem = total - idx
            if p0 < sl:
                m = min(rem, sl - p0, self.rt.max_prefill_chunk)
                sub_ids = token_ids[idx : idx + m]
                emb = torch.empty((m, self.hidden_size), device=self.rt.dev, dtype=torch.bfloat16)
                self.rt.fetch_embed_async(sub_ids, emb)
                pos_ids = torch.arange(p0, p0 + m, device=self.rt.dev, dtype=torch.int32)
                kv_slots = pos_ids
                self.desk.slot_log_mult[p0 : p0 + m] = 0.0
                self.rt.lib.krt_engine_forward_batch_v3(
                    self.rt._engine_handle, emb.data_ptr(), m,
                    self.desk.kv.block_table.data_ptr(), pos_ids.data_ptr(), kv_slots.data_ptr(), 0,
                    p0, p0, p0 + m, wb, ws, -1, out_logits.data_ptr(), 1, stream,
                )
                h_chunk = self._read_dev_bf16_as_f32(self._tap_h_ptr.value, (m, self.hidden_size))
                q_chunk = self._read_dev_f32(self._tap_q_ptr.value, (m, self.n_kv_heads, self.head_dim))
                self.last_tap_hidden_f32 = h_chunk.mean(axis=0)
                self.last_tap_query_q_f32 = q_chunk[-1]
            else:
                r0 = (p0 - sl) % ws
                m = min(rem, self.rt.max_prefill_chunk, ws)
                ring_indices = [(r0 + i) % ws for i in range(m)]
                # Evict occupied slots BEFORE overwriting!
                self._evict_ring_indices(ring_indices)

                sub_ids = token_ids[idx : idx + m]
                emb = torch.empty((m, self.hidden_size), device=self.rt.dev, dtype=torch.bfloat16)
                self.rt.fetch_embed_async(sub_ids, emb)
                pos_ids = torch.arange(p0, p0 + m, device=self.rt.dev, dtype=torch.int32)
                kv_slots_list = [wb + ri for ri in ring_indices]
                kv_slots = torch.tensor(kv_slots_list, device=self.rt.dev, dtype=torch.int32)
                self.desk.slot_log_mult[kv_slots] = 0.0
                self.desk.window_filled = min(ws, self.desk.window_filled + m)
                desk_len = wb + self.desk.window_filled

                self.rt.lib.krt_engine_forward_batch_v3(
                    self.rt._engine_handle, emb.data_ptr(), m,
                    self.desk.kv.block_table.data_ptr(), pos_ids.data_ptr(), kv_slots.data_ptr(), 0,
                    p0, p0, desk_len, wb, ws, r0, out_logits.data_ptr(), 1, stream,
                )
                h_chunk = self._read_dev_bf16_as_f32(self._tap_h_ptr.value, (m, self.hidden_size))
                q_chunk = self._read_dev_f32(self._tap_q_ptr.value, (m, self.n_kv_heads, self.head_dim))
                for i, ri in enumerate(ring_indices):
                    self._ring_tok_ids[ri] = int(sub_ids[i])
                    self._ring_pos[ri] = p0 + i
                    self._ring_hidden[ri] = h_chunk[i]
                self.last_tap_hidden_f32 = h_chunk.mean(axis=0)
                self.last_tap_query_q_f32 = q_chunk[-1]

            self.cur_pos += m
            self.desk.total_tokens_seen = self.cur_pos
            idx += m
        return out_logits

    @torch.no_grad()
    def route_and_inject_recall(
        self,
        query_tokens: list[int],
        *,
        query_text: str = "",
        commit_turn_state: bool = True,
    ) -> dict[str, Any]:
        """Run O(1) TBCR turn routing and inject selected recall blocks into Tier-0 Recall Bank."""
        m = self.halo.get_metrics()
        if m["committed_evicted_tokens"] <= 0:
            # INV-2: 0-bit short-context bypass when no eviction has occurred
            empty_kv = np.zeros((self.n_global_layers, self.n_kv_heads, 0, self.head_dim), dtype=np.float32)
            self.desk.inject_recall_from_halo(empty_kv, empty_kv, np.zeros((0,), dtype=np.float32))
            return {"regime": "CSR", "abstained": True, "n_blocks": 0, "recalled_slots": 0, "reason": "short_context"}

        qt = np.asarray(query_tokens[-256:], dtype=np.int32)
        route = self.halo.route_turn(
            qt,
            t0=self.cur_pos,
            query_text=query_text or None,
            query_hidden=self.last_tap_hidden_f32,
            query_q=self.last_tap_query_q_f32,
            commit_turn_state=commit_turn_state,
        )
        if not route["abstained"] and route["n_blocks"] > 0:
            k_rec, v_rec, log_m, n_got = self.halo.gather_blocks_all_layers(
                route["blocks"], t0=self.cur_pos, max_slots=self.desk.recall_slots
            )
            n_inj = self.desk.inject_recall_from_halo(k_rec, v_rec, log_m)
        else:
            empty_kv = np.zeros((self.n_global_layers, self.n_kv_heads, 0, self.head_dim), dtype=np.float32)
            n_inj = self.desk.inject_recall_from_halo(empty_kv, empty_kv, np.zeros((0,), dtype=np.float32))
        route["recalled_slots"] = int(n_inj)
        return route

    @torch.no_grad()
    def prepare_decode_step(self) -> tuple[int, int]:
        """Prepare ring slot (batch-evicting a 16-token page before overwrite) and update async GPU meta."""
        pos = self.cur_pos
        write_slot, evicted_slot = self.desk.allocate_write_slot(pos)
        if evicted_slot is not None:
            ri = write_slot - self.desk.window_base
            if self._ring_pos[ri] >= 0:
                # Batch-evict up to 16 consecutive ring slots once per page (16x fewer syncs!)
                page_end = min(self.desk.window_size, ri + 16)
                ev_ris = [r for r in range(ri, page_end) if self._ring_pos[r] >= 0]
                self._evict_ring_indices(ev_ris)
        self.desk.set_step_meta_async(pos, write_slot)
        return pos, write_slot

    def commit_decode_step(self, token_id: int, pos: int, write_slot: int) -> None:
        """Record newly decoded token metadata & 70%-depth hidden tap into the O(1) host ring."""
        if pos >= self.desk.sink_len:
            ri = write_slot - self.desk.window_base
            self._ring_tok_ids[ri] = int(token_id)
            self._ring_pos[ri] = pos
            h_1 = self._read_dev_bf16_as_f32(self._tap_h_ptr.value, (1, self.hidden_size))
            self._ring_hidden[ri] = h_1[0]
            self.desk.window_filled = min(self.desk.window_size, self.desk.window_filled + 1)
        self.cur_pos = pos + 1
        self.desk.total_tokens_seen = self.cur_pos

    def revoke(self, entity_utf8: str) -> dict[str, int]:
        n_core = self.halo.revoke(entity_utf8)
        n_lat = self.lattice.revoke(entity_utf8) if self.lattice is not None else 0
        return {"core_revoked_blocks": n_core, "lattice_revoked_crystals": n_lat}

    def get_metrics(self) -> dict[str, Any]:
        m = self.halo.get_metrics()
        m["desk_vram_bytes"] = self.desk.vram_bytes()
        m["desk_cap_slots"] = self.desk.desk_cap
        m["swa_ring_cap_slots"] = self.desk.swa_ring_cap
        m["cur_pos"] = self.cur_pos
        m["active_recall_slots"] = self.desk.active_recall_len
        m["gist_loaded"] = self.halo.gist_loaded
        m["gist_path"] = self.halo.gist_path
        m["v3_lattice_active"] = bool(self.lattice is not None and self.lattice.available)
        if self.lattice is not None and self.lattice.available:
            m["v3_lattice_host_bytes"] = self.lattice.memory_bytes()
        return m

    def close(self) -> None:
        if getattr(self, "halo", None) is not None:
            self.halo.close()


class KumikoRuntime:
    """
    Kumiko Runtime (`krt`) v3 — Single-GPU Hardware-Adaptive Pure C++/CUDA Inference Runtime.
    Defaults to pure standalone PCLQ (Option 1 Full O(T) Paged KV, zero Noesis-Halo dependency),
    while seamlessly supporting `PCLQ x Noesis-Halo` models (v2 & v3 Strict Total-O(1) memory)
    via automatic bundle detection or explicit `memory_mode="noesis_halo_v2"|"noesis_halo_v3"`.
    """

    def __init__(
        self,
        model_dir: Path,
        base_bf16_dir: Path,
        dev: torch.device,
        use_cuda_graph: bool = True,
        cache_rt_to_disk: bool = True,
        tables_dir: Path | str | None = None,
        kv_dtype: str = "fp8",
        lm_head_dtype: str = "q4",
        lut_backend: str = "auto",
        enable_multisym_lut: bool | str = "auto",
        sparse_kv_topk_pages: int = 0,
        max_prefill_chunk: int = 1024,
        autotune: bool = True,
        fast_bp3e4: bool | None = None,
        weight_mode: str = "auto",
        memory_mode: str = "auto",
        noesis_halo_lib: Path | str | None = None,
        noesis_halo_gist_path: Path | str | None = None,
        noesis_halo_config: dict[str, Any] | None = None,
        enable_v3_lattice: bool | str = "auto",
        enable_tier4_index: bool = False,
        overlay_path: Path | str | None = None,
    ):
        t0 = time.time()
        self.model_dir = Path(model_dir)
        self.base_bf16_dir = Path(base_bf16_dir)
        self.dev = dev
        self.use_cuda_graph = bool(use_cuda_graph)
        self.kv_dtype = kv_dtype
        self.lm_head_dtype = lm_head_dtype
        self.enable_multisym_lut = enable_multisym_lut
        self.sparse_kv_topk_pages = int(sparse_kv_topk_pages)
        self.max_prefill_chunk = int(max_prefill_chunk)
        wm_env = os.environ.get("KRT_WEIGHT_MODE", "").strip().lower()
        wm = wm_env if wm_env else str(weight_mode or "auto").strip().lower()
        if wm == "auto":
            if fast_bp3e4 is False or os.environ.get("KRT_DISABLE_BP3E4", "0") == "1":
                wm = "g2"
            else:
                wm = "auto"
        if wm not in ("auto", "np4p1", "zp4", "bp3e4", "g2"):
            raise ValueError(f"Unsupported weight_mode={wm!r}; use auto|np4p1|zp4|bp3e4|g2")
        self.weight_mode = wm
        self.fast_np4p1 = wm in ("auto", "np4p1")
        self.fast_zp4 = wm in ("auto", "zp4")
        self.fast_bp3e4 = wm == "bp3e4"
        self.noesis_halo_lib = noesis_halo_lib
        self.noesis_halo_config = dict(noesis_halo_config or {})
        self.enable_v3_lattice = enable_v3_lattice
        self.enable_tier4_index = bool(enable_tier4_index)

        # Auto-detect whether this is a standalone PCLQ model or a PCLQ x Noesis-Halo bundle
        self.halo_bundle: NoesisHaloBundleInfo | None = detect_noesis_halo_bundle(self.model_dir, self.base_bf16_dir)
        mm = str(memory_mode or "auto").lower()
        if mm == "full":
            self.memory_mode = "full"
            self.halo_version: str | None = None
        elif mm == "auto":
            if self.halo_bundle is not None:
                self.halo_version = self.halo_bundle.version
                self.memory_mode = f"noesis_halo_{self.halo_version}"
            else:
                self.memory_mode = "full"
                self.halo_version = None
        elif mm in ("noesis_halo", "noesis_halo_v2", "noesis_halo_v3", "halo", "halo_v2", "halo_v3"):
            if mm in ("noesis_halo", "halo"):
                self.halo_version = self.halo_bundle.version if self.halo_bundle is not None else "v3"
            elif mm.endswith("v2"):
                self.halo_version = "v2"
            else:
                self.halo_version = "v3"
            self.memory_mode = f"noesis_halo_{self.halo_version}"
        else:
            raise ValueError(f"Unsupported memory_mode={memory_mode!r}; use auto|full|noesis_halo|noesis_halo_v2|noesis_halo_v3")

        self.noesis_halo_gist_path: Path | None = (
            Path(noesis_halo_gist_path)
            if noesis_halo_gist_path is not None
            else (self.halo_bundle.gist_safetensors_path if self.halo_bundle is not None else None)
        )

        self.cfg = MuseGlimmerConfig.from_pretrained(str(base_bf16_dir))
        self.text_cfg = self.cfg.text_config
        self.tok = AutoTokenizer.from_pretrained(str(base_bf16_dir), trust_remote_code=False)
        self.eos_ids = {200001, 200008}
        self.sliding_window = int(self.text_cfg.sliding_window)
        self.global_layer_indices = [
            li for li in range(int(self.text_cfg.num_hidden_layers))
            if self.text_cfg.layer_types[li] != "sliding_attention"
        ]
        if not self.global_layer_indices:
            self.global_layer_indices = list(range(int(self.text_cfg.num_hidden_layers)))
        self.tap_layer_idx = min(
            int(self.text_cfg.num_hidden_layers) - 1,
            max(0, int(round(0.70 * (int(self.text_cfg.num_hidden_layers) - 1)))),
        )
        self.last_global_layer_idx = self.global_layer_indices[-1]

        self.lib = load_krt_cuda_lib()
        self.profile = probe_device_profile(dev.index or 0)
        self.const_pool = PclqPolarConstPool(dev)

        l00_path = self.model_dir / "layers" / "L00.pt"
        assert l00_path.is_file(), f"Missing PCLQ layer checkpoint: {l00_path}"
        l00_peek = torch.load(l00_path, map_location="cpu", weights_only=False)
        self.rate = float(l00_peek.get("rate", 4.0))
        need_bf16 = self.rate >= 5.5
        del l00_peek

        # Rate-aware auto mode selection: ZP4 for <=2.5b, NP4P1 for 3.0..4.5b (compact 4.38b),
        # and native compact MODE_A_G2 for >=5.0b (avoids 5.0b NP4P1 escape bloat and sets accurate CPS on 6.0/8.0b).
        if self.weight_mode == "auto":
            self.fast_zp4 = self.rate <= 2.5
            self.fast_np4p1 = 2.5 < self.rate <= 4.5

        # Resolve LUT backend (explicit or probed/cached autotune; version-tagged for v5 kernels)
        self._tune_key = f"rate_{self.rate:.2f}_{self.weight_mode}_v5"
        default_cps = (
            24 if (self.fast_zp4 or self.fast_np4p1 or self.fast_bp3e4)
            else int(self.profile["m1_ctas_per_sm"])
        )
        if lut_backend in LUT_NAME_TO_ID:
            self.lut_mode = LUT_NAME_TO_ID[lut_backend]
            self.ctas_per_sm = default_cps
        else:
            cached = load_cached_tuning(self.profile, self._tune_key)
            if cached is not None:
                self.lut_mode = int(cached["lut_mode"])
                self.ctas_per_sm = int(cached["ctas_per_sm"])
            else:
                self.lut_mode = int(self.profile["default_lut_backend"])
                self.ctas_per_sm = default_cps

        max_proj_elems = self.text_cfg.intermediate_size * self.text_cfg.hidden_size
        self.scratch = PclqSharedScratch(
            max_k=self.text_cfg.intermediate_size,
            max_proj_elems=max_proj_elems,
            vocab_size=self.text_cfg.vocab_size,
            hidden_size=self.text_cfg.hidden_size,
            dev=dev,
            max_direct_b=64,
            need_bf16_unpack=need_bf16,
        )

        # Optional continuous scale/polish overlay
        overlay = None
        overlay_tag = None
        if overlay_path is not None:
            ov_p = Path(overlay_path)
            if not ov_p.is_file():
                raise FileNotFoundError(f"Requested overlay_path not found: {ov_p}")
            overlay = torch.load(ov_p, map_location="cpu", weights_only=False)
            overlay_tag = ov_p.stem
        else:
            ov_p = self.model_dir / "scale_overlay.pt"
            if ov_p.is_file():
                overlay = torch.load(ov_p, map_location="cpu", weights_only=False)
                overlay_tag = "overlay"
        self.has_scale_overlay = overlay is not None
        self.overlay_tag = overlay_tag

        loader = ShardWeightLoader(base_bf16_dir)
        embed_cpu = loader.get_tensor("model.language_model.embed_tokens.weight").to(torch.bfloat16).contiguous()
        if self.profile["vram_tier"] == 0:
            self.embed_w = embed_cpu.to(dev)
            self.embed_on_gpu = True
        else:
            self.embed_w = embed_cpu.pin_memory()
            self.embed_on_gpu = False
        self.embed_w_cpu = self.embed_w  # compatibility alias
        self.h2d_stream = torch.cuda.Stream(device=dev)

        fn_pt = self.model_dir / "final_norm.pt"
        if overlay is not None and "final_norm" in overlay:
            fn_w = overlay["final_norm"]
        elif fn_pt.is_file():
            fn_w = torch.load(fn_pt, map_location="cpu", weights_only=False)["model.language_model.norm.weight"]
        else:
            fn_w = loader.get_tensor("model.language_model.norm.weight")
        self.final_norm_w = fn_w.to(dev, torch.bfloat16).contiguous()

        lm_cpu = loader.get_tensor("lm_head.weight")
        self.lm_head = PclqQuantLMHead(lm_cpu, self.lib, self.scratch, dev, self.text_cfg, lm_head_dtype=self.lm_head_dtype)
        del lm_cpu
        loader.close()

        rt_cache_dir = self.model_dir / (f"rt_cache_{self.overlay_tag}" if self.has_scale_overlay else "rt_cache")
        if cache_rt_to_disk:
            rt_cache_dir.mkdir(parents=True, exist_ok=True)

        # Load all layers' PCLQ projections & norms directly on GPU (zero PyTorch DecoderLayer wrapper overhead!)
        self.layer_projs: list[list[PclqLinear]] = []
        self.layer_norms: list[dict[str, torch.Tensor]] = []
        for li in range(self.text_cfg.num_hidden_layers):
            rt_file = rt_cache_dir / f"L{li:02d}.pclq_rt"
            if cache_rt_to_disk and rt_file.is_file():
                rt_layer = torch.load(rt_file, map_location="cpu", weights_only=False)
            else:
                ld_layer = torch.load(self.model_dir / "layers" / f"L{li:02d}.pt", map_location="cpu", weights_only=False)
                ov_layers = overlay.get("layers") if overlay is not None else None
                if isinstance(ov_layers, (list, tuple)):
                    ly_ov = ov_layers[li] if li < len(ov_layers) else None
                elif isinstance(ov_layers, dict):
                    ly_ov = ov_layers.get(li, ov_layers.get(str(li)))
                else:
                    ly_ov = None
                rt_projs = {
                    k: transcode_proj_to_pclq_rt(
                        pd, verify=False,
                        proj_overlay=(ly_ov["projs"].get(k) if ly_ov is not None else None),
                        tables_dir=tables_dir,
                        fallback_dirs=(self.model_dir, self.model_dir / "tables"),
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

            norms_gpu = {nk: nv.to(dev, torch.bfloat16).contiguous() for nk, nv in rt_layer["norms"].items()}
            projs_li = []
            for blk, pn in MUSE_PROJ_SPECS:
                rp = rt_layer["projs"][f"{blk}.{pn}"]
                rm_in = int(rp["rt_mode"])
                if self.weight_mode == "zp4" and int(rp["b_raw"]) == 0 and rm_in in (MODE_A_G2, MODE_A_G3, MODE_B_DUALPS):
                    rp = repack_pclq_rt_to_zp4(rp, verify=False)
                elif self.fast_zp4 and rm_in == MODE_B_DUALPS and int(rp["b_raw"]) == 0 and self.profile["vram_tier"] <= 1:
                    rp = repack_pclq_rt_to_zp4(rp, verify=False)
                elif self.fast_np4p1 and rm_in == MODE_A_G2 and int(rp["b_raw"]) == 0:
                    self.const_pool.get_fast_ps_tbl(rp)
                    rp = repack_pclq_rt_g2_to_np4p1(rp, verify=False)
                elif self.fast_bp3e4 and rm_in == MODE_A_G2 and int(rp["b_raw"]) == 0:
                    rp = repack_pclq_rt_g2_to_bp3e4(rp, verify=False)
                projs_li.append(
                    PclqLinear(
                        rp, self.lib, self.scratch, self.const_pool, dev,
                        lut_mode=self.lut_mode, enable_multisym_lut=self.enable_multisym_lut,
                        num_sms=self.profile["num_sms"], ctas_per_sm=self.ctas_per_sm,
                    )
                )
            self.layer_norms.append(norms_gpu)
            self.layer_projs.append(projs_li)
            del rt_layer

        # Optional 20-ms first-run micro-autotuner for LUT backend / occupancy on unseen GPUs
        if autotune and lut_backend == "auto" and load_cached_tuning(self.profile, self._tune_key) is None:
            self._run_micro_autotuner()

        # Release duplicate Python-side scratch (~210 MiB) before creating the C++ Layer Engine
        # so 16 GB GPUs keep comfortable WDDM headroom (re-allocates lazily if PclqLinear is invoked directly).
        self.scratch.release_unused()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # Build Pure C++/CUDA Layer Engine handle
        self._engine_handle: int | None = None
        self._build_cpp_engine()

        self._spec_graphs: dict[tuple[int, int, int, int], torch.cuda.CUDAGraph] = {}
        self._kv_bind_gen: int = 0
        self._bound_kv_sig: tuple[int, ...] | None = None
        self._spec_emb_buf: torch.Tensor | None = None
        self._spec_emb_host: torch.Tensor | None = None
        self._spec_meta_gpu: torch.Tensor | None = None
        self._spec_meta_ring: torch.Tensor | None = None
        self._spec_meta_ring_idx: int = 0
        self._spec_pos_gpu: torch.Tensor | None = None
        self._spec_prefix_gpu: torch.Tensor | None = None
        self._spec_mask_gpu: torch.Tensor | None = None
        self._spec_toks_gpu: torch.Tensor | None = None
        self._spec_acc_nodes_gpu: torch.Tensor | None = None
        self._spec_acc_ring: torch.Tensor | None = None
        self._spec_acc_ring_idx: int = 0

        gc.collect()
        torch.cuda.empty_cache()
        self.load_s = round(time.time() - t0, 2)
        self.vram_gb = round(torch.cuda.memory_allocated(dev) / (1024**3), 3)
        p0_mode = self.layer_projs[0][0].rt_mode if self.layer_projs else -1
        mode_tag = (
            "zp4" if p0_mode == MODE_E_ZP4
            else ("np4p1" if p0_mode == MODE_D_NP4P1
                  else ("bp3e4" if p0_mode == MODE_C_BP3E4 else LUT_ID_TO_NAME.get(self.lut_mode, self.lut_mode)))
        )
        print(
            f"[krt v5] Loaded {self.model_dir.name} ({self.rate:.2f}b) on {self.profile['gpu_name']} "
            f"(sm_{self.profile['cc']}, {self.profile['num_sms']} SMs, L2={self.profile['l2_bytes']//(1024**2)} MiB) "
            f"in {self.load_s:.1f}s | VRAM={self.vram_gb:.2f} GB | mem={self.memory_mode} kv={self.kv_dtype} "
            f"lm={self.lm_head_dtype} mode={mode_tag} cps={self.ctas_per_sm} pf_chunk={self.max_prefill_chunk} "
            f"multisym={self.enable_multisym_lut}",
            flush=True,
        )

    def _run_micro_autotuner(self) -> None:
        """Fast 20-ms LUT backend & occupancy sweep cached per GPU in ~/.cache/kumiko_runtime/."""
        probe_proj = self.layer_projs[0][5]  # mlp.gate_proj
        x_probe = torch.randn((1, probe_proj.in_features), device=self.dev, dtype=torch.bfloat16)
        best_us = 1e18
        best_cfg = (self.lut_mode, self.ctas_per_sm)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        if probe_proj.rt_mode in (MODE_C_BP3E4, MODE_D_NP4P1, MODE_E_ZP4):
            sweep = [(4, cps) for cps in (16, 20, 24, 28, 32)]
        else:
            sweep = [(lm, cps) for lm in (0, 2, 3, 4, 5, 6) for cps in ((2, 3, 4) if lm < 4 else (8, 12, 16))]
        for lm, cps in sweep:
            probe_proj.lut_mode = lm
            probe_proj.ctas_per_sm = cps
            for _ in range(3):
                _ = probe_proj(x_probe)
            torch.cuda.synchronize(self.dev)
            ev0.record()
            for _ in range(8):
                _ = probe_proj(x_probe)
            ev1.record()
            ev1.synchronize()
            us = ev0.elapsed_time(ev1) * 1000.0 / 8.0
            if us < best_us:
                best_us = us
                best_cfg = (lm, cps)
        self.lut_mode, self.ctas_per_sm = best_cfg
        for lp in self.layer_projs:
            for p in lp:
                p.lut_mode = self.lut_mode
                p.ctas_per_sm = self.ctas_per_sm
        save_cached_tuning(
            self.profile, self._tune_key,
            {"lut_mode": self.lut_mode, "ctas_per_sm": self.ctas_per_sm, "probe_us": round(best_us, 2)},
        )

    def _build_cpp_engine(self) -> None:
        tc = self.text_cfg
        ecfg = KrtEngineConfigC(
            n_layers=int(tc.num_hidden_layers),
            hidden_size=int(tc.hidden_size),
            intermediate_size=int(tc.intermediate_size),
            n_q_heads=int(tc.num_attention_heads),
            n_kv_heads=int(tc.num_key_value_heads),
            head_dim=int(tc.head_dim),
            vocab_size=int(tc.vocab_size),
            max_batch_direct=64,
            kv_n_splits=32 if self.profile["num_sms"] >= 60 else (16 if self.profile["num_sms"] >= 32 else 8),
            lut_mode=int(self.lut_mode),
            ctas_per_sm=int(self.ctas_per_sm),
            sparse_topk_pages=int(self.sparse_kv_topk_pages),
            sparse_sink_pages=2,
            sparse_recent_pages=64,
            rms_norm_eps=float(tc.rms_norm_eps),
            post_norm_eps=float(getattr(tc, "post_norm_eps", tc.rms_norm_eps)),
            norm_w_offset=1.0,  # MuseGlimmerTextCenteredRMSNorm uses (1 + weight)
            final_norm_w_offset=0.0,
            qk_scale_factor=float(getattr(tc, "qk_scale_factor", 1.0)),
            attn_scale=1.0 / math.sqrt(float(tc.head_dim)),
            has_embed_norm=1,
        )
        self._engine_handle = self.lib.krt_engine_create(ctypes.byref(ecfg), int(self.max_prefill_chunk))
        assert self._engine_handle, "krt_engine_create failed"
        lm_desc = self.lm_head.to_c_desc()
        rc = self.lib.krt_engine_set_final_and_lmhead(self._engine_handle, self.final_norm_w.data_ptr(), ctypes.byref(lm_desc))
        assert rc == 0
        if hasattr(self.lib, "krt_engine_set_ps_fast_table"):
            for (_, blk_k, _), tbl_gpu in self.const_pool._fast_ps.items():
                rc_ps = self.lib.krt_engine_set_ps_fast_table(self._engine_handle, int(blk_k), tbl_gpu.data_ptr())
                assert rc_ps == 0

    @staticmethod
    def _kv_cache_signature(kv_cache: PagedKvCache) -> tuple[int, ...]:
        """Lightweight raw-pointer fingerprint of a `PagedKvCache` (holds no strong tensor refs)."""
        sig: list[int] = [kv_cache.block_table.data_ptr(), kv_cache.max_pages, kv_cache.kv_dtype_id]
        for kp, vp in zip(kv_cache.k_pools, kv_cache.v_pools):
            sig.append(kp.data_ptr())
            sig.append(vp.data_ptr())
        for ks, vs in zip(kv_cache.k_scales, kv_cache.v_scales):
            sig.append(ks.data_ptr() if ks is not None else 0)
            sig.append(vs.data_ptr() if vs is not None else 0)
        return tuple(sig)

    def _invalidate_spec_graphs(self) -> None:
        """Drop captured speculative CUDA Graphs whenever KV pool bindings change."""
        if getattr(self, "_spec_graphs", None):
            self._spec_graphs.clear()
        self._kv_bind_gen = int(getattr(self, "_kv_bind_gen", 0)) + 1

    def bind_kv_cache(self, kv_cache: PagedKvCache) -> None:
        """Bind a `PagedKvCache` and all layer weight descriptors onto the C++ Layer Engine."""
        self._invalidate_spec_graphs()
        tc = self.text_cfg
        for li in range(tc.num_hidden_layers):
            ld = KrtLayerDescC()
            for pi in range(8):
                ld.projs[pi] = self.layer_projs[li][pi].to_c_desc()
            nm = self.layer_norms[li]
            ld.input_ln_w = nm["input_layernorm"].data_ptr()
            ld.post_attn_ln_w = nm["post_attention_layernorm"].data_ptr()
            ld.pre_ffn_ln_w = nm["pre_feedforward_layernorm"].data_ptr()
            ld.post_ffn_ln_w = nm["post_feedforward_layernorm"].data_ptr()
            ld.kv = kv_cache.make_layer_desc(li)
            rope_t = tc.layer_rope_theta[li]
            ld.rope_theta = float(rope_t) if rope_t else 0.0
            ld.sliding_window = self.sliding_window if tc.layer_types[li] == "sliding_attention" else 0
            ld.has_attn_gate = 1
            ld.has_qk_norm = 1
            rc = self.lib.krt_engine_set_layer(self._engine_handle, li, ctypes.byref(ld))
            assert rc == 0, f"krt_engine_set_layer({li}) failed rc={rc}"
            if hasattr(self.lib, "krt_engine_set_layer_v3_meta"):
                self.lib.krt_engine_set_layer_v3_meta(self._engine_handle, li, 0, -1)
        if hasattr(self.lib, "krt_engine_set_swa_ring_cap"):
            self.lib.krt_engine_set_swa_ring_cap(self._engine_handle, 0)
        if hasattr(self.lib, "krt_engine_set_v3_taps"):
            self.lib.krt_engine_set_v3_taps(self._engine_handle, -1, -1)
        self._bound_kv_sig = self._kv_cache_signature(kv_cache)

        # Pin active scratch / first KV layer in Persisting L2 when supported (capped at 50% L2, Normal missProp)
        if self.profile["max_persisting_l2"] > 0:
            stream = torch.cuda.current_stream(self.dev).cuda_stream
            configure_persisting_l2(
                stream, kv_cache.k_pools[0].data_ptr(),
                min(kv_cache.vram_bytes(), self.profile["max_persisting_l2"] // 2), 1.0,
            )

    def bind_halo_desk(self, desk: HaloWorkingDeskKvCache) -> None:
        """Bind a Strict O(1) `HaloWorkingDeskKvCache` (Global Halo + SWA Ring) onto the C++ Layer Engine."""
        self._invalidate_spec_graphs()
        self._bound_kv_sig = None
        tc = self.text_cfg
        for li in range(tc.num_hidden_layers):
            ld = KrtLayerDescC()
            for pi in range(8):
                ld.projs[pi] = self.layer_projs[li][pi].to_c_desc()
            nm = self.layer_norms[li]
            ld.input_ln_w = nm["input_layernorm"].data_ptr()
            ld.post_attn_ln_w = nm["post_attention_layernorm"].data_ptr()
            ld.pre_ffn_ln_w = nm["pre_feedforward_layernorm"].data_ptr()
            ld.post_ffn_ln_w = nm["post_feedforward_layernorm"].data_ptr()
            ld.kv = desk.make_layer_desc(li)
            rope_t = tc.layer_rope_theta[li]
            ld.rope_theta = float(rope_t) if rope_t else 0.0
            is_swa = tc.layer_types[li] == "sliding_attention"
            ld.sliding_window = self.sliding_window if is_swa else 0
            ld.has_attn_gate = 1
            ld.has_qk_norm = 1
            rc = self.lib.krt_engine_set_layer(self._engine_handle, li, ctypes.byref(ld))
            assert rc == 0, f"krt_engine_set_layer({li}) failed rc={rc}"
            kv_mode = 2 if is_swa else 1  # 1=NOESIS_HALO_O1, 2=SWA_RING_O1
            rc_m = self.lib.krt_engine_set_layer_v3_meta(self._engine_handle, li, kv_mode, -1)
            assert rc_m == 0, f"krt_engine_set_layer_v3_meta({li}) failed rc={rc_m}"
        rc_s = self.lib.krt_engine_set_swa_ring_cap(self._engine_handle, int(desk.swa_ring_cap))
        assert rc_s == 0
        rc_t = self.lib.krt_engine_set_v3_taps(self._engine_handle, self.tap_layer_idx, self.last_global_layer_idx)
        assert rc_t == 0

    def create_halo_session(
        self,
        *,
        halo_version: str | None = None,
        window_size: int | None = None,
        sink_size: int | None = None,
        recall_slots: int | None = None,
        config_overrides: dict[str, Any] | None = None,
    ) -> HaloSession:
        """Instantiate an optional Noesis-Halo v2/v3 Strict Total-O(1) session on this runtime."""
        b_cfg = dict(self.halo_bundle.strict_o1_config) if self.halo_bundle is not None else {}
        merged = {**b_cfg, **self.noesis_halo_config, **(config_overrides or {})}
        ver = halo_version or self.halo_version or (self.halo_bundle.version if self.halo_bundle else "v3")
        w_sz = int(window_size if window_size is not None else merged.get("window_size", 1024))
        s_sz = int(sink_size if sink_size is not None else merged.get("sink_size", 4))
        sp_sz = int(merged.get("system_prefix_slots", 0))
        r_sz = int(recall_slots if recall_slots is not None else merged.get("recall_slots", 512))
        ep_cfg = self.halo_bundle.epistemic_lattice_config if self.halo_bundle is not None else None
        return HaloSession(
            self,
            halo_version=ver,
            window_size=w_sz,
            sink_size=s_sz,
            system_prefix_slots=sp_sz,
            recall_slots=r_sz,
            config_overrides=merged,
            lib_path=self.noesis_halo_lib,
            gist_safetensors_path=self.noesis_halo_gist_path,
            enable_v3_lattice=self.enable_v3_lattice,
            epistemic_lattice_config=ep_cfg,
            enable_tier4_index=self.enable_tier4_index,
        )

    def estimate_kv_cache_bytes(self, max_seq: int) -> int:
        return PagedKvCache.estimate_vram_bytes(
            n_layers=self.text_cfg.num_hidden_layers,
            n_kv_heads=self.text_cfg.num_key_value_heads,
            max_seq=max_seq,
            head_dim=self.text_cfg.head_dim,
            kv_dtype=self.kv_dtype,
            enable_sparse_meta=(self.sparse_kv_topk_pages > 0),
        )

    def recommended_max_seq(
        self,
        cap_max_seq: int = 32768,
        headroom_mb: int | None = None,
        min_seq: int = 128,
    ) -> tuple[int, int, int]:
        """
        Estimate the largest page-aligned `max_seq` (<= `cap_max_seq`) that fits in currently
        available GPU VRAM without triggering OS shared-memory spillover (e.g. Windows WDDM stalls).
        Returns `(safe_max_seq, avail_for_kv_bytes, free_vram_bytes)`.
        """
        if headroom_mb is None:
            # On Windows WDDM, cuMemGetInfo already subtracts the OS/display budget;
            # reserve 256 MiB for CUDA-Graph capture, logits, prefill scratch, and allocator
            # fragmentation (512 MiB on Linux) to avoid WDDM shared-memory spillover stalls.
            headroom_mb = 256 if sys.platform == "win32" else 512
        cached_free_b = max(0, int(torch.cuda.memory_reserved(self.dev)) - int(torch.cuda.memory_allocated(self.dev)))
        if cached_free_b >= 64 * 1024 * 1024:
            torch.cuda.empty_cache()
            cached_free_b = max(0, int(torch.cuda.memory_reserved(self.dev)) - int(torch.cuda.memory_allocated(self.dev)))
        free_b, _ = torch.cuda.mem_get_info(self.dev)
        # Only credit half of PyTorch's remaining reserved-but-unallocated cache, since fragmented
        # segments cannot always absorb 2 * n_layers new KV tensors without fresh OS allocs.
        effective_free_b = int(free_b) + (cached_free_b // 2)
        budget_b = max(0, effective_free_b - int(headroom_mb) * 1024 * 1024)
        safe_seq = PagedKvCache.max_seq_for_vram_budget(
            budget_bytes=budget_b,
            n_layers=self.text_cfg.num_hidden_layers,
            n_kv_heads=self.text_cfg.num_key_value_heads,
            head_dim=self.text_cfg.head_dim,
            kv_dtype=self.kv_dtype,
            enable_sparse_meta=(self.sparse_kv_topk_pages > 0),
            min_seq=min_seq,
        )
        if cap_max_seq > 0:
            safe_seq = min(int(cap_max_seq), safe_seq)
        return safe_seq, budget_b, effective_free_b

    def create_kv_cache(self, max_seq: int = 0, *, auto_clamp: bool = False, min_seq: int = 128) -> PagedKvCache:
        """
        Allocate a `PagedKvCache`. Pass `max_seq <= 0` to auto-size up to 32768 within available
        GPU VRAM headroom. Explicit `max_seq > 0` values that exceed safe headroom emit a warning
        (or clamp when `auto_clamp=True`) to help avoid Windows WDDM shared-memory spillover stalls.
        """
        req_seq = int(max_seq)
        min_seq_aligned = max(128, ((int(min_seq) + 15) // 16) * 16)
        if self.dev.type == "cuda":
            if req_seq <= 0:
                safe_seq, budget_b, free_b = self.recommended_max_seq(
                    cap_max_seq=max(32768, min_seq_aligned),
                    min_seq=min_seq_aligned,
                )
                need_b = self.estimate_kv_cache_bytes(safe_seq)
                if need_b > budget_b:
                    print(
                        f"[krt WARN] Auto-sized --max-seq={safe_seq} ({need_b / (1024**2):.0f} MiB KV) exceeds "
                        f"safe VRAM headroom ({budget_b / (1024**2):.0f} MiB of {free_b / (1024**2):.0f} MiB free); "
                        f"consider --kv-dtype q4 or --weight-mode g2 to prevent WDDM/shared-memory spillover.",
                        flush=True,
                    )
                elif safe_seq < 32768:
                    print(
                        f"[krt INFO] Auto-sized --max-seq={safe_seq} for kv={self.kv_dtype} "
                        f"(free VRAM={free_b / (1024**2):.0f} MiB, safe KV budget={budget_b / (1024**2):.0f} MiB).",
                        flush=True,
                    )
                req_seq = safe_seq
            else:
                need_b = self.estimate_kv_cache_bytes(req_seq)
                safe_seq, budget_b, free_b = self.recommended_max_seq(cap_max_seq=req_seq, min_seq=min_seq_aligned)
                if need_b > budget_b:
                    if auto_clamp:
                        print(
                            f"[krt WARN] Requested max_seq={req_seq} ({need_b / (1024**2):.0f} MiB KV) exceeds "
                            f"safe VRAM headroom ({budget_b / (1024**2):.0f} MiB of {free_b / (1024**2):.0f} MiB free); "
                            f"clamping max_seq -> {safe_seq} to prevent WDDM/shared-memory spillover.",
                            flush=True,
                        )
                        req_seq = safe_seq
                    else:
                        print(
                            f"[krt WARN] Requested max_seq={req_seq} requires {need_b / (1024**2):.0f} MiB KV, "
                            f"exceeding safe VRAM headroom ({budget_b / (1024**2):.0f} MiB of {free_b / (1024**2):.0f} MiB free). "
                            f"This may trigger Windows WDDM shared-memory spillover / severe stalls; "
                            f"consider --max-seq {safe_seq}, --kv-dtype q4, or --weight-mode g2.",
                            flush=True,
                        )
        elif req_seq <= 0:
            req_seq = max(4096, min_seq_aligned)

        return PagedKvCache(
            n_layers=self.text_cfg.num_hidden_layers,
            n_kv_heads=self.text_cfg.num_key_value_heads,
            max_seq=req_seq,
            head_dim=self.text_cfg.head_dim,
            dev=self.dev,
            kv_dtype=self.kv_dtype,
            enable_sparse_meta=(self.sparse_kv_topk_pages > 0),
        )

    def fetch_embed_async(self, token_ids: list[int] | torch.Tensor, dst: torch.Tensor) -> None:
        if isinstance(token_ids, int):
            if self.embed_on_gpu:
                dst.copy_(self.embed_w[token_ids].view_as(dst))
            else:
                dst.copy_(self.embed_w[token_ids].view_as(dst), non_blocking=True)
        else:
            ids_t = token_ids if isinstance(token_ids, torch.Tensor) else torch.tensor(token_ids, dtype=torch.long)
            if self.embed_on_gpu:
                dst.copy_(F.embedding(ids_t.to(self.dev), self.embed_w).view_as(dst))
            else:
                dst.copy_(F.embedding(ids_t, self.embed_w).view_as(dst), non_blocking=True)

    @torch.no_grad()
    def prefill_chunk(
        self, chunk_ids: list[int], start_pos: int, kv_cache: PagedKvCache, out_logits: torch.Tensor
    ) -> torch.Tensor:
        m = len(chunk_ids)
        if start_pos + m > kv_cache.max_seq:
            raise ValueError(
                f"prefill_chunk range [{start_pos}, {start_pos + m}) exceeds kv_cache.max_seq={kv_cache.max_seq}; "
                f"increase --max-seq (or pass --max-seq 0 for auto-sizing)."
            )
        emb = torch.empty((m, self.text_cfg.hidden_size), device=self.dev, dtype=torch.bfloat16)
        self.fetch_embed_async(chunk_ids, emb)
        pos_ids = torch.arange(start_pos, start_pos + m, device=self.dev, dtype=torch.int32)
        stream = torch.cuda.current_stream(self.dev).cuda_stream
        self.lib.krt_engine_forward_batch(
            self._engine_handle, emb.data_ptr(), m,
            kv_cache.block_table.data_ptr(), pos_ids.data_ptr(), 0, 0,
            start_pos, start_pos, out_logits.data_ptr(), 1, stream,
        )
        kv_cache.seen_len = start_pos + m
        return out_logits

    def _ensure_spec_buffers(self) -> None:
        if self._spec_emb_buf is None:
            self._spec_emb_buf = torch.zeros((16, self.text_cfg.hidden_size), device=self.dev, dtype=torch.bfloat16)
            if not self.embed_on_gpu:
                self._spec_emb_host = torch.zeros((8, 16, self.text_cfg.hidden_size), dtype=torch.bfloat16).pin_memory()
            # Contiguous 33-int GPU buffer + 32-slot pinned host ring: [prefix_len, pos_0..pos_15, mask_0..mask_15]
            self._spec_meta_gpu = torch.zeros((33,), device=self.dev, dtype=torch.int32)
            self._spec_meta_ring = torch.zeros((32, 33), dtype=torch.int32).pin_memory()
            self._spec_meta_ring_idx = 0
            self._spec_prefix_gpu = self._spec_meta_gpu[0:1]
            self._spec_pos_gpu = self._spec_meta_gpu[1:17]
            self._spec_mask_gpu = self._spec_meta_gpu[17:33]
            self._spec_toks_gpu = torch.zeros((16,), device=self.dev, dtype=torch.int32)
            self._spec_acc_nodes_gpu = torch.zeros((16,), device=self.dev, dtype=torch.int32)
            self._spec_acc_ring = torch.zeros((32, 16), dtype=torch.int32).pin_memory()
            self._spec_acc_ring_idx = 0

    @torch.no_grad()
    def verify_spec_tree_graph(
        self,
        tree: SpecDraftTree,
        cur_pos: int,
        kv_cache: PagedKvCache,
        out_logits_m: torch.Tensor,
        greedy: bool = True,
    ) -> tuple[list[int], int]:
        """
        CUDA-Graph-accelerated fused M=2..16 branching speculative tree verification (v5).
        Reuses the same per-M CUDA Graph as chain verify; compacts non-contiguous accepted
        KV slots in-place via `krt_engine_compact_kv_slots` only when an alternate branch wins!
        """
        m = len(tree.token_ids)
        assert 2 <= m <= 16 and hasattr(self.lib, "krt_engine_spec_step")
        kv_sig = self._kv_cache_signature(kv_cache)
        if getattr(self, "_bound_kv_sig", None) != kv_sig:
            self.bind_kv_cache(kv_cache)

        self._ensure_spec_buffers()
        assert self._spec_emb_buf is not None and self._spec_pos_gpu is not None
        assert self._spec_prefix_gpu is not None and self._spec_mask_gpu is not None and self._spec_toks_gpu is not None
        assert self._spec_meta_gpu is not None and self._spec_meta_ring is not None
        assert self._spec_acc_nodes_gpu is not None and self._spec_acc_ring is not None

        slot = self._spec_meta_ring_idx
        self._spec_meta_ring_idx = (slot + 1) & 31
        if self.embed_on_gpu:
            self.fetch_embed_async(tree.token_ids, self._spec_emb_buf[:m])
        else:
            assert self._spec_emb_host is not None
            emb_host_slot = self._spec_emb_host[slot & 7]
            for i, tid in enumerate(tree.token_ids):
                emb_host_slot[i].copy_(self.embed_w[tid])
            self._spec_emb_buf[:m].copy_(emb_host_slot[:m], non_blocking=True)

        meta_row = self._spec_meta_ring[slot]
        meta_row[0] = int(cur_pos)
        for i in range(m):
            meta_row[1 + i] = int(cur_pos) + int(tree.depths[i])
            meta_row[17 + i] = int(tree.tree_masks[i])
        self._spec_meta_gpu.copy_(meta_row, non_blocking=True)

        gkey = (self._kv_bind_gen, kv_cache.block_table.data_ptr(), out_logits_m.data_ptr(), m)
        if self.use_cuda_graph:
            if gkey not in self._spec_graphs:
                if len(self._spec_graphs) >= 16:
                    self._spec_graphs.clear()
                def _run_spec():
                    st = torch.cuda.current_stream(self.dev).cuda_stream
                    self.lib.krt_engine_spec_step(
                        self._engine_handle,
                        self._spec_emb_buf.data_ptr(),
                        m,
                        kv_cache.block_table.data_ptr(),
                        self._spec_pos_gpu.data_ptr(),
                        self._spec_prefix_gpu.data_ptr(),
                        self._spec_mask_gpu.data_ptr(),
                        out_logits_m.data_ptr(),
                        self._spec_toks_gpu.data_ptr(),
                        st,
                    )
                s = torch.cuda.Stream(device=self.dev)
                s.wait_stream(torch.cuda.current_stream(self.dev))
                with torch.cuda.stream(s):
                    _run_spec()
                torch.cuda.current_stream(self.dev).wait_stream(s)
                torch.cuda.synchronize(self.dev)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    _run_spec()
                torch.cuda.synchronize(self.dev)
                self._spec_graphs[gkey] = g
            else:
                self._spec_graphs[gkey].replay()
        else:
            st = torch.cuda.current_stream(self.dev).cuda_stream
            self.lib.krt_engine_spec_step(
                self._engine_handle,
                self._spec_emb_buf.data_ptr(),
                m,
                kv_cache.block_table.data_ptr(),
                self._spec_pos_gpu.data_ptr(),
                self._spec_prefix_gpu.data_ptr(),
                self._spec_mask_gpu.data_ptr(),
                out_logits_m.data_ptr(),
                self._spec_toks_gpu.data_ptr(),
                st,
            )

        preds = self._spec_toks_gpu[:m].tolist() if greedy else out_logits_m[:m].argmax(dim=-1).tolist()
        out_toks, acc_nodes, n_acc = verify_draft_tree_greedy_from_preds(preds, tree)
        if any(node != idx for idx, node in enumerate(acc_nodes)) and hasattr(self.lib, "krt_engine_compact_kv_slots"):
            n_a = len(acc_nodes)
            acc_slot = self._spec_acc_ring_idx
            self._spec_acc_ring_idx = (acc_slot + 1) & 31
            acc_row = self._spec_acc_ring[acc_slot]
            for i, nid in enumerate(acc_nodes):
                acc_row[i] = int(nid)
            self._spec_acc_nodes_gpu[:n_a].copy_(acc_row[:n_a], non_blocking=True)
            st = torch.cuda.current_stream(self.dev).cuda_stream
            self.lib.krt_engine_compact_kv_slots(
                self._engine_handle,
                kv_cache.block_table.data_ptr(),
                int(cur_pos),
                self._spec_acc_nodes_gpu.data_ptr(),
                int(n_a),
                st,
            )
        return out_toks, n_acc

    @torch.no_grad()
    def verify_spec_chain_graph(
        self,
        cur_tok: int,
        draft_ids: list[int],
        cur_pos: int,
        kv_cache: PagedKvCache,
        out_logits_m: torch.Tensor,
        greedy: bool = False,
    ) -> torch.Tensor | list[int]:
        """
        CUDA-Graph-accelerated fused M=2..16 speculative chain verification.
        Reads/decodes NP4P1 or ZP4 weights ONCE per forward pass and uses Split-KV Tree Attention.
        When `greedy=True`, returns the `M` GPU-argmax token IDs directly (64B H2D vs 9.6MB logits).
        """
        toks = [cur_tok] + list(draft_ids)
        m = len(toks)
        if not (2 <= m <= 16 and hasattr(self.lib, "krt_engine_spec_step")):
            lg = self.verify_spec_chain(cur_tok, draft_ids, cur_pos, kv_cache, out_logits_m)
            return lg.argmax(dim=-1).tolist() if greedy else lg

        # Ensure the C++ engine and graph cache match the exact bound KV pool pointers!
        kv_sig = self._kv_cache_signature(kv_cache)
        if getattr(self, "_bound_kv_sig", None) != kv_sig:
            self.bind_kv_cache(kv_cache)

        self._ensure_spec_buffers()
        assert self._spec_emb_buf is not None and self._spec_pos_gpu is not None
        assert self._spec_prefix_gpu is not None and self._spec_mask_gpu is not None and self._spec_toks_gpu is not None
        assert self._spec_meta_gpu is not None and self._spec_meta_ring is not None

        slot = self._spec_meta_ring_idx
        self._spec_meta_ring_idx = (slot + 1) & 31
        if self.embed_on_gpu:
            self.fetch_embed_async(toks, self._spec_emb_buf[:m])
        else:
            assert self._spec_emb_host is not None
            emb_host_slot = self._spec_emb_host[slot & 7]
            for i, tid in enumerate(toks):
                emb_host_slot[i].copy_(self.embed_w[tid])
            self._spec_emb_buf[:m].copy_(emb_host_slot[:m], non_blocking=True)

        meta_row = self._spec_meta_ring[slot]
        meta_row[0] = int(cur_pos)
        for i in range(m):
            meta_row[1 + i] = int(cur_pos) + i
            meta_row[17 + i] = (1 << (i + 1)) - 1
        self._spec_meta_gpu.copy_(meta_row, non_blocking=True)

        gkey = (self._kv_bind_gen, kv_cache.block_table.data_ptr(), out_logits_m.data_ptr(), m)
        if self.use_cuda_graph:
            if gkey not in self._spec_graphs:
                if len(self._spec_graphs) >= 16:
                    self._spec_graphs.clear()
                def _run_spec():
                    st = torch.cuda.current_stream(self.dev).cuda_stream
                    self.lib.krt_engine_spec_step(
                        self._engine_handle,
                        self._spec_emb_buf.data_ptr(),
                        m,
                        kv_cache.block_table.data_ptr(),
                        self._spec_pos_gpu.data_ptr(),
                        self._spec_prefix_gpu.data_ptr(),
                        self._spec_mask_gpu.data_ptr(),
                        out_logits_m.data_ptr(),
                        self._spec_toks_gpu.data_ptr(),
                        st,
                    )
                s = torch.cuda.Stream(device=self.dev)
                s.wait_stream(torch.cuda.current_stream(self.dev))
                with torch.cuda.stream(s):
                    _run_spec()
                torch.cuda.current_stream(self.dev).wait_stream(s)
                torch.cuda.synchronize(self.dev)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    _run_spec()
                torch.cuda.synchronize(self.dev)
                self._spec_graphs[gkey] = g
            else:
                self._spec_graphs[gkey].replay()
        else:
            st = torch.cuda.current_stream(self.dev).cuda_stream
            self.lib.krt_engine_spec_step(
                self._engine_handle,
                self._spec_emb_buf.data_ptr(),
                m,
                kv_cache.block_table.data_ptr(),
                self._spec_pos_gpu.data_ptr(),
                self._spec_prefix_gpu.data_ptr(),
                self._spec_mask_gpu.data_ptr(),
                out_logits_m.data_ptr(),
                self._spec_toks_gpu.data_ptr(),
                st,
            )

        if greedy:
            return self._spec_toks_gpu[:m].tolist()
        return out_logits_m[:m]

    @torch.no_grad()
    def verify_spec_chain(
        self,
        cur_tok: int,
        draft_ids: list[int],
        cur_pos: int,
        kv_cache: PagedKvCache,
        out_logits_m: torch.Tensor,
    ) -> torch.Tensor:
        toks = [cur_tok] + list(draft_ids)
        m = len(toks)
        emb = torch.empty((m, self.text_cfg.hidden_size), device=self.dev, dtype=torch.bfloat16)
        self.fetch_embed_async(toks, emb)
        pos_ids = torch.arange(cur_pos, cur_pos + m, device=self.dev, dtype=torch.int32)
        tree_mask = build_chain_tree_mask(m, self.dev)
        stream = torch.cuda.current_stream(self.dev).cuda_stream
        self.lib.krt_engine_forward_batch(
            self._engine_handle, emb.data_ptr(), m,
            kv_cache.block_table.data_ptr(), pos_ids.data_ptr(), 0, tree_mask.data_ptr(),
            cur_pos, cur_pos, out_logits_m.data_ptr(), 0, stream,
        )
        return out_logits_m[:m]

    @torch.no_grad()
    def generate_greedy(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 128,
        max_seq: int = 4096,
        drafter: SpecDrafter | None = None,
        max_draft: int = 5,
    ) -> tuple[list[int], dict[str, Any]]:
        """Single-GPU Pure C++/CUDA generation in either Full O(T) (standalone PCLQ) or Noesis-Halo O(1) mode."""
        if self.memory_mode != "full":
            return self.generate_greedy_halo(prompt_ids, max_new_tokens=max_new_tokens)

        t_start = time.perf_counter()
        if drafter is not None and hasattr(drafter, "reset"):
            drafter.reset()
        min_needed_seq = len(prompt_ids) + max(int(max_new_tokens), 1) + 1
        kv_cache = self.create_kv_cache(max_seq=max_seq, min_seq=min_needed_seq)
        eff_max_seq = kv_cache.max_seq
        if len(prompt_ids) >= eff_max_seq:
            raise ValueError(
                f"Prompt length ({len(prompt_ids)}) >= kv_cache.max_seq ({eff_max_seq}); "
                f"increase --max-seq (or pass --max-seq 0 for auto-sizing)."
            )
        self.bind_kv_cache(kv_cache)

        try:
            t_pf0 = time.perf_counter()
            n_prompt = len(prompt_ids)
            out_logits = torch.empty((self.text_cfg.vocab_size,), device=self.dev, dtype=torch.float32)
            pos = 0
            while pos < n_prompt:
                end = min(pos + self.max_prefill_chunk, n_prompt)
                self.prefill_chunk(prompt_ids[pos:end], pos, kv_cache, out_logits)
                pos = end
            torch.cuda.synchronize(self.dev)
            dt_pf = time.perf_counter() - t_pf0

            next_tok = int(out_logits.argmax().item())
            gen = [next_tok]
            full_ctx = list(prompt_ids) + [next_tok]

            emb_buf = torch.zeros((1, self.text_cfg.hidden_size), device=self.dev, dtype=torch.bfloat16)
            out_tok_gpu = torch.zeros((1,), device=self.dev, dtype=torch.int32)
            spec_max_m = min(16, max(max_draft + 1, 16 if hasattr(drafter, "propose_tree") else (max_draft + 1)))
            spec_logits = torch.empty((spec_max_m, self.text_cfg.vocab_size), device=self.dev, dtype=torch.float32) if drafter is not None else None

            def _dec_step_c():
                st = torch.cuda.current_stream(self.dev).cuda_stream
                self.lib.krt_engine_decode_step(
                    self._engine_handle, emb_buf.data_ptr(),
                    kv_cache.block_table.data_ptr(), kv_cache.pos_gpu.data_ptr(), kv_cache.cur_len_gpu.data_ptr(),
                    out_logits.data_ptr(), out_tok_gpu.data_ptr(), st,
                )

            graph = None
            if self.use_cuda_graph:
                kv_cache.pos_gpu.fill_(n_prompt)
                kv_cache.cur_len_gpu.fill_(n_prompt + 1)
                self.fetch_embed_async(next_tok, emb_buf)
                s = torch.cuda.Stream(device=self.dev)
                s.wait_stream(torch.cuda.current_stream(self.dev))
                with torch.cuda.stream(s):
                    _dec_step_c()
                    _dec_step_c()
                torch.cuda.current_stream(self.dev).wait_stream(s)
                torch.cuda.synchronize(self.dev)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    _dec_step_c()
                torch.cuda.synchronize(self.dev)

            t_dec0 = time.perf_counter()
            cur_pos = n_prompt
            spec_steps = 0
            spec_accepted = 0
            while len(gen) < max_new_tokens:
                if next_tok in self.eos_ids or cur_pos >= eff_max_seq - 1:
                    break
                rem_budget = min(eff_max_seq - cur_pos - 2, max_new_tokens - len(gen))
                if drafter is not None and spec_logits is not None and hasattr(drafter, "propose_tree") and rem_budget >= 2:
                    tree = drafter.propose_tree(full_ctx, max_nodes=min(16, rem_budget + 1), max_depth=min(max_draft, rem_budget))
                else:
                    tree = None
                if tree is not None and spec_logits is not None:
                    new_toks, n_acc = self.verify_spec_tree_graph(tree, cur_pos, kv_cache, spec_logits, greedy=True)
                    spec_steps += 1
                    spec_accepted += n_acc
                    for t in new_toks:
                        gen.append(t)
                        full_ctx.append(t)
                        cur_pos += 1
                        next_tok = t
                        if t in self.eos_ids or len(gen) >= max_new_tokens or cur_pos >= eff_max_seq - 1:
                            break
                else:
                    draft = drafter.propose(full_ctx, max_draft=min(max_draft, rem_budget)) if (drafter is not None and rem_budget >= 1) else []
                    if draft and spec_logits is not None:
                        preds_m = self.verify_spec_chain_graph(next_tok, draft, cur_pos, kv_cache, spec_logits, greedy=True)
                        new_toks, n_acc = verify_draft_chain_greedy_from_preds(preds_m, draft)
                        spec_steps += 1
                        spec_accepted += n_acc
                        for t in new_toks:
                            gen.append(t)
                            full_ctx.append(t)
                            cur_pos += 1
                            next_tok = t
                            if t in self.eos_ids or len(gen) >= max_new_tokens or cur_pos >= eff_max_seq - 1:
                                break
                    else:
                        self.fetch_embed_async(next_tok, emb_buf)
                        kv_cache.set_pos_len_async(cur_pos, cur_pos + 1)
                        if graph is not None:
                            graph.replay()
                        else:
                            _dec_step_c()
                        next_tok = int(out_tok_gpu.item())
                        gen.append(next_tok)
                        full_ctx.append(next_tok)
                        cur_pos += 1

            torch.cuda.synchronize(self.dev)
            dt_dec = time.perf_counter() - t_dec0
            return gen, {
                "prompt_tokens": n_prompt,
                "gen_tokens": len(gen),
                "prefill_s": round(dt_pf, 4),
                "prefill_tok_s": round(n_prompt / max(dt_pf, 1e-6), 1),
                "decode_s": round(dt_dec, 4),
                "decode_tok_s": round(max(len(gen) - 1, 1) / max(dt_dec, 1e-6), 2),
                "total_s": round(time.perf_counter() - t_start, 4),
                "kv_dtype": self.kv_dtype,
                "kv_vram_mb": round(kv_cache.vram_bytes() / (1024**2), 1),
                "max_seq": eff_max_seq,
                "spec_steps": spec_steps,
                "spec_accepted": spec_accepted,
                "memory_mode": "full",
            }
        finally:
            # Release graphs bound to the temporary local `kv_cache` & `spec_logits` before they are freed!
            self._invalidate_spec_graphs()
            self._bound_kv_sig = None

    @torch.no_grad()
    def generate_greedy_halo(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 128,
        query_text: str = "",
    ) -> tuple[list[int], dict[str, Any]]:
        """Strict Total-O(1) Noesis-Halo v2/v3 prefill + TBCR turn route + 0-recapture CUDA Graph decode."""
        t_start = time.perf_counter()
        session = self.create_halo_session()
        try:
            n_prompt = len(prompt_ids)
            out_logits = torch.empty((self.text_cfg.vocab_size,), device=self.dev, dtype=torch.float32)

            t_pf0 = time.perf_counter()
            if n_prompt > 1:
                session.prefill_tokens(prompt_ids[:-1], out_logits)
                route_info = session.route_and_inject_recall(prompt_ids, query_text=query_text, commit_turn_state=True)
                session.prefill_tokens(prompt_ids[-1:], out_logits)
            else:
                session.prefill_tokens(prompt_ids, out_logits)
                route_info = session.route_and_inject_recall(prompt_ids, query_text=query_text, commit_turn_state=True)
            torch.cuda.synchronize(self.dev)
            dt_pf = time.perf_counter() - t_pf0

            next_tok = int(out_logits.argmax().item())
            gen = [next_tok]

            emb_buf = torch.zeros((1, self.text_cfg.hidden_size), device=self.dev, dtype=torch.bfloat16)
            out_tok_gpu = torch.zeros((1,), device=self.dev, dtype=torch.int32)

            def _dec_step_v3():
                st = torch.cuda.current_stream(self.dev).cuda_stream
                self.lib.krt_engine_decode_step_v3(
                    self._engine_handle, emb_buf.data_ptr(),
                    session.desk.kv.block_table.data_ptr(),
                    session.desk.kv.pos_gpu.data_ptr(),
                    session.desk.kv.cur_len_gpu.data_ptr(),
                    session.desk.kv_write_slot_gpu.data_ptr(),
                    0, 0, 0, 0,
                    out_logits.data_ptr(), out_tok_gpu.data_ptr(), st,
                )

            graph = None
            if self.use_cuda_graph:
                w_slot0, _ = session.desk.allocate_write_slot(session.cur_pos)
                session.desk.set_step_meta_async(session.cur_pos, w_slot0)
                self.fetch_embed_async(next_tok, emb_buf)
                s = torch.cuda.Stream(device=self.dev)
                s.wait_stream(torch.cuda.current_stream(self.dev))
                with torch.cuda.stream(s):
                    _dec_step_v3()
                    _dec_step_v3()
                torch.cuda.current_stream(self.dev).wait_stream(s)
                torch.cuda.synchronize(self.dev)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    _dec_step_v3()
                torch.cuda.synchronize(self.dev)

            t_dec0 = time.perf_counter()
            while len(gen) < max_new_tokens:
                if next_tok in self.eos_ids:
                    break
                cur_in_tok = next_tok
                self.fetch_embed_async(cur_in_tok, emb_buf)
                pos, w_slot = session.prepare_decode_step()
                if graph is not None:
                    graph.replay()
                else:
                    _dec_step_v3()
                session.commit_decode_step(cur_in_tok, pos, w_slot)
                next_tok = int(out_tok_gpu.item())
                gen.append(next_tok)

            torch.cuda.synchronize(self.dev)
            dt_dec = time.perf_counter() - t_dec0
            return gen, {
                "prompt_tokens": n_prompt,
                "gen_tokens": len(gen),
                "prefill_s": round(dt_pf, 4),
                "prefill_tok_s": round(n_prompt / max(dt_pf, 1e-6), 1),
                "decode_s": round(dt_dec, 4),
                "decode_tok_s": round(max(len(gen) - 1, 1) / max(dt_dec, 1e-6), 2),
                "total_s": round(time.perf_counter() - t_start, 4),
                "kv_dtype": self.kv_dtype,
                "kv_vram_mb": round(session.desk.vram_bytes() / (1024**2), 1),
                "memory_mode": self.memory_mode,
                "halo_version": session.halo_version,
                "halo_route": route_info,
                "halo_metrics": session.get_metrics(),
            }
        finally:
            session.close()

    def close(self) -> None:
        if self._engine_handle is not None:
            self.lib.krt_engine_destroy(self._engine_handle)
            self._engine_handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# Backward-compatible v1 class alias
PclqRuntime = KumikoRuntime
