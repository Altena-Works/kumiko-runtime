"""
Kumiko Runtime (krt) v2 — Publication-Grade Architecture & Theory Figure Generator
==================================================================================
Generates 4 crisp vector SVG + 2x CPU-rasterized PNG diagrams into docs/figures/:
  - fig1_overall_architecture.{svg,png}  (1600 x 720 -> 3200 x 1440)
  - fig2_pclq_polar_swar_theory.{svg,png} (1600 x 620 -> 3200 x 1240)
  - fig3_streamk_lut_theory.{svg,png}     (1600 x 600 -> 3200 x 1200)
  - fig4_paged_kv_spec_q4_theory.{svg,png}(1600 x 600 -> 3200 x 1200)

Design compliance:
  - Pure white #FFFFFF canvas, strict 90-degree corners (rx="0" everywhere)
  - Monochrome-first (80-90% neutral) + Okabe-Ito / Paul Tol muted CVD-safe accents
  - Dual encoding (color + border style / fill / marker)
  - Light-weight main titles (font-weight="300"), bold lowercase panel labels (a, b, c)
  - Strictly CPU-only 2x PNG rasterization (CUDA_VISIBLE_DEVICES='-1', --disable-gpu)
"""
from __future__ import annotations

import argparse
import html
import json
import os
import subprocess
import tempfile
from pathlib import Path

# Enforce strict CPU-only execution before any subprocess
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "docs" / "figures"

# Canonical Colorblind-Safe Low-Saturation Palette (Okabe-Ito / Paul Tol Muted)
BG = "#FFFFFF"
SURFACE = "#F6F7F9"
SURFACE_DARK = "#EDF0F4"
RULE = "#D6DBE2"
BORDER = "#AEB7C2"
GRID = "#ECEFF3"
INK = "#1A1A1A"
INK_SEC = "#4D5560"
INK_MUTED = "#767F8A"

C_SLATE = "#5C6670"
C_SLATE_BG = "#F2F4F7"
C_TEAL = "#2B8A6E"
C_TEAL_BG = "#EDF6F3"
C_BLUE = "#3B73B9"
C_BLUE_BG = "#EEF4FB"
C_ORANGE = "#D97736"
C_ORANGE_BG = "#FDF3EC"
C_VIOLET = "#725AC1"
C_VIOLET_BG = "#F3F0FA"
C_WARN = "#B84A39"
C_WARN_BG = "#FBF0EE"

FONT_TITLE = "'Segoe UI Light', 'Helvetica Neue', Arial, sans-serif"
FONT_SANS = "'Helvetica Neue', Arial, 'Segoe UI', sans-serif"
FONT_MONO = "'Consolas', 'Cascadia Mono', 'Courier New', monospace"


def esc(s: str) -> str:
    return html.escape(s, quote=True)


class SvgBuilder:
    def __init__(self, width: int, height: int):
        self.w = width
        self.h = height
        self.defs: list[str] = []
        self.parts: list[str] = []
        self._add_standard_defs()

    def _add_standard_defs(self) -> None:
        markers = [
            ("arrow", INK_SEC),
            ("arrow-ink", INK),
            ("arrow-teal", C_TEAL),
            ("arrow-blue", C_BLUE),
            ("arrow-orange", C_ORANGE),
            ("arrow-violet", C_VIOLET),
        ]
        for mid, col in markers:
            self.defs.append(
                f'<marker id="{mid}" viewBox="0 0 10 10" refX="8.5" refY="5" '
                f'markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
                f'<path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{col}"/></marker>'
            )
        # Diagonal hatch pattern for idle / pruned regions (dual encoding)
        self.defs.append(
            f'<pattern id="hatch-warn" width="8" height="8" patternUnits="userSpaceOnUse" '
            f'patternTransform="rotate(45)">'
            f'<rect width="8" height="8" fill="{C_WARN_BG}"/>'
            f'<line x1="0" y1="0" x2="0" y2="8" stroke="{C_WARN}" stroke-width="1.3" stroke-opacity="0.45"/>'
            f"</pattern>"
        )
        self.defs.append(
            f'<pattern id="hatch-muted" width="7" height="7" patternUnits="userSpaceOnUse" '
            f'patternTransform="rotate(45)">'
            f'<rect width="7" height="7" fill="{SURFACE}"/>'
            f'<line x1="0" y1="0" x2="0" y2="7" stroke="{BORDER}" stroke-width="1.0" stroke-opacity="0.55"/>'
            f"</pattern>"
        )

    def raw(self, s: str) -> None:
        self.parts.append(s)

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str = BG,
        stroke: str | None = BORDER,
        sw: float = 1.0,
        dash: str | None = None,
    ) -> None:
        attrs = [f'x="{x:.1f}"', f'y="{y:.1f}"', f'width="{w:.1f}"', f'height="{h:.1f}"', 'rx="0"', 'ry="0"', f'fill="{fill}"']
        if stroke:
            attrs.append(f'stroke="{stroke}"')
            attrs.append(f'stroke-width="{sw}"')
        else:
            attrs.append('stroke="none"')
        if dash:
            attrs.append(f'stroke-dasharray="{dash}"')
        self.parts.append(f"<rect {' '.join(attrs)}/>")

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        stroke: str = RULE,
        sw: float = 1.0,
        dash: str | None = None,
        marker_end: str | None = None,
        marker_start: str | None = None,
    ) -> None:
        attrs = [f'x1="{x1:.1f}"', f'y1="{y1:.1f}"', f'x2="{x2:.1f}"', f'y2="{y2:.1f}"', f'stroke="{stroke}"', f'stroke-width="{sw}"']
        if dash:
            attrs.append(f'stroke-dasharray="{dash}"')
        if marker_end:
            attrs.append(f'marker-end="url(#{marker_end})"')
        if marker_start:
            attrs.append(f'marker-start="url(#{marker_start})"')
        self.parts.append(f"<line {' '.join(attrs)}/>")

    def polyline(
        self,
        pts: list[tuple[float, float]],
        stroke: str = INK_SEC,
        sw: float = 1.3,
        dash: str | None = None,
        marker_end: str | None = None,
    ) -> None:
        pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        attrs = [f'points="{pstr}"', 'fill="none"', f'stroke="{stroke}"', f'stroke-width="{sw}"', 'stroke-linejoin="miter"']
        if dash:
            attrs.append(f'stroke-dasharray="{dash}"')
        if marker_end:
            attrs.append(f'marker-end="url(#{marker_end})"')
        self.parts.append(f"<polyline {' '.join(attrs)}/>")

    def text(
        self,
        x: float,
        y: float,
        content: str,
        size: float = 10.5,
        weight: str | int = 400,
        fill: str = INK,
        family: str = FONT_SANS,
        anchor: str = "start",
        letter_spacing: float | None = None,
    ) -> None:
        attrs = [
            f'x="{x:.1f}"',
            f'y="{y:.1f}"',
            f'font-family="{family}"',
            f'font-size="{size}"',
            f'font-weight="{weight}"',
            f'fill="{fill}"',
            f'text-anchor="{anchor}"',
        ]
        if letter_spacing is not None:
            attrs.append(f'letter-spacing="{letter_spacing}"')
        self.parts.append(f"<text {' '.join(attrs)}>{esc(content)}</text>")

    def badge(self, x: float, y: float, label: str, w: float = 24, h: float = 20, fill: str = INK, fg: str = BG, size: float = 10.5) -> None:
        self.rect(x, y, w, h, fill=fill, stroke=None)
        self.text(x + w / 2, y + h / 2 + size * 0.35, label, size=size, weight=700, fill=fg, family=FONT_MONO, anchor="middle")

    def accent_box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        lines: list[tuple[str, str, str]],  # (text, font_family, color)
        accent: str = C_TEAL,
        fill: str = BG,
        border: str = BORDER,
        dash: str | None = None,
        bar_w: float = 3.5,
        title_size: float = 11.2,
        body_size: float = 9.8,
        line_h: float = 14.5,
        tag: str | None = None,
    ) -> None:
        self.rect(x, y, w, h, fill=fill, stroke=border, sw=1.0, dash=dash)
        if bar_w > 0:
            self.rect(x, y, bar_w, h, fill=accent, stroke=None)
        tx = x + bar_w + 10
        self.text(tx, y + 18, title, size=title_size, weight=600, fill=INK)
        if tag:
            self.text(x + w - 9, y + 17.5, tag, size=9.0, weight=600, fill=accent, family=FONT_MONO, anchor="end")
        cy = y + 35
        for txt, fam, col in lines:
            self.text(tx, cy, txt, size=body_size, weight=400, fill=col, family=fam)
            cy += line_h

    def header(self, title: str, right_tag: str) -> None:
        self.rect(0, 0, self.w, self.h, fill=BG, stroke=None)
        self.text(32, 35, title, size=21.5, weight=300, fill=INK, family=FONT_TITLE)
        self.text(self.w - 32, 34, right_tag, size=10.2, weight=400, fill=INK_MUTED, family=FONT_MONO, anchor="end")
        self.line(32, 50, self.w - 32, 50, stroke=RULE, sw=1.1)

    def panel_header(self, x: float, y: float, letter: str, title: str, tag: str | None = None, panel_w: float = 480) -> None:
        self.text(x, y, letter, size=16.0, weight=700, fill=INK, family=FONT_SANS)
        self.text(x + 20, y - 0.5, title, size=12.6, weight=600, fill=INK, family=FONT_SANS)
        if tag:
            self.text(x + panel_w, y - 1, tag, size=9.2, weight=500, fill=INK_MUTED, family=FONT_MONO, anchor="end")

    def build(self) -> str:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
            f'viewBox="0 0 {self.w} {self.h}">\n'
            f"<defs>\n" + "\n".join(self.defs) + "\n</defs>\n"
            + "\n".join(self.parts)
            + "\n</svg>\n"
        )


# =============================================================================
# FIGURE 1: Overall Architecture & Cross-GPU Hardware Mapping (1600 x 720)
# =============================================================================
def build_fig1() -> tuple[str, int, int]:
    W, H = 1600, 720
    s = SvgBuilder(W, H)
    s.header(
        "Kumiko Runtime (krt) v2 — Cross-GPU Hardware-Adaptive Architecture",
        "sm_80 / sm_86 / sm_89 / sm_90a / sm_120 + compute_80 PTX  |  PCLQ N=16,384  |  0-ANS / 0-Mul",
    )

    # Column geometry (generous 46 px gutter between Col 02 and Col 03 for bidirectional labels)
    # Col 01: x=32..360 (w=328)
    # Col 02: x=390..806 (w=416)
    # Col 03: x=852..1246 (w=394)
    # Col 04: x=1278..1568 (w=290)
    cols = [
        (32, 328, "01", "Cross-GPU HAL & Cache", "krt_arch_hal.cuh", C_BLUE),
        (390, 416, "02", "Prep & 4 Compute Regimes", "krt_kernels.cu", C_TEAL),
        (852, 394, "03", "Pure C++ Engine & Paged KV", "krt_layer_engine.cuh", C_VIOLET),
        (1278, 290, "04", "LM-Head & Serving", "krt/ + rust/", C_ORANGE),
    ]
    for cx, cw, num, title, src, acc in cols:
        s.badge(cx, 66, num, w=24, h=20, fill=acc, fg=BG, size=10.5)
        s.text(cx + 32, 80, title, size=12.4, weight=600, fill=INK)
        s.text(cx + cw, 80, src, size=9.2, weight=400, fill=INK_MUTED, family=FONT_MONO, anchor="end")
        s.line(cx, 94, cx + cw, 94, stroke=RULE, sw=1.0)

    # --- COL 01: Hardware Abstraction & Cache ---
    c1x, c1w = 32, 328
    s.accent_box(
        c1x, 108, c1w, 112,
        "KrtDeviceProfile Dynamic Probe",
        [
            ("Queries SMs, SMEM, L2, Cluster, RT, VRAM", FONT_SANS, INK_SEC),
            ("Zero hardcoded GPU constants in binary", FONT_SANS, INK_SEC),
            ("20 ms first-run LUT autotuner cache", FONT_MONO, C_BLUE),
            ("Adaptive CTAs/SM & PDL hook (sm_90+)", FONT_MONO, INK_SEC),
        ],
        accent=C_BLUE, fill=BG, tag="RUNTIME",
    )

    # Dashed enclosure: Memory & Cache Hierarchy
    s.rect(c1x, 236, c1w, 152, fill=SURFACE, stroke=BORDER, sw=1.0, dash="4,3")
    s.text(c1x + 10, 253, "L1 / L2 CACHE ISOLATION POLICY", size=9.2, weight=700, fill=INK_SEC, family=FONT_MONO)

    s.accent_box(
        c1x + 10, 263, c1w - 20, 54,
        "Persisting L2 Window (30–96 MiB)",
        [
            ("Pins active KV, scratch, Polar & LUT tables", FONT_SANS, INK_SEC),
        ],
        accent=C_TEAL, fill=C_TEAL_BG, border=C_TEAL, bar_w=3.0, title_size=10.5, body_size=9.4,
    )
    s.accent_box(
        c1x + 10, 325, c1w - 20, 54,
        "cp.async.cg.L2::128B (Streaming)",
        [
            ("1-use PCLQ tiles bypass L1 & evict-first L2", FONT_SANS, INK_SEC),
        ],
        accent=C_BLUE, fill=BG, border=C_BLUE, bar_w=3.0, title_size=10.5, body_size=9.4,
    )

    # 3-Tier Adaptive VRAM Policy
    s.rect(c1x, 404, c1w, 172, fill=BG, stroke=BORDER, sw=1.0)
    s.rect(c1x, 404, c1w, 24, fill=SURFACE_DARK, stroke=None)
    s.line(c1x, 428, c1x + c1w, 428, stroke=RULE, sw=1.0)
    s.text(c1x + 10, 420, "3-Tier Adaptive VRAM Policy", size=10.6, weight=600, fill=INK)
    s.text(c1x + c1w - 10, 420, "AUTO-TIER", size=8.8, weight=600, fill=INK_MUTED, family=FONT_MONO, anchor="end")

    tiers = [
        ("Tier 0", ">= 22 GiB", "GPU Embed | FP8 KV | Q4/INT8 Head", C_TEAL),
        ("Tier 1", "14–21 GiB", "Host Embed (CE) | FP8/Q4 | Q4 Head", C_BLUE),
        ("Tier 2", "< 14 GiB", "Host Embed (CE) | Q4 KV | Q4 Head", C_ORANGE),
    ]
    ty = 446
    for idx, (tname, vcap, desc, col) in enumerate(tiers):
        s.rect(c1x + 10, ty - 11, 52, 16, fill=col, stroke=None)
        s.text(c1x + 36, ty + 0.5, tname, size=9.2, weight=700, fill=BG, family=FONT_MONO, anchor="middle")
        s.text(c1x + 70, ty + 0.5, vcap, size=9.6, weight=600, fill=INK, family=FONT_MONO)
        s.text(c1x + 10, ty + 16, desc, size=9.2, weight=400, fill=INK_SEC, family=FONT_SANS)
        if idx < 2:
            s.line(c1x + 10, ty + 25, c1x + c1w - 10, ty + 25, stroke=GRID, sw=1.0)
        ty += 42

    # --- COL 02: Prep & 4 Compute Regimes ---
    c2x, c2w = 390, 416
    s.accent_box(
        c2x, 108, c2w, 86,
        "Fused 4-in-1 Norm + Residual + SMEM-Adaptive Q_L Prep",
        [
            ("Q_L = H_128 diag(s2) P_stride H_128  ->  INT8 blk-64/128", FONT_MONO, INK),
            ("FP32 SMEM -> FP16 SMEM (K <= 49,152) -> L2-Tiled fallback", FONT_SANS, INK_SEC),
            ("Fused SiLU*Up / Sigmoid Gate / Centered & Std RMSNorm", FONT_SANS, INK_SEC),
        ],
        accent=C_TEAL, fill=C_TEAL_BG, border=C_TEAL, tag="ANY M",
    )

    # Router bar
    s.line(c2x + c2w / 2, 194, c2x + c2w / 2, 210, stroke=INK_SEC, sw=1.3, marker_end="arrow")
    s.rect(c2x, 212, c2w, 24, fill=SURFACE_DARK, stroke=BORDER, sw=1.0)
    s.text(c2x + c2w / 2, 228, "Batch-Size M Regime Dispatch (On-the-Fly PCLQ-RT Decode)", size=10.2, weight=600, fill=INK, anchor="middle")

    # 4 Regime boxes
    regimes = [
        (
            "R1: Persistent Stream-K Decode",
            "M = 1",
            C_TEAL,
            C_TEAL_BG,
            [
                ("1-warp/CTA, 0% wave quant, single-kernel barrier reduce", FONT_SANS, INK_SEC),
                ("4 LUT backends (Reg-L0 / SMEM / TMU Dual) + 10-bit 2-Pair", FONT_MONO, INK),
            ],
        ),
        (
            "R2: Speculative Tree & Small-Batch TC",
            "M = 2..16",
            C_ORANGE,
            C_ORANGE_BG,
            [
                ("On-the-fly mma.m16n8k32.s8 (~1x weight read for M tokens)", FONT_SANS, INK_SEC),
                ("Zero-VRAM N-gram / Prompt-Lookup drafter + lossless verify", FONT_MONO, INK),
            ],
        ),
        (
            "R3: Fused On-the-Fly Medium-Batch TC",
            "M = 17..64",
            C_BLUE,
            C_BLUE_BG,
            [
                ("Decodes PCLQ tiles directly into shared SMEM weight panels", FONT_SANS, INK_SEC),
                ("Zero global DRAM unpack write/read across 2-4 TC warps", FONT_MONO, INK),
            ],
        ),
        (
            "R4: Prefill Unpack + 128x128 TC IGEMM",
            "M > 64",
            C_SLATE,
            SURFACE,
            [
                ("3-stage cp.async.cg + 48B zero-bank-conflict SMEM stride", FONT_SANS, INK_SEC),
                ("L2 Z-order CTA swizzle (GROUP_M=8) + exact tile scaling", FONT_MONO, INK),
            ],
        ),
    ]
    ry_list = [248, 332, 416, 501]
    for idx, (rtitle, rtag, rcol, rbg, rlines) in enumerate(regimes):
        s.accent_box(c2x, ry_list[idx], c2w, 75, rtitle, rlines, accent=rcol, fill=rbg, border=rcol, tag=rtag, line_h=15.0)

    # --- COL 03: Pure C++ Engine & Option 1 Full O(T) Paged KV ---
    c3x, c3w = 852, 394
    s.rect(c3x, 108, c3w, 468, fill=SURFACE, stroke=C_VIOLET, sw=1.1, dash="5,3")
    s.text(c3x + 10, 125, "PURE C++/CUDA ENGINE  |  100% CUDA GRAPH CAPTURABLE", size=9.2, weight=700, fill=C_VIOLET, family=FONT_MONO)

    s.accent_box(
        c3x + 10, 136, c3w - 20, 82,
        "Fused QK-Norm + RoPE + Paged KV Write",
        [
            ("Inline QK-RMSNorm, qk_scale, NeoX RoPE (0 for NoPE)", FONT_SANS, INK_SEC),
            ("Quantized write to 16-token pages (0 PyTorch ops)", FONT_SANS, INK_SEC),
            ("Incremental page Key-Centroid + 3D AABB update", FONT_MONO, C_TEAL),
        ],
        accent=C_TEAL, fill=BG, border=BORDER, tag="FUSED",
    )

    s.line(c3x + c3w / 2, 218, c3x + c3w / 2, 232, stroke=INK_SEC, sw=1.2, marker_end="arrow")

    s.accent_box(
        c3x + 10, 234, c3w - 20, 104,
        "Option 1: Full O(T) Paged KV Pool",
        [
            ("PAGE_SIZE = 16  |  block_table[logical -> physical]", FONT_MONO, INK),
            ("BF16 (1x)  |  FP8 E4M3 (2x)  |  INT8 (2x)  |  Q4_0 (3.6x)", FONT_MONO, C_BLUE),
            ("Zero eviction (full context fidelity); zero dense mask", FONT_SANS, INK_SEC),
            ("Per-page metadata: centroid[D] + 3D AABB[6]", FONT_SANS, INK_SEC),
        ],
        accent=C_BLUE, fill=C_BLUE_BG, border=C_BLUE, tag="O(T) FULL",
    )

    s.line(c3x + c3w / 2, 338, c3x + c3w / 2, 352, stroke=C_VIOLET, sw=1.2, dash="3,2", marker_end="arrow-violet")

    s.accent_box(
        c3x + 10, 354, c3w - 20, 96,
        "Long-Context Sparse KV Page Pruner",
        [
            ("Active when ctx >= 32K (pins Sink + Recent + Top-K)", FONT_SANS, INK_SEC),
            ("CUDA Key-Centroid + 3D Hadamard AABB (all GPUs)", FONT_MONO, INK),
            ("Optional OptiX RT-Core BVH hook w/ auto-fallback", FONT_MONO, C_VIOLET),
        ],
        accent=C_VIOLET, fill=C_VIOLET_BG, border=C_VIOLET, dash="4,2", tag="OPTIONAL",
    )

    s.line(c3x + c3w / 2, 450, c3x + c3w / 2, 464, stroke=INK_SEC, sw=1.2, marker_end="arrow")

    s.accent_box(
        c3x + 10, 466, c3w - 20, 98,
        "16:1 GQA Split-KV Flash Decode & Tree Verify",
        [
            ("Collaborative 1-load SMEM K/V page across 16 Q-heads", FONT_SANS, INK_SEC),
            ("Register SWA / causal bounds + Split-KV combine", FONT_SANS, INK_SEC),
            ("Speculative tree-mask M=2..16 + accepted KV commit", FONT_MONO, INK),
        ],
        accent=C_TEAL, fill=BG, border=C_TEAL, tag="0 MASK",
    )

    # --- COL 04: LM-Head & Serving ---
    c4x, c4w = 1278, 290
    s.accent_box(
        c4x, 108, c4w, 104,
        "Final Norm + Quantized LM-Head",
        [
            ("Q4_0 Grp-64 Zero-Borrow DP4A", FONT_MONO, C_ORANGE),
            ("0.68 GiB vs 1.25 GiB INT8 (202K)", FONT_SANS, INK_SEC),
            ("Fused out_mult + softcap * tanh", FONT_SANS, INK_SEC),
            ("Zero WDDM spill on 16 GB GPUs", FONT_SANS, INK_SEC),
        ],
        accent=C_ORANGE, fill=C_ORANGE_BG, border=C_ORANGE, tag="Q4 / INT8",
    )

    s.line(c4x + c4w / 2, 212, c4x + c4w / 2, 228, stroke=INK_SEC, sw=1.2, marker_end="arrow")

    s.accent_box(
        c4x, 230, c4w, 86,
        "GPU Argmax & Spec Commit",
        [
            ("Deterministic GPU Argmax kernel", FONT_SANS, INK_SEC),
            ("Exact lossless greedy/sampled verify", FONT_SANS, INK_SEC),
            ("Single-call krt_engine_decode_step", FONT_MONO, INK),
        ],
        accent=C_TEAL, fill=BG, border=BORDER, tag="EXACT",
    )

    s.line(c4x + c4w / 2, 316, c4x + c4w / 2, 332, stroke=INK_SEC, sw=1.2, marker_end="arrow")

    s.accent_box(
        c4x, 334, c4w, 106,
        "OpenAI HTTP Server (krt-serve)",
        [
            ("POST /v1/chat/completions (SSE)", FONT_MONO, INK),
            ("Runtime flags: --kv-dtype, --lm-head", FONT_MONO, INK_SEC),
            ("--lut-backend, --speculative, --topk", FONT_MONO, INK_SEC),
            ("Tool-call parser + health diagnostics", FONT_SANS, INK_SEC),
        ],
        accent=C_BLUE, fill=BG, border=BORDER, tag="PYTHON",
    )

    s.accent_box(
        c4x, 456, c4w, 120,
        "CPU Companion (Rust)",
        [
            ("krt-cpu-companion (AVX-512 VNNI)", FONT_MONO, INK),
            ("Cold-L3 parity & throughput bench", FONT_SANS, INK_SEC),
            ("C++17/OpenMP PCLQ-RT transcoder", FONT_SANS, INK_SEC),
            ("Zero-VRAM CPU unit & CI suite", FONT_SANS, INK_SEC),
        ],
        accent=C_SLATE, fill=SURFACE, border=BORDER, tag="AVX-512",
    )

    # Inter-column orthogonal arrows
    # Col 1 -> Col 2 (DeviceProfile & Cache feed Prep + Regimes)
    s.line(c1x + c1w, 152, c2x - 2, 152, stroke=C_BLUE, sw=1.4, marker_end="arrow-blue")
    s.line(c1x + c1w, 310, c2x - 2, 310, stroke=C_BLUE, sw=1.4, marker_end="arrow-blue")
    # Col 2 -> Col 3 (Q/K/V/O/MLP projections loop with Layer Engine)
    mid_23 = (c2x + c2w + c3x) / 2
    s.line(c2x + c2w, 286, c3x - 2, 286, stroke=C_TEAL, sw=1.5, marker_end="arrow-teal")
    s.line(c3x, 386, c2x + c2w + 2, 386, stroke=C_TEAL, sw=1.2, dash="4,2", marker_end="arrow-teal")
    s.text(mid_23, 278, "QKV", size=8.6, weight=700, fill=C_TEAL, family=FONT_MONO, anchor="middle")
    s.text(mid_23, 378, "O/MLP", size=8.4, weight=600, fill=C_TEAL, family=FONT_MONO, anchor="middle")
    # Col 3 -> Col 4 (Final layer hidden state -> LM-Head)
    s.line(c3x + c3w, 160, c4x - 2, 160, stroke=C_ORANGE, sw=1.5, marker_end="arrow-orange")

    # --- BOTTOM FOUNDATION STRIP (Verification & Packaging Pillars) ---
    fy, fh = 598, 96
    s.line(32, fy, W - 32, fy, stroke=RULE, sw=1.1)
    s.rect(32, fy + 10, W - 64, fh - 10, fill=SURFACE, stroke=BORDER, sw=1.0)
    pillars = [
        (
            "Axiom-Clean Lean 4 Formal Proofs",
            "formal/PclqRtInvariants.lean  |  10 Theorems, 0 Warnings",
            "Polar Transpose, 4-Lane SWAR, Dual-Ended Stream, Stream-K Cover/Owner, FastDiv, SWA Bounds, Q4_0 Identity (std axioms only)",
            C_VIOLET,
        ),
        (
            "Portable 5-Arch Fatbin & Zero-Spill Audit",
            "build/krt_cuda.dll / libkrt_cuda.so  |  0 PTX Register Spills",
            "Single binary covering sm_80, sm_86, sm_89, sm_90a, sm_120 + compute_80 PTX forward compat; zero stack frame spills verified",
            C_TEAL,
        ),
        (
            "Lossless PCLQ-RT Format Parity",
            "0.000000 dB Quality Loss  |  Bit-Exact Multi-Backend Match",
            "Deterministic archive -> runtime transcode across Mode A (G=2/3) & Mode B (Dual-ps); all 4 LUT x Multi-Symbol modes bit-identical",
            C_BLUE,
        ),
    ]
    pw = (W - 64) / 3
    for i, (ptitle, psub, pdesc, pcol) in enumerate(pillars):
        px = 32 + i * pw
        if i > 0:
            s.line(px, fy + 18, px, fy + fh - 8, stroke=RULE, sw=1.0)
        s.rect(px + 12, fy + 22, 4, 60, fill=pcol, stroke=None)
        s.text(px + 24, fy + 35, ptitle, size=11.0, weight=600, fill=INK)
        s.text(px + 24, fy + 51, psub, size=9.2, weight=600, fill=pcol, family=FONT_MONO)
        # Split pdesc cleanly across two short lines
        if i == 0:
            l1, l2 = "Polar Transpose, SWAR, Dual-Ended, Stream-K Cover/Owner,", "Barrett FastDiv, Paged SWA Bounds, Q4_0 (std axioms only)"
        elif i == 1:
            l1, l2 = "Single binary: sm_80, sm_86, sm_89, sm_90a, sm_120 +", "compute_80 PTX (incl. sm_100a); 0 PTX register spills"
        else:
            l1, l2 = "Deterministic transcode: Mode A (G=2/3) & Mode B (Dual-ps);", "all 4 LUT backends x Multi-Symbol {0,1} bit-exact match"
        s.text(px + 24, fy + 66, l1, size=9.2, weight=400, fill=INK_SEC)
        s.text(px + 24, fy + 79, l2, size=9.2, weight=400, fill=INK_SEC)

    return s.build(), W, H


# =============================================================================
# FIGURE 2: Core Theory I — PCLQ, Polar Kronecker Transpose & 7-Op SWAR (1600 x 620)
# =============================================================================
def build_fig2() -> tuple[str, int, int]:
    W, H = 1600, 620
    s = SvgBuilder(W, H)
    s.header(
        "Core Theory I — PCLQ Rotation, Polar Kronecker Transpose & Carry-Free SWAR",
        "formal/PclqRtInvariants.lean  |  Theorems 1–5 (Axiom-Clean Lean 4)",
    )

    # 3 Panels:
    # a: x=32..516 (w=484) | divider x=536
    # b: x=556..1052 (w=496) | divider x=1072
    # c: x=1092..1568 (w=476)
    s.line(536, 68, 536, H - 24, stroke=RULE, sw=1.0)
    s.line(1072, 68, 1072, H - 24, stroke=RULE, sw=1.0)

    # ---------------- PANEL a ----------------
    ax, aw = 32, 484
    s.panel_header(ax, 82, "a", "2-Pass Hadamard Q_L & PCLQ Lattice", "N = 16,384", aw)

    # Top flow: Q_L Rotation pipeline
    s.rect(ax, 98, aw, 152, fill=SURFACE, stroke=BORDER, sw=1.0)
    s.text(ax + 12, 116, "Orthonormal Input Rotation:  Q_L = H_128 · diag(s2) · P_stride · H_128", size=10.2, weight=600, fill=INK, family=FONT_MONO)

    steps = [
        ("x (BF16)", "× su", C_SLATE, BG),
        ("H_128", "Warp Reg", C_TEAL, C_TEAL_BG),
        ("P_stride", "FastDiv", C_BLUE, C_BLUE_BG),
        ("× s2", "0-bit Seed", C_VIOLET, C_VIOLET_BG),
        ("H_128", "Quant i8", C_TEAL, C_TEAL_BG),
    ]
    sx = ax + 14
    bw = 78
    gap = 16
    for idx, (top_t, sub_t, col, bgc) in enumerate(steps):
        s.rect(sx, 128, bw, 50, fill=bgc, stroke=col, sw=1.1)
        s.text(sx + bw / 2, 149, top_t, size=10.2, weight=700, fill=INK, family=FONT_MONO, anchor="middle")
        s.text(sx + bw / 2, 166, sub_t, size=9.0, weight=500, fill=col, family=FONT_SANS, anchor="middle")
        if idx < len(steps) - 1:
            s.line(sx + bw, 153, sx + bw + gap - 2, 153, stroke=INK_SEC, sw=1.2, marker_end="arrow")
        sx += bw + gap

    # SMEM-Adaptive ladder inside Panel a
    s.rect(ax + 14, 192, aw - 28, 46, fill=BG, stroke=RULE, sw=1.0)
    s.text(ax + 24, 210, "SMEM-Adaptive Staging:", size=9.6, weight=600, fill=INK)
    s.text(ax + 158, 210, "FP32 SMEM  ->  FP16 SMEM (K <= 49,152)  ->  L2 Tiled", size=9.6, weight=600, fill=C_BLUE, family=FONT_MONO)
    s.text(ax + 24, 227, "Sinkhorn RMS (su, sv) + Block-LDLQ Hessian refit concentrate weight energy.", size=9.3, weight=400, fill=INK_SEC)

    # Bottom decomposition: PCLQ Lattice Weight Model
    s.rect(ax, 266, aw, 326, fill=BG, stroke=BORDER, sw=1.0)
    s.rect(ax, 266, aw, 26, fill=SURFACE_DARK, stroke=None)
    s.line(ax, 292, ax + aw, 292, stroke=RULE, sw=1.0)
    s.text(ax + 12, 283, "PCLQ Weight Tile Decomposition (N = 16,384,  G_4 ⊗ G_4096)", size=10.6, weight=600, fill=INK)

    # Two parallel bitstreams
    s.accent_box(
        ax + 14, 306, 220, 108,
        "Base Integer Symbols q",
        [
            ("q in [-15, 15] (Mode A / B)", FONT_MONO, INK),
            ("Canonical prefix codes", FONT_SANS, INK_SEC),
            ("Direct 10-bit LUT decode", FONT_SANS, INK_SEC),
            ("0-ANS / 0-Mul / 0-FIFO", FONT_MONO, C_TEAL),
        ],
        accent=C_TEAL, fill=C_TEAL_BG, border=C_TEAL, title_size=10.5, body_size=9.4, line_h=15.0,
    )
    s.accent_box(
        ax + 250, 306, 220, 108,
        "Polar Coset Bits (ps, neg)",
        [
            ("c0 = ps (LSB), c1 = neg (sign)", FONT_MONO, INK),
            ("G_2^(⊗14) over GF(2)", FONT_SANS, INK_SEC),
            ("Warp XOR + SHFL butterflies", FONT_SANS, INK_SEC),
            ("0-Mul bitwise Polar invert", FONT_MONO, C_BLUE),
        ],
        accent=C_BLUE, fill=C_BLUE_BG, border=C_BLUE, title_size=10.5, body_size=9.4, line_h=15.0,
    )

    # Converging arrows to reconstruction equation
    s.polyline([(ax + 124, 414), (ax + 124, 434), (ax + 228, 434), (ax + 228, 446)], stroke=C_TEAL, sw=1.3, marker_end="arrow-teal")
    s.polyline([(ax + 360, 414), (ax + 360, 434), (ax + 256, 434), (ax + 256, 446)], stroke=C_BLUE, sw=1.3, marker_end="arrow-blue")

    # Reconstruction formula box
    s.rect(ax + 14, 450, aw - 28, 62, fill=SURFACE, stroke=INK, sw=1.2)
    s.text(ax + aw / 2, 474, "w  =  (-1)^neg · ( 8q + 2·ps + 1 ) · Δ_tile", size=13.0, weight=700, fill=INK, family=FONT_MONO, anchor="middle")
    s.text(ax + aw / 2, 497, "Pre-fused  Δ_tile = 0.5 · δ[di] · rms     |     Signed INT8 odd integer -> DP4A", size=9.5, weight=500, fill=INK_SEC, family=FONT_MONO, anchor="middle")

    # Footer note inside panel a
    s.accent_box(
        ax + 14, 524, aw - 28, 56,
        "Lossless Transcode & Sparse Outlier Safety Net",
        [
            ("0.000000 dB archive parity; 0 outlier entries on standard tiles -> 0 overhead.", FONT_SANS, INK_SEC),
        ],
        accent=C_ORANGE, fill=C_ORANGE_BG, border=C_ORANGE, bar_w=3.0, title_size=10.2, body_size=9.4,
    )

    # ---------------- PANEL b ----------------
    bx, bw_p = 556, 496
    s.panel_header(bx, 82, "b", "Exact Polar Kronecker Transpose", "Theorem 1", bw_p)

    # Commutative Diagram Enclosure
    s.rect(bx, 98, bw_p, 354, fill=SURFACE, stroke=BORDER, sw=1.0)
    s.text(bx + 12, 117, "Commutative Identity for Any Power-of-Two Tile (2^a × 2^b = 16,384)", size=10.2, weight=600, fill=INK)

    # Helper to draw miniature tile grid
    def draw_tile_box(tx: float, ty: float, tw: float, th: float, label: str, sub: str, rows: int, cols_n: int, col: str, bgc: str, hl_row: bool) -> None:
        s.rect(tx, ty, tw, th, fill=bgc, stroke=col, sw=1.2)
        s.text(tx + tw / 2, ty + 18, label, size=10.6, weight=700, fill=INK, family=FONT_MONO, anchor="middle")
        s.text(tx + tw / 2, ty + 33, sub, size=9.0, weight=500, fill=col, family=FONT_MONO, anchor="middle")
        # Draw mini matrix cells
        gx, gy = tx + 24, ty + 42
        gw, gh = tw - 48, th - 54
        cw_cell, ch_cell = gw / cols_n, gh / rows
        for r in range(rows):
            for c in range(cols_n):
                cf = col if (hl_row and r == 0) or (not hl_row and c == 0) else BG
                s.rect(gx + c * cw_cell, gy + r * ch_cell, cw_cell, ch_cell, fill=cf, stroke=BORDER, sw=0.6)

    # Top-left: U (blk_k x blk_n)
    draw_tile_box(bx + 18, 130, 176, 108, "U  [blk_k, blk_n]", "Archive (e.g. 64×256)", 3, 6, C_SLATE, BG, hl_row=False)
    # Top-right: U^T (blk_n x blk_k)
    draw_tile_box(bx + 302, 130, 176, 108, "U^T [blk_n, blk_k]", "Runtime (256×64)", 6, 3, C_BLUE, C_BLUE_BG, hl_row=True)

    # Horizontal arrow Top: Transpose
    s.line(bx + 194, 184, bx + 298, 184, stroke=C_BLUE, sw=1.5, marker_end="arrow-blue")
    s.text(bx + 248, 175, "Offline Transpose", size=9.4, weight=600, fill=C_BLUE, anchor="middle")
    s.text(bx + 248, 199, "(u_T, dither_T)", size=8.8, weight=500, fill=INK_MUTED, family=FONT_MONO, anchor="middle")

    # Vertical arrows down: 1D Polar Transform
    s.line(bx + 106, 238, bx + 106, 314, stroke=INK_SEC, sw=1.5, marker_end="arrow")
    s.text(bx + 114, 272, "polarEval(a+b)", size=9.2, weight=600, fill=INK_SEC, family=FONT_MONO)
    s.text(bx + 114, 286, "1D row-major", size=8.8, weight=400, fill=INK_MUTED)

    s.line(bx + 390, 238, bx + 390, 314, stroke=C_TEAL, sw=1.6, marker_end="arrow-teal")
    s.text(bx + 382, 272, "polarEval(b+a)", size=9.2, weight=600, fill=C_TEAL, family=FONT_MONO, anchor="end")
    s.text(bx + 382, 286, "Warp-contiguous", size=8.8, weight=500, fill=C_TEAL, anchor="end")

    # Bottom-left: polar(vec(U))
    s.rect(bx + 18, 318, 176, 62, fill=BG, stroke=C_SLATE, sw=1.2)
    s.text(bx + 106, 344, "polar( vec(U) )", size=10.8, weight=700, fill=INK, family=FONT_MONO, anchor="middle")
    s.text(bx + 106, 364, "Requires runtime transpose", size=9.0, weight=400, fill=C_WARN, anchor="middle")

    # Bottom-right: polar(vec(U^T))
    s.rect(bx + 302, 318, 176, 62, fill=C_TEAL_BG, stroke=C_TEAL, sw=1.5)
    s.text(bx + 390, 344, "polar( vec(U^T) )", size=10.8, weight=700, fill=C_TEAL, family=FONT_MONO, anchor="middle")
    s.text(bx + 390, 364, "Exact = vec(polar(U)^T)", size=9.2, weight=600, fill=INK, family=FONT_MONO, anchor="middle")

    # Horizontal equals / transpose arrow Bottom
    s.line(bx + 194, 349, bx + 298, 349, stroke=C_TEAL, sw=1.5, dash="4,2", marker_end="arrow-teal")
    s.text(bx + 248, 341, "Transpose", size=9.2, weight=600, fill=C_TEAL, anchor="middle")
    s.text(bx + 248, 364, "EXACT EQUAL", size=8.8, weight=700, fill=C_TEAL, family=FONT_MONO, anchor="middle")

    # Separable Fubini proof summary strip
    s.rect(bx + 18, 392, bw_p - 36, 48, fill=BG, stroke=C_VIOLET, sw=1.1)
    s.text(bx + bw_p / 2, 412, "Proof Structure (Fubini Commutativity over GF(2)):", size=9.6, weight=600, fill=C_VIOLET, anchor="middle")
    s.text(bx + bw_p / 2, 429, "polarEval(a+b, flat(U)) = polar2D(a,b,U) = polar2D(b,a,U^T)  [Thm 1]", size=9.4, weight=600, fill=INK, family=FONT_MONO, anchor="middle")

    # Runtime payoff card
    s.accent_box(
        bx, 468, bw_p, 124,
        "Why This Matters on GPU (Zero Runtime Transpose)",
        [
            ("Offline transcoder transposes info_mask & dither once (0 B extra).", FONT_SANS, INK_SEC),
            ("Each warp decodes contiguous K-segments for one output neuron n.", FONT_SANS, INK_SEC),
            ("Eliminates SMEM matrix transpose & bank conflicts before DP4A.", FONT_SANS, INK_SEC),
            ("Proven for ALL (2^a, 2^b): (7,7)=128x128 & (6,8)=64x256 tiles.", FONT_MONO, C_TEAL),
        ],
        accent=C_TEAL, fill=BG, border=BORDER, line_h=17.5,
    )

    # ---------------- PANEL c ----------------
    cx, cw_p = 1092, 476
    s.panel_header(cx, 82, "c", "7-Op Carry-Free SWAR & Dual Stream", "Theorems 2–5", cw_p)

    # 32-bit Register Bit-Layout (4 packed signed INT8 lanes)
    s.rect(cx, 98, cw_p, 326, fill=BG, stroke=BORDER, sw=1.0)
    s.rect(cx, 98, cw_p, 26, fill=SURFACE_DARK, stroke=None)
    s.line(cx, 124, cx + cw_p, 124, stroke=RULE, sw=1.0)
    s.text(cx + 12, 115, "4-Lane Packed 32-Bit SWAR Register (b0 = 8q + 1 mod 256)", size=10.4, weight=600, fill=INK)

    # 4 byte cells (centered symmetrically across cx+16 .. cx+cw_p-16)
    lx0 = cx + 16
    cell_gap = 4.0
    cell_w = (cw_p - 32 - 3 * cell_gap) / 4.0
    ly = 138
    for lane_idx in range(4):
        bx_cell = lx0 + lane_idx * (cell_w + cell_gap)
        byte_num = 3 - lane_idx
        s.rect(bx_cell, ly, cell_w, 48, fill=SURFACE, stroke=BORDER, sw=1.0)
        s.text(bx_cell + cell_w / 2, ly + 15, f"Byte {byte_num} (q{byte_num})", size=9.4, weight=600, fill=INK, family=FONT_MONO, anchor="middle")
        # Bit slots: [7..2] [1: 0] [0: 1]
        sub_y = ly + 22
        sub_w = cell_w - 8
        w_hi = sub_w * 0.56
        w_b1 = sub_w * 0.22
        w_b0 = sub_w * 0.22
        sx_c = bx_cell + 4
        s.rect(sx_c, sub_y, w_hi, 19, fill=BG, stroke=RULE, sw=0.8)
        s.text(sx_c + w_hi / 2, sub_y + 13, "8q", size=8.8, weight=600, fill=INK_SEC, family=FONT_MONO, anchor="middle")
        s.rect(sx_c + w_hi, sub_y, w_b1, 19, fill=C_TEAL_BG, stroke=C_TEAL, sw=0.9)
        s.text(sx_c + w_hi + w_b1 / 2, sub_y + 13, "0", size=9.0, weight=700, fill=C_TEAL, family=FONT_MONO, anchor="middle")
        s.rect(sx_c + w_hi + w_b1, sub_y, w_b0, 19, fill=C_ORANGE_BG, stroke=C_ORANGE, sw=0.9)
        s.text(sx_c + w_hi + w_b1 + w_b0 / 2, sub_y + 13, "1", size=9.0, weight=700, fill=C_ORANGE, family=FONT_MONO, anchor="middle")

    # Legend for bit1 and bit0
    s.text(cx + 16, 202, "bit 1 = 0  (free slot for +2·ps OR)", size=9.0, weight=600, fill=C_TEAL, family=FONT_MONO)
    s.text(cx + cw_p - 16, 202, "bit 0 = 1  (strictly odd -> 0 carry)", size=9.0, weight=600, fill=C_ORANGE, family=FONT_MONO, anchor="end")

    # 3 SWAR Steps
    swar_steps = [
        (
            "Step 1: Carry-Free +2·ps Spread  [Theorem 2]",
            "pk |= (ps4 * 0x00408102u) & 0x02020202u;",
            "Bit k of ps4 lands on bit 8k+1; OR adds +2·ps with 0 carry.",
            C_TEAL,
            C_TEAL_BG,
        ),
        (
            "Step 2: 1-Mul 4-Lane Sign Mask  [Theorem 3]",
            "nl = (neg4 * 0x00204081u) & 0x01010101u;  mask = nl * 0xFFu;",
            "Expands 4 sign bits into 4 full byte masks (0xFF / 0x00).",
            C_BLUE,
            C_BLUE_BG,
        ),
        (
            "Step 3: Zero-Carry Odd Negation  [Theorem 4]",
            "out = (pk ^ mask) + nl;   // 7 PTX ops total, 0 branches",
            "Odd b_ps != 0 => (b_ps ^ 0xFF) + 1 < 256 (ZERO lane carry!).",
            C_ORANGE,
            C_ORANGE_BG,
        ),
    ]
    sy = 216
    for stitle, scode, sdesc, scol, sbg in swar_steps:
        s.rect(cx + 14, sy, cw_p - 28, 60, fill=sbg, stroke=scol, sw=1.0)
        s.rect(cx + 14, sy, 3.5, 60, fill=scol, stroke=None)
        s.text(cx + 26, sy + 16, stitle, size=9.8, weight=600, fill=INK)
        s.text(cx + 26, sy + 33, scode, size=9.5, weight=700, fill=scol, family=FONT_MONO)
        s.text(cx + 26, sy + 49, sdesc, size=9.1, weight=400, fill=INK_SEC)
        sy += 68

    # Dual-Ended Word-Aligned Lane Slice (Theorem 5)
    s.rect(cx, 440, cw_p, 152, fill=SURFACE, stroke=BORDER, sw=1.0)
    s.text(cx + 12, 459, "Dual-Ended 32-Bit Lane Slice Disjointness  [Theorem 5]", size=10.4, weight=600, fill=INK)

    # Word buffer bar
    bar_x, bar_y, bar_w, bar_h = cx + 16, 474, cw_p - 32, 36
    s.rect(bar_x, bar_y, bar_w, bar_h, fill=BG, stroke=INK, sw=1.1)
    # Forward region (Teal)
    fw_w = bar_w * 0.42
    s.rect(bar_x, bar_y, fw_w, bar_h, fill=C_TEAL_BG, stroke=C_TEAL, sw=1.2)
    s.text(bar_x + fw_w / 2, bar_y + 15, "Stream A (nf words)", size=9.4, weight=700, fill=C_TEAL, family=FONT_MONO, anchor="middle")
    s.text(bar_x + fw_w / 2, bar_y + 29, "p_fwd++  --->", size=9.2, weight=600, fill=INK, family=FONT_MONO, anchor="middle")
    # Gap
    gap_x = bar_x + fw_w
    gap_w = bar_w * 0.16
    s.rect(gap_x, bar_y, gap_w, bar_h, fill="url(#hatch-muted)", stroke=RULE, sw=0.8)
    s.rect(gap_x + gap_w / 2 - 15, bar_y + 11, 30, 14, fill=SURFACE, stroke=None)
    s.text(gap_x + gap_w / 2, bar_y + 21.5, "gap", size=8.8, weight=600, fill=INK_SEC, family=FONT_MONO, anchor="middle")
    # Backward region (Blue)
    bw_x = gap_x + gap_w
    bw_w = bar_w * 0.42
    s.rect(bw_x, bar_y, bw_w, bar_h, fill=C_BLUE_BG, stroke=C_BLUE, sw=1.2)
    s.text(bw_x + bw_w / 2, bar_y + 15, "Stream B (nb words)", size=9.4, weight=700, fill=C_BLUE, family=FONT_MONO, anchor="middle")
    s.text(bw_x + bw_w / 2, bar_y + 29, "<---  --p_bwd", size=9.2, weight=600, fill=INK, family=FONT_MONO, anchor="middle")

    # Boundary markers
    s.text(bar_x, bar_y + 50, "w_start", size=8.8, weight=600, fill=INK_SEC, family=FONT_MONO)
    s.text(bar_x + fw_w, bar_y + 50, "w_start+nf", size=8.6, weight=500, fill=C_TEAL, family=FONT_MONO, anchor="middle")
    s.text(bw_x, bar_y + 50, "w_end-nb", size=8.6, weight=500, fill=C_BLUE, family=FONT_MONO, anchor="middle")
    s.text(bar_x + bar_w, bar_y + 50, "w_end", size=8.8, weight=600, fill=INK_SEC, family=FONT_MONO, anchor="end")

    s.text(cx + 16, 548, "Invariant:  nf + nb <= w_end - w_start   ==>   i < j  (strictly disjoint)", size=9.6, weight=600, fill=INK, family=FONT_MONO)
    s.text(cx + 16, 567, "Enables 2-way ILP per warp lane with 0 pointer metadata & 0 collision.", size=9.4, weight=400, fill=INK_SEC)

    return s.build(), W, H


# =============================================================================
# FIGURE 3: Core Theory II — Persistent Stream-K & 3-Tier Multi-Symbol LUT (1600 x 600)
# =============================================================================
def build_fig3() -> tuple[str, int, int]:
    W, H = 1600, 600
    s = SvgBuilder(W, H)
    s.header(
        "Core Theory II — Persistent Stream-K Scheduling & 3-Tier Multi-Symbol LUT",
        "csrc/krt_kernels.cu  |  formal/PclqRtInvariants.lean (Theorems 6–8)",
    )

    s.line(548, 68, 548, H - 24, stroke=RULE, sw=1.0)
    s.line(1084, 68, 1084, H - 24, stroke=RULE, sw=1.0)

    # ---------------- PANEL a: Persistent Stream-K ----------------
    ax, aw = 32, 496
    s.panel_header(ax, 82, "a", "Persistent Stream-K & Barrier Reduce", "Theorems 6–8", aw)

    # Comparison box: Standard Grid vs Persistent Stream-K
    s.rect(ax, 98, aw, 168, fill=SURFACE, stroke=BORDER, sw=1.0)
    # Standard Grid
    s.text(ax + 12, 117, "Standard Grid Launch (Wave Quantization Tail Waste)", size=9.8, weight=600, fill=C_WARN)
    gx, gy, gw = ax + 12, 125, aw - 24
    # Wave 1 full (10 SM blocks)
    sm_w = gw / 10
    for i in range(10):
        s.rect(gx + i * sm_w, gy, sm_w - 2, 18, fill=C_SLATE_BG, stroke=C_SLATE, sw=0.8)
    s.rect(gx + gw / 2 - 82, gy + 2, 164, 14, fill=C_SLATE_BG, stroke=None)
    s.text(gx + gw / 2, gy + 12.5, "Wave 1: 100% SMs Active", size=8.8, weight=600, fill=INK, family=FONT_MONO, anchor="middle")
    # Wave 2 sparse (2 active + 8 idle hatched)
    gy2 = gy + 22
    for i in range(2):
        s.rect(gx + i * sm_w, gy2, sm_w - 2, 18, fill=C_ORANGE_BG, stroke=C_ORANGE, sw=0.9)
    s.rect(gx + 2 * sm_w, gy2, 8 * sm_w - 2, 18, fill="url(#hatch-warn)", stroke=C_WARN, sw=0.9, dash="3,2")
    s.rect(gx + sm_w - 18, gy2 + 2, 36, 14, fill=C_ORANGE_BG, stroke=None)
    s.text(gx + sm_w, gy2 + 12.5, "Tail", size=8.6, weight=700, fill=C_ORANGE, family=FONT_MONO, anchor="middle")
    s.rect(gx + 6 * sm_w - 118, gy2 + 2, 236, 14, fill=C_WARN_BG, stroke=None)
    s.text(gx + 6 * sm_w, gy2 + 12.5, "80% SMs IDLE (Wave Quantization Loss)", size=9.0, weight=700, fill=C_WARN, family=FONT_MONO, anchor="middle")

    # Persistent Stream-K
    s.text(ax + 12, 190, "Persistent Stream-K (G CTAs Exactly Partition W Tiles — 0% Idle)", size=9.8, weight=600, fill=C_TEAL)
    gy3 = 198
    seg_cols = [C_TEAL_BG, C_BLUE_BG, C_TEAL_BG, C_BLUE_BG, C_TEAL_BG]
    seg_bdr = [C_TEAL, C_BLUE, C_TEAL, C_BLUE, C_TEAL]
    sw5 = gw / 5
    for i in range(5):
        s.rect(gx + i * sw5, gy3, sw5 - 2, 24, fill=seg_cols[i], stroke=seg_bdr[i], sw=1.0)
        s.text(gx + i * sw5 + (sw5 - 2) / 2, gy3 + 15.5, f"CTA {i}: [wB..wE)", size=8.8, weight=600, fill=INK, family=FONT_MONO, anchor="middle")
    s.text(ax + 12, 242, "1 warp / CTA  ->  0 __syncthreads()  |  Portable across any SM count (28..170 SMs)", size=9.1, weight=500, fill=INK_SEC)
    s.text(ax + 12, 256, "Adaptive occupancy: 4 CTAs/SM (>=160 KB SMEM) or 3 CTAs/SM (<160 KB)", size=9.0, weight=400, fill=INK_MUTED, family=FONT_MONO)

    # Mathematical invariants box (explicit two-column x coordinates — no collapsed spaces)
    s.rect(ax, 278, aw, 114, fill=BG, stroke=C_VIOLET, sw=1.1)
    s.rect(ax, 278, 3.5, 114, fill=C_VIOLET, stroke=None)
    s.text(ax + 14, 297, "Lean 4 Proven Scheduling & FastDiv Invariants", size=10.4, weight=600, fill=INK)
    eq_x = ax + 146
    s.text(ax + 14, 318, "Thm 6 (Exact Cover):", size=9.1, weight=700, fill=C_TEAL, family=FONT_MONO)
    s.text(eq_x, 318, "wBegin(c)=floor(cW/G), wEnd(c)=floor((c+1)W/G)", size=9.0, weight=600, fill=C_TEAL, family=FONT_MONO)
    s.text(eq_x, 336, "wBegin(0)=0, wEnd(G-1)=W, wBegin(c+1)=wEnd(c)", size=8.9, weight=400, fill=INK_SEC, family=FONT_MONO)
    s.text(ax + 14, 356, "Thm 7 (Tile Owner):", size=9.1, weight=700, fill=C_BLUE, family=FONT_MONO)
    s.text(eq_x, 356, "c(t) = floor(((t + 1)·G - 1) / W)  in [0, G)", size=9.0, weight=600, fill=C_BLUE, family=FONT_MONO)
    s.text(ax + 14, 376, "Thm 8 (FastDiv):", size=9.1, weight=700, fill=C_VIOLET, family=FONT_MONO)
    s.text(eq_x, 376, "(u · magic) >> E  =  floor(u / d)  (0 idiv)", size=9.0, weight=600, fill=C_VIOLET, family=FONT_MONO)

    # Single-Kernel Deterministic Barrier Reduction
    s.rect(ax, 406, aw, 166, fill=SURFACE, stroke=BORDER, sw=1.0)
    s.text(ax + 12, 425, "Single-Kernel Deterministic Split-K Reduction (0 float atomicAdd)", size=10.2, weight=600, fill=INK)

    # 3 Split CTAs -> Partials -> Barrier -> Final Output
    cta_y = 440
    for i in range(3):
        cx_i = ax + 14 + i * 102
        s.rect(cx_i, cta_y, 88, 36, fill=C_TEAL_BG, stroke=C_TEAL, sw=1.0)
        s.text(cx_i + 44, cta_y + 15, f"CTA c+{i}", size=9.2, weight=700, fill=C_TEAL, family=FONT_MONO, anchor="middle")
        s.text(cx_i + 44, cta_y + 29, f"split k_{i}", size=8.8, weight=500, fill=INK_SEC, family=FONT_MONO, anchor="middle")
        s.line(cx_i + 44, cta_y + 36, cx_i + 44, cta_y + 54, stroke=INK_SEC, sw=1.1, marker_end="arrow")

    # Partials buffer
    s.rect(ax + 14, 496, 292, 30, fill=BG, stroke=C_BLUE, sw=1.0)
    s.text(ax + 160, 515, "d_sk_partials[nb, split]  +  atomicAdd(&done, 1)", size=9.1, weight=600, fill=C_BLUE, family=FONT_MONO, anchor="middle")

    # Arrow right to Last-Arriving CTA reducer
    s.line(ax + 306, 511, ax + 334, 511, stroke=C_ORANGE, sw=1.4, marker_end="arrow-orange")

    s.rect(ax + 336, 440, 146, 86, fill=C_ORANGE_BG, stroke=C_ORANGE, sw=1.2)
    s.text(ax + 409, 456, "Last CTA Only", size=9.8, weight=700, fill=C_ORANGE, anchor="middle")
    s.text(ax + 409, 472, "Fixed-order FP32", size=9.1, weight=500, fill=INK, anchor="middle")
    s.text(ax + 409, 487, "sum(split 0..S-1)", size=9.1, weight=600, fill=INK, family=FONT_MONO, anchor="middle")
    s.text(ax + 409, 502, "self-reset done=0", size=8.8, weight=500, fill=INK_SEC, family=FONT_MONO, anchor="middle")
    s.text(ax + 409, 517, "-> write BF16 out", size=8.8, weight=600, fill=C_TEAL, family=FONT_MONO, anchor="middle")

    s.text(ax + 14, 548, "Result: Bit-identical across runs, zero 2nd reduce kernel launch overhead.", size=9.4, weight=500, fill=INK_SEC)
    s.text(ax + 14, 563, "Non-split output tiles bypass partials completely (direct BF16 epilogue).", size=9.2, weight=400, fill=INK_MUTED)

    # ---------------- PANEL b: 3-Tier Auto-Tuned LUT Hierarchy ----------------
    bx, bw_p = 568, 496
    s.panel_header(bx, 82, "b", "3-Tier Auto-Tuned LUT Hierarchy", "4 Backends", bw_p)

    # 3 stacked tier cards with port indicators
    s.accent_box(
        bx, 98, bw_p, 84,
        "Tier L0: Warp-Shuffle Register LUT (Reg-L0)",
        [
            ("Top 32 short-prefix entries (5-bit peek) live in 32 lane registers", FONT_SANS, INK_SEC),
            ("Queried via __shfl_sync (guarded by __activemask() == 0xFFFFFFFF)", FONT_MONO, C_TEAL),
            ("0 SMEM requests & 0 bank conflicts on high-frequency symbols", FONT_SANS, INK),
        ],
        accent=C_TEAL, fill=C_TEAL_BG, border=C_TEAL, tag="REG FILE", line_h=15.5,
    )

    s.line(bx + 120, 182, bx + 120, 198, stroke=INK_SEC, sw=1.2, marker_end="arrow")
    s.text(bx + 128, 194, "miss (len > 5)", size=8.8, weight=500, fill=INK_MUTED, family=FONT_MONO)

    s.accent_box(
        bx, 200, bw_p, 84,
        "Tier L1: Shared Memory Fast LUT (SMEM, 4 KB)",
        [
            ("1024-entry 10-bit direct lookup (fast_w[1024] + fast_l[1024])", FONT_MONO, INK),
            ("Serves Stream A (bsA) at full SMEM bandwidth (1-cycle broadcast)", FONT_SANS, INK_SEC),
            ("Covers >99% of canonical codewords in a single unbranched read", FONT_SANS, INK_SEC),
        ],
        accent=C_BLUE, fill=C_BLUE_BG, border=C_BLUE, tag="SMEM PORT", line_h=15.5,
    )

    s.line(bx + 120, 284, bx + 120, 300, stroke=INK_SEC, sw=1.2, marker_end="arrow")
    s.text(bx + 128, 296, "Stream B offload / len > 10", size=8.8, weight=500, fill=INK_MUTED, family=FONT_MONO)

    s.accent_box(
        bx, 302, bw_p, 88,
        "Tier L1-RO: TMU / Texture Cache Dual-Port + CanonSlow",
        [
            ("Dual-Port Mode: bsA -> SMEM port  ||  bsB -> TMU/__ldg port", FONT_MONO, C_ORANGE),
            ("Splits 2-way ILP LUT pressure across independent HW pipes", FONT_SANS, INK_SEC),
            ("Rare long codewords (11..20 bits) -> CanonSlow via __ldg", FONT_SANS, INK_SEC),
        ],
        accent=C_ORANGE, fill=C_ORANGE_BG, border=C_ORANGE, tag="TMU PORT", line_h=15.5,
    )

    # 4-Backend Auto-Tuner Matrix
    s.rect(bx, 406, bw_p, 166, fill=BG, stroke=BORDER, sw=1.0)
    s.rect(bx, 406, bw_p, 26, fill=SURFACE_DARK, stroke=None)
    s.line(bx, 432, bx + bw_p, 432, stroke=RULE, sw=1.0)
    s.text(bx + 12, 423, "4 Runtime LUT Backends (20 ms Per-GPU Micro-Autotuner)", size=10.2, weight=600, fill=INK)

    modes = [
        ("0: SMEM", "bsA & bsB -> SMEM", "Baseline 4 KB SMEM", C_SLATE),
        ("1: Reg-L0+SMEM", "5b Reg -> 10b SMEM", "High-BW GPUs (H100/5090)", C_TEAL),
        ("2: L1Tex", "0 SMEM (__ldg only)", "Max occupancy / tiny SMEM", C_BLUE),
        ("3: SMEM+TMU", "bsA:SMEM | bsB:TMU", "Dual-port consumer GPUs", C_ORANGE),
    ]
    my = 450
    for idx, (mname, mpath, mtarget, mcol) in enumerate(modes):
        s.rect(bx + 12, my - 10, 8, 12, fill=mcol, stroke=None)
        s.text(bx + 26, my, mname, size=9.6, weight=700, fill=INK, family=FONT_MONO)
        s.text(bx + 158, my, mpath, size=9.3, weight=500, fill=mcol, family=FONT_MONO)
        s.text(bx + 312, my, mtarget, size=9.2, weight=400, fill=INK_SEC)
        if idx < 3:
            s.line(bx + 12, my + 9, bx + bw_p - 12, my + 9, stroke=GRID, sw=1.0)
        my += 30

    # ---------------- PANEL c: Multi-Symbol 2-Pair 10-Bit LUT ----------------
    cx, cw_p = 1104, 464
    s.panel_header(cx, 82, "c", "Multi-Symbol 2-Pair 10-Bit LUT", "0-Bit Change", cw_p)

    # Bit-buffer peek schematic
    s.rect(cx, 98, cw_p, 126, fill=SURFACE, stroke=BORDER, sw=1.0)
    s.text(cx + 12, 117, "32-Bit Lane Bit-Buffer: Single 10-Bit Peek Window", size=10.2, weight=600, fill=INK)

    # Bit cells
    bx0, by0, btot = cx + 14, 130, cw_p - 28
    w_s1 = btot * 0.30
    w_s2 = btot * 0.28
    w_pad = btot * 0.14
    w_rest = btot * 0.28

    s.rect(bx0, by0, w_s1, 38, fill=C_TEAL_BG, stroke=C_TEAL, sw=1.2)
    s.text(bx0 + w_s1 / 2, by0 + 16, "Codeword 1", size=9.4, weight=700, fill=C_TEAL, family=FONT_MONO, anchor="middle")
    s.text(bx0 + w_s1 / 2, by0 + 30, "l1 bits (pair 0)", size=8.8, weight=500, fill=INK_SEC, family=FONT_MONO, anchor="middle")

    s.rect(bx0 + w_s1, by0, w_s2, 38, fill=C_BLUE_BG, stroke=C_BLUE, sw=1.2)
    s.text(bx0 + w_s1 + w_s2 / 2, by0 + 16, "Codeword 2", size=9.4, weight=700, fill=C_BLUE, family=FONT_MONO, anchor="middle")
    s.text(bx0 + w_s1 + w_s2 / 2, by0 + 30, "l2 bits (pair 1)", size=8.8, weight=500, fill=INK_SEC, family=FONT_MONO, anchor="middle")

    s.rect(bx0 + w_s1 + w_s2, by0, w_pad, 38, fill=BG, stroke=BORDER, sw=1.0)
    s.text(bx0 + w_s1 + w_s2 + w_pad / 2, by0 + 23, "rem", size=8.8, weight=500, fill=INK_MUTED, family=FONT_MONO, anchor="middle")

    s.rect(bx0 + w_s1 + w_s2 + w_pad, by0, w_rest, 38, fill="url(#hatch-muted)", stroke=RULE, sw=1.0)
    s.rect(bx0 + w_s1 + w_s2 + w_pad + w_rest / 2 - 52, by0 + 12, 104, 14, fill=SURFACE, stroke=None)
    s.text(bx0 + w_s1 + w_s2 + w_pad + w_rest / 2, by0 + 22.5, "remaining 22 bits", size=8.8, weight=600, fill=INK_SEC, family=FONT_MONO, anchor="middle")

    # Bracket under 10-bit peek
    peek_w = w_s1 + w_s2 + w_pad
    s.polyline([(bx0, by0 + 44), (bx0, by0 + 51), (bx0 + peek_w, by0 + 51), (bx0 + peek_w, by0 + 44)], stroke=INK, sw=1.2)
    s.text(bx0 + peek_w / 2, by0 + 66, "10-bit peek = bits[31:22]  ->  1024-entry table", size=9.3, weight=600, fill=INK, family=FONT_MONO, anchor="middle")

    # Decision split arrows
    s.line(cx + cw_p / 2, 224, cx + cw_p / 2, 240, stroke=INK_SEC, sw=1.3, marker_end="arrow")

    # Fast 2-pair hit box (explicit code indent — no collapsed leading spaces)
    s.rect(cx, 242, cw_p, 118, fill=C_TEAL_BG, stroke=C_TEAL, sw=1.0)
    s.rect(cx, 242, 3.5, 118, fill=C_TEAL, stroke=None)
    s.text(cx + 14, 260, "2-Pair Fast Hit  ( l1 + l2 <= 10  &  no escape )", size=11.0, weight=600, fill=INK)
    s.text(cx + cw_p - 9, 259.5, "4 WEIGHTS / OP", size=9.0, weight=600, fill=C_TEAL, family=FONT_MONO, anchor="end")
    s.text(cx + 14, 277, "Single lookup emits 4 packed INT8 weights (1 uint32_t):", size=9.8, weight=400, fill=INK_SEC)
    s.text(cx + 26, 294, "fast_w2_val[peek] = pack_i8x4(w0, w1, w2, w3)", size=9.6, weight=600, fill=C_TEAL, family=FONT_MONO)
    s.text(cx + 26, 311, "bit_pos += fast_w2_len[peek]   // advances l1 + l2", size=9.6, weight=500, fill=INK, family=FONT_MONO)
    s.text(cx + 14, 329, "Directly feeds SWAR + DP4A in 1 LUT op (2x decode rate!)", size=9.8, weight=500, fill=INK)
    s.text(cx + 14, 346, "Zero bitstream modification required for existing checkpoints.", size=9.3, weight=400, fill=INK_SEC)

    # Fallback 1-pair / slow path box
    s.accent_box(
        cx, 374, cw_p, 96,
        "1-Pair / Canonical Fallback  ( l1 + l2 > 10 )",
        [
            ("l1 <= 10: emits pair 0 (2 weights) via standard fast_w0", FONT_MONO, C_BLUE),
            ("l1 > 10:  CanonSlow table decode + escape/raw handling", FONT_MONO, INK_SEC),
            ("Zero bitstream change: existing .pclq weights work as-is", FONT_SANS, INK),
        ],
        accent=C_BLUE, fill=BG, border=C_BLUE, dash="4,2", tag="EXACT FALLBACK", line_h=16.5,
    )

    # Bottom parity certification card
    s.rect(cx, 484, cw_p, 88, fill=SURFACE, stroke=C_VIOLET, sw=1.1)
    s.rect(cx, 484, 3.5, 88, fill=C_VIOLET, stroke=None)
    s.text(cx + 14, 504, "Bit-Exact Cross-Backend Verification (RTX 5070 Ti sm_120)", size=10.2, weight=600, fill=INK)
    s.text(cx + 14, 524, "All 8 configs: 4 LUT backends × Multi-Symbol {0, 1}", size=9.5, weight=600, fill=C_VIOLET, family=FONT_MONO)
    s.text(cx + 14, 542, "-> Max bit diff = 0.0   |   Deterministic rel_L2 = 1.65e-3", size=9.5, weight=600, fill=C_TEAL, family=FONT_MONO)
    s.text(cx + 14, 559, "Mode A (G=2/3) & Mode B (Dual-ps) verified against CPU ref.", size=9.1, weight=400, fill=INK_SEC)

    return s.build(), W, H


# =============================================================================
# FIGURE 4: Core Theory III — Option 1 Paged KV, Sparse Pruning & Q4_0 Head (1600 x 600)
# =============================================================================
def build_fig4() -> tuple[str, int, int]:
    W, H = 1600, 600
    s = SvgBuilder(W, H)
    s.header(
        "Core Theory III — Option 1 Full O(T) Paged KV, Sparse Pruning & Zero-Borrow Q4_0",
        "csrc/krt_paged_kv_attn.cuh  |  krt_rt_kv_pruner.cuh  |  Theorems 9–10",
    )

    s.line(548, 68, 548, H - 24, stroke=RULE, sw=1.0)
    s.line(1084, 68, 1084, H - 24, stroke=RULE, sw=1.0)

    # ---------------- PANEL a: Option 1 Full O(T) Paged KV ----------------
    ax, aw = 32, 496
    s.panel_header(ax, 82, "a", "Option 1 Full O(T) Paged KV & GQA", "Theorem 9", aw)

    # Logical -> Physical block table (SWA bracket cleanly above LP 2..5 so arrows connect directly LP -> PP)
    s.rect(ax, 98, aw, 150, fill=SURFACE, stroke=BORDER, sw=1.0)
    s.text(ax + 12, 116, "Logical Pages (PAGE_SIZE = 16) -> Physical Pool (0 Dense Mask)", size=10.0, weight=600, fill=INK)

    lx = ax + 14
    p_w = 56
    # SWA bracket & label above LP 2..5
    wx1 = lx + 2 * (p_w + 6)
    wx2 = lx + 5 * (p_w + 6) + p_w
    s.text((wx1 + wx2) / 2, 134, "Register SWA: t_start = max(0, cur_len - W) [Thm 9]", size=8.6, weight=600, fill=C_TEAL, family=FONT_MONO, anchor="middle")
    s.polyline([(wx1, 146), (wx1, 140), (wx2, 140), (wx2, 146)], stroke=C_TEAL, sw=1.2)

    # Logical strip
    ly = 150
    for i in range(6):
        is_in_win = i >= 2
        fcol = C_TEAL_BG if is_in_win else SURFACE_DARK
        scol = C_TEAL if is_in_win else BORDER
        s.rect(lx + i * (p_w + 6), ly, p_w, 26, fill=fcol, stroke=scol, sw=1.0)
        s.text(lx + i * (p_w + 6) + p_w / 2, ly + 17, f"LP {i}", size=9.2, weight=600, fill=INK if is_in_win else INK_MUTED, family=FONT_MONO, anchor="middle")

    # Direct mapping arrows from LP bottom (y=176) to PP top (y=204)
    py_box = 204
    phys_ids = [7, 2, 14, 5, 11, 3]
    for i in range(6):
        cx_i = lx + i * (p_w + 6) + p_w / 2
        if i >= 2:
            s.line(cx_i, ly + 26, cx_i, py_box - 2, stroke=C_BLUE, sw=1.15, marker_end="arrow-blue")
        s.rect(lx + i * (p_w + 6), py_box, p_w, 28, fill=C_BLUE_BG if i >= 2 else BG, stroke=C_BLUE if i >= 2 else RULE, sw=1.0)
        s.text(cx_i, py_box + 18, f"PP {phys_ids[i]}", size=9.2, weight=700, fill=C_BLUE if i >= 2 else INK_MUTED, family=FONT_MONO, anchor="middle")
    s.text(ax + 402, 161, "block_table", size=9.0, weight=600, fill=INK_SEC, family=FONT_MONO)
    s.text(ax + 402, 175, "[max_pages]", size=8.8, weight=400, fill=INK_MUTED, family=FONT_MONO)
    s.text(ax + 402, 215, "K/V Pages", size=9.0, weight=600, fill=C_BLUE, family=FONT_MONO)
    s.text(ax + 402, 229, "+ Scales", size=8.8, weight=400, fill=INK_MUTED, family=FONT_MONO)

    # 4 KV Dtypes exact memory footprint bars (zero-origin horizontal bar chart!)
    s.rect(ax, 262, aw, 148, fill=BG, stroke=BORDER, sw=1.0)
    s.text(ax + 12, 281, "Relative KV Footprint per Token (4 Native Paged KV Dtypes)", size=10.0, weight=600, fill=INK)
    # Open-frame axis
    bx_axis = ax + 148
    bar_max_w = 248
    s.line(bx_axis, 292, bx_axis, 396, stroke=INK, sw=1.0)
    kv_bars = [
        ("BF16 (Reference)", 1.00, "2.00 B/el (1.0x)", C_SLATE, C_SLATE, True),
        ("FP8 E4M3 + fp16 sc", 0.51, "1.02 B/el (2.0x)", C_BLUE, C_BLUE, True),
        ("INT8 Sym + fp16 sc", 0.51, "1.02 B/el (2.0x)", BG, C_BLUE, False),
        ("Q4_0 Grp-32 (sc,min)", 0.28, "0.56 B/el (3.6x)", C_TEAL, C_TEAL, True),
    ]
    by_bar = 300
    for lbl, frac, val_txt, fcol, scol, solid in kv_bars:
        s.text(bx_axis - 8, by_bar + 12, lbl, size=9.2, weight=600 if frac < 0.3 else 400, fill=INK, anchor="end")
        bw_i = bar_max_w * frac
        s.rect(bx_axis, by_bar, bw_i, 16, fill=fcol, stroke=scol, sw=1.4 if not solid else 0.8)
        s.text(bx_axis + bw_i + 8, by_bar + 12, val_txt, size=9.0, weight=600, fill=scol if solid else C_BLUE, family=FONT_MONO)
        by_bar += 24

    # 16:1 GQA Split-KV Flash Decode card
    s.accent_box(
        ax, 424, aw, 148,
        "16:1 GQA-Grouped Split-KV Flash Decode",
        [
            ("Collaboratively loads each 16-token K/V page into SMEM ONCE,", FONT_SANS, INK_SEC),
            ("reusing it across all 16 Q-heads in the same KV group (16x BW save).", FONT_SANS, INK_SEC),
            ("Splits long context across S CTAs -> online softmax partial O + LSE", FONT_MONO, INK),
            ("-> k_krt_gqa_split_combine produces exact log-sum-exp output.", FONT_MONO, C_TEAL),
            ("Exact register bounds: t_start/16 <= (cur_len - 1)/16 (Thm 9).", FONT_MONO, C_VIOLET),
        ],
        accent=C_TEAL, fill=C_TEAL_BG, border=C_TEAL, tag="16:1 REUSE", line_h=18.0,
    )

    # ---------------- PANEL b: Long-Context Sparse KV Pruner ----------------
    bx, bw_p = 568, 496
    s.panel_header(bx, 82, "b", "Long-Context 3D AABB & Centroid Pruner", "ctx >= 32K", bw_p)

    # Full O(T) page strip showing Sink + Sparse Top-K + Recent
    s.rect(bx, 98, bw_p, 114, fill=SURFACE, stroke=BORDER, sw=1.0)
    s.text(bx + 12, 117, "Full O(T) Pool Preserved in VRAM — Selective Read Active Set", size=10.0, weight=600, fill=INK)

    px0, py0 = bx + 14, 130
    # 14 page slots across 468 px
    slot_w = 31
    slot_gap = 2.6
    # 0,1 = Sink (Teal), 2..10 = Middle (4,7,9 selected Violet; others hatched muted), 11..13 = Recent (Teal)
    selected_mid = {4, 7, 9}
    for i in range(14):
        sx_i = px0 + i * (slot_w + slot_gap)
        if i <= 1 or i >= 11:
            fc, sc, tc, lb = C_TEAL_BG, C_TEAL, C_TEAL, "S" if i <= 1 else "R"
        elif i in selected_mid:
            fc, sc, tc, lb = C_VIOLET_BG, C_VIOLET, C_VIOLET, "K"
        else:
            fc, sc, tc, lb = "url(#hatch-muted)", BORDER, INK_MUTED, "·"
        s.rect(sx_i, py0, slot_w, 34, fill=fc, stroke=sc, sw=1.1)
        s.text(sx_i + slot_w / 2, py0 + 21, lb, size=10.0, weight=700, fill=tc, family=FONT_MONO, anchor="middle")

    # Legend under page strip
    s.rect(bx + 14, 178, 12, 12, fill=C_TEAL_BG, stroke=C_TEAL, sw=1.0)
    s.text(bx + 31, 188, "Pinned Sink / Recent", size=9.0, weight=500, fill=INK)
    s.rect(bx + 168, 178, 12, 12, fill=C_VIOLET_BG, stroke=C_VIOLET, sw=1.0)
    s.text(bx + 185, 188, "Top-K Active Pages", size=9.0, weight=500, fill=INK)
    s.rect(bx + 322, 178, 12, 12, fill="url(#hatch-muted)", stroke=BORDER, sw=1.0)
    s.text(bx + 339, 188, "Skipped (Kept in VRAM)", size=9.0, weight=400, fill=INK_SEC)

    # 3D Hadamard Projection & AABB Upper Bound
    s.rect(bx, 226, bw_p, 184, fill=BG, stroke=BORDER, sw=1.0)
    s.rect(bx, 226, bw_p, 26, fill=SURFACE_DARK, stroke=None)
    s.line(bx, 252, bx + bw_p, 252, stroke=RULE, sw=1.0)
    s.text(bx + 12, 243, "Per-Page Key Centroid + 3D Hadamard-Sign AABB Scoring", size=10.2, weight=600, fill=INK)

    # Left: miniature 3D AABB schematic (clean orthographic cube projection)
    ox, oy = bx + 28, 286
    # Back face
    s.rect(ox + 26, oy - 14, 78, 66, fill=C_VIOLET_BG, stroke=C_VIOLET, sw=0.9, dash="3,2")
    # Front face
    s.rect(ox, oy + 6, 78, 66, fill="none", stroke=C_VIOLET, sw=1.3)
    # Connecting edges
    s.line(ox, oy + 6, ox + 26, oy - 14, stroke=C_VIOLET, sw=1.0)
    s.line(ox + 78, oy + 6, ox + 104, oy - 14, stroke=C_VIOLET, sw=1.0)
    s.line(ox, oy + 72, ox + 26, oy + 52, stroke=C_VIOLET, sw=0.9, dash="2,2")
    s.line(ox + 78, oy + 72, ox + 104, oy + 52, stroke=C_VIOLET, sw=1.0)
    # Key points (squares) + Centroid (diamond) + Query ray
    for px_d, py_d in [(ox + 22, oy + 26), (ox + 58, oy + 18), (ox + 42, oy + 52), (ox + 68, oy + 40), (ox + 34, oy + 38)]:
        s.rect(px_d - 2.5, py_d - 2.5, 5, 5, fill=C_BLUE, stroke=None)
    # Centroid marker
    s.rect(ox + 44, oy + 32, 7, 7, fill=C_ORANGE, stroke=INK, sw=0.8)
    # Query ray + clean stacked labels under cube (zero collision with right column)
    s.line(ox - 10, oy + 78, ox + 96, oy - 6, stroke=C_TEAL, sw=1.5, marker_end="arrow-teal")
    s.text(bx + 18, oy + 93, "q3 ray (projected query)", size=8.6, weight=700, fill=C_TEAL, family=FONT_MONO)
    s.text(bx + 18, oy + 107, "AABB[6] + FP16 Centroid", size=8.6, weight=600, fill=C_VIOLET, family=FONT_MONO)

    # Right: Formulas
    fx = bx + 166
    s.text(fx, 276, "1. Deterministic 3D Projection (krt_project_key_3d):", size=9.4, weight=600, fill=INK)
    s.text(fx + 6, 293, "p_m = (1/sqrt(D)) · Sum_d (-1)^bit(d,m) · k[d]", size=9.0, weight=500, fill=C_BLUE, family=FONT_MONO)
    s.text(fx, 316, "2. Exact 3D AABB Inner-Product Upper Bound:", size=9.4, weight=600, fill=INK)
    s.text(fx + 6, 333, "UB = Sum_(i=0..2) max(q3[i]·min_i, q3[i]·max_i)", size=9.0, weight=600, fill=C_VIOLET, family=FONT_MONO)
    s.text(fx, 356, "3. Combined Score & Active Page List:", size=9.4, weight=600, fill=INK)
    s.text(fx + 6, 373, "score = dot(q_mean, centroid) + UB(q3, box)", size=9.0, weight=500, fill=C_TEAL, family=FONT_MONO)
    s.text(fx + 6, 391, "-> sorted active_pages[n_kv_heads, topk_cap]", size=8.9, weight=500, fill=INK_SEC, family=FONT_MONO)

    # Dual backend ABI box
    s.rect(bx, 424, bw_p, 148, fill=SURFACE, stroke=BORDER, sw=1.0)
    s.text(bx + 12, 444, "Unified Pruner ABI — Capability-Gated Dual Backend", size=10.2, weight=600, fill=INK)

    s.accent_box(
        bx + 12, 456, 230, 102,
        "Default: CUDA Pruner",
        [
            ("Portable sm_80 .. sm_120", FONT_MONO, C_BLUE),
            ("Runs on A100/H100/B200", FONT_SANS, INK_SEC),
            ("Zero OptiX dependency", FONT_SANS, INK_SEC),
            ("Zero launch overhead <32K", FONT_SANS, INK_SEC),
        ],
        accent=C_BLUE, fill=BG, border=C_BLUE, title_size=10.2, body_size=9.1, line_h=15.0,
    )
    s.accent_box(
        bx + 254, 456, 230, 102,
        "Optional: OptiX RT-Core",
        [
            ("#ifdef KRT_ENABLE_OPTIX", FONT_MONO, C_VIOLET),
            ("HW BVH O(log L) on RTX", FONT_SANS, INK_SEC),
            ("Incremental page BVH", FONT_SANS, INK_SEC),
            ("Auto-fallback if no RT", FONT_SANS, INK_SEC),
        ],
        accent=C_VIOLET, fill=C_VIOLET_BG, border=C_VIOLET, dash="4,2", title_size=10.2, body_size=9.1, line_h=15.0,
    )

    # ---------------- PANEL c: Zero-Borrow Q4_0 LM-Head & Speculative Verify ----------------
    cx, cw_p = 1104, 464
    s.panel_header(cx, 82, "c", "Zero-Borrow Q4_0 Head & Spec Verify", "Theorem 10", cw_p)

    # Q4_0 Offset Nibble Identity Box
    s.rect(cx, 98, cw_p, 266, fill=BG, stroke=BORDER, sw=1.0)
    s.rect(cx, 98, cw_p, 26, fill=SURFACE_DARK, stroke=None)
    s.line(cx, 124, cx + cw_p, 124, stroke=RULE, sw=1.0)
    s.text(cx + 12, 115, "Q4_0 Group-64 Zero-Borrow DP4A LM-Head  [Theorem 10]", size=10.2, weight=600, fill=INK)

    # Packed nibble schematic (1 uint32 = 8 unsigned offset nibbles)
    nx0, ny0 = cx + 14, 136
    nw = (cw_p - 28) / 8
    for i in range(8):
        col_bg = C_ORANGE_BG if i % 2 == 0 else C_TEAL_BG
        col_st = C_ORANGE if i % 2 == 0 else C_TEAL
        s.rect(nx0 + i * nw, ny0, nw - 2, 32, fill=col_bg, stroke=col_st, sw=1.0)
        s.text(nx0 + i * nw + (nw - 2) / 2, ny0 + 13, f"u{7-i}", size=9.2, weight=700, fill=INK, family=FONT_MONO, anchor="middle")
        s.text(nx0 + i * nw + (nw - 2) / 2, ny0 + 26, "4b", size=8.4, weight=500, fill=col_st, family=FONT_MONO, anchor="middle")

    s.text(cx + 14, 184, "Signed q in [-7, 7]  -->  Unsigned offset u = q + 8 in [1, 15]", size=9.6, weight=600, fill=C_ORANGE, family=FONT_MONO)

    # Exact identity box
    s.rect(cx + 14, 196, cw_p - 28, 54, fill=C_ORANGE_BG, stroke=C_ORANGE, sw=1.2)
    s.text(cx + cw_p / 2, 219, "Sum ( q_i · x_i )  =  Sum ( u_i · x_i )  -  8 · Sum ( x_i )", size=11.4, weight=700, fill=INK, family=FONT_MONO, anchor="middle")
    s.text(cx + cw_p / 2, 239, "dp4a.u32.s32(u_pack, x_pack)  ->  0 sign-ext, 0 nibble borrow", size=9.2, weight=600, fill=C_ORANGE, family=FONT_MONO, anchor="middle")

    # Footprint comparison mini bars (with crisp vertical baseline spine matching Panel a)
    s.text(cx + 14, 270, "202K-Vocab LM-Head VRAM Footprint (K = 6,656):", size=9.6, weight=600, fill=INK)
    s.line(cx + 68, 278, cx + 68, 326, stroke=INK, sw=1.0)
    # INT8 bar
    s.text(cx + 14, 294, "INT8", size=9.2, weight=600, fill=INK_SEC, family=FONT_MONO)
    s.rect(cx + 68, 282, 260, 16, fill=C_SLATE_BG, stroke=C_SLATE, sw=1.0)
    s.text(cx + 336, 294, "1.25 GiB", size=9.4, weight=600, fill=INK_SEC, family=FONT_MONO)
    # Q4_0 bar
    s.text(cx + 14, 318, "Q4_0", size=9.2, weight=700, fill=C_TEAL, family=FONT_MONO)
    s.rect(cx + 68, 306, 260 * (0.68 / 1.25), 16, fill=C_TEAL, stroke=C_TEAL, sw=1.0)
    s.text(cx + 68 + 260 * (0.68 / 1.25) + 8, 318, "0.68 GiB (1.84x smaller)", size=9.4, weight=700, fill=C_TEAL, family=FONT_MONO)
    s.text(cx + 14, 344, "+ Fused output_multiplier & softcap * tanh(x / softcap) epilogue.", size=9.2, weight=400, fill=INK_SEC)

    # Bottom Speculative Tree Verify Box
    s.rect(cx, 380, cw_p, 192, fill=SURFACE, stroke=BORDER, sw=1.0)
    s.text(cx + 12, 400, "Zero-VRAM N-gram Speculative Verification (R2 M = 2..16)", size=10.2, weight=600, fill=INK)

    # Compact draft-to-verify flow
    steps_sp = [
        ("N-gram / Prompt", "0 B VRAM Draft", C_SLATE, BG),
        ("R2 TC Verify", "M=2..16 (~1x W)", C_BLUE, C_BLUE_BG),
        ("Lossless Commit", "Exact KV Slice", C_TEAL, C_TEAL_BG),
    ]
    sx = cx + 14
    sbw = 132
    sgap = 20
    for idx, (t1, t2, col, bgc) in enumerate(steps_sp):
        s.rect(sx, 414, sbw, 46, fill=bgc, stroke=col, sw=1.1)
        s.text(sx + sbw / 2, 434, t1, size=9.6, weight=700, fill=INK, anchor="middle")
        s.text(sx + sbw / 2, 450, t2, size=8.8, weight=600, fill=col, family=FONT_MONO, anchor="middle")
        if idx < 2:
            s.line(sx + sbw, 437, sx + sbw + sgap - 2, 437, stroke=INK_SEC, sw=1.3, marker_end="arrow")
        sx += sbw + sgap

    # Token acceptance visual row
    ty_tok = 478
    s.text(cx + 14, ty_tok, "Draft:", size=9.2, weight=600, fill=INK_SEC, family=FONT_MONO)
    toks = [("t0", True), ("t1", True), ("t2", True), ("t3", False), ("bonus", True)]
    tx_i = cx + 68
    for tlbl, ok in toks:
        fc = C_TEAL_BG if ok else C_WARN_BG
        sc = C_TEAL if ok else C_WARN
        st = "PASS" if ok else "REJ"
        if tlbl == "bonus":
            fc, sc, st = C_ORANGE_BG, C_ORANGE, "NEW"
        s.rect(tx_i, ty_tok - 12, 68, 30, fill=fc, stroke=sc, sw=1.0, dash=None if ok else "3,2")
        s.text(tx_i + 34, ty_tok, tlbl, size=9.2, weight=700, fill=INK, family=FONT_MONO, anchor="middle")
        s.text(tx_i + 34, ty_tok + 13, st, size=8.2, weight=700, fill=sc, family=FONT_MONO, anchor="middle")
        tx_i += 76

    s.text(cx + 14, 524, "Tree-Mask Paged Attention verifies M candidate tokens in 1 pass.", size=9.3, weight=400, fill=INK_SEC)
    s.text(cx + 14, 542, "Greedy & rejection sampling match M=1 base distribution exactly.", size=9.3, weight=500, fill=C_TEAL)
    s.text(cx + 14, 559, "100% CUDA Graph capturable via krt_engine_forward_batch.", size=9.1, weight=400, fill=INK_MUTED, family=FONT_MONO)

    return s.build(), W, H


# ==============================================================================
# FIGURE 5: v1 -> v5 Single-GPU 30B Inference Throughput Progression (1x3)
# ==============================================================================
def build_fig5() -> tuple[str, int, int]:
    data_path = OUT_DIR / "v1_to_v5_bench_5070ti.json"
    raw = json.loads(data_path.read_text(encoding="utf-8"))
    vs = raw["versions"]

    W, H = 1600, 560
    s = SvgBuilder(W, H)

    # Monochrome-first + CVD-safe Okabe-Ito / Paul Tol muted accents
    C_V1 = "#A4ADB8"
    C_V2 = "#7E8896"
    C_V3 = "#5C6670"
    C_V4 = C_BLUE
    C_V5_4B = C_TEAL
    C_V5_2B = C_VIOLET

    order = [
        ("v1", "v1", "PyTorch", C_V1),
        ("v2", "v2", "C++ G2", C_V2),
        ("v3", "v3", "Full O(T)", C_V3),
        ("v4", "v4", "NP4P1", C_V4),
        ("v5_4b", "v5", "0-Stack", C_V5_4B),
        ("v5_2b", "v5 (2b)", "ZP4 2b", C_V5_2B),
    ]

    # Top title (light weight) + compact right hardware tag
    s.text(
        36, 33,
        "Kumiko Runtime (krt) v1–v5 Single-GPU 30B Inference Throughput Progression",
        size=20.5, weight=300, fill=INK, family=FONT_TITLE,
    )
    s.text(
        W - 36, 31,
        "RTX 5070 Ti (16 GB) · Muse-Glimmer-1.5-30B-PCLQ (52L)",
        size=9.4, weight=400, fill=INK_MUTED, family=FONT_MONO, anchor="end",
    )
    s.line(36, 45, W - 36, 45, stroke=RULE, sw=1.0)

    # Shared compact top legend strip (version colors + solid/outlined/spill dual encoding)
    ly = 65
    lx = 36
    ver_legend = [
        ("v1 (4b)", C_V1),
        ("v2 (4b)", C_V2),
        ("v3 (4b)", C_V3),
        ("v4 (4b)", C_V4),
        ("v5 (4b)", C_V5_4B),
        ("v5 (2b ZP4)", C_V5_2B),
    ]
    for lbl, col in ver_legend:
        s.rect(lx, ly - 9, 11, 11, fill=col, stroke=col, sw=0.8)
        s.text(lx + 16, ly, lbl, size=9.2, weight=600 if col in (C_V4, C_V5_4B, C_V5_2B) else 400, fill=INK, family=FONT_SANS)
        lx += 78 if len(lbl) <= 8 else 102

    # Right-side dual-encoding key
    s.line(lx + 8, ly - 11, lx + 8, ly + 4, stroke=RULE, sw=1.0)
    rx_k = lx + 24
    s.rect(rx_k, ly - 9, 11, 11, fill=C_V3, stroke=C_V3, sw=0.8)
    s.text(rx_k + 16, ly, "Primary (@128 / Best Greedy / M=1,024)", size=9.0, weight=500, fill=INK_SEC)
    rx_k += 252
    s.rect(rx_k, ly - 9, 11, 11, fill=BG, stroke=C_V3, sw=1.8)
    s.text(rx_k + 16, ly, "Long-Ctx (@12K / M=12,288)", size=9.0, weight=500, fill=INK_SEC)
    rx_k += 186
    s.rect(rx_k, ly - 9, 11, 11, fill="url(#hatch-warn)", stroke=C_WARN, sw=1.1, dash="2,1.5")
    s.text(rx_k + 16, ly, "WDDM Spillover", size=9.0, weight=500, fill=C_WARN)

    s.line(36, 80, W - 36, 80, stroke=GRID, sw=1.0)

    # Panel geometry (1x3 horizontal band)
    panels = [
        (36, 490, "a", "Pure M=1 Decode (CUDA Graph)", "tok/s", 55.0, [0, 10, 20, 30, 40, 50]),
        (555, 490, "b", "Code-Refactor Decode (192 tok, 100% Exact)", "tok/s", 215.0, [0, 50, 100, 150, 200]),
        (1074, 490, "c", "Prefill Throughput (M=1,024 vs M=12,288)", "tok/s", 2700.0, [0, 500, 1000, 1500, 2000, 2500]),
    ]

    y_top = 152.0
    y_bot = 502.0
    plot_h = y_bot - y_top

    def make_yp(y_max: float):
        return lambda val: y_bot - (val / y_max) * plot_h

    for p_idx, (px, pw, letter, title, unit, y_max, y_ticks) in enumerate(panels):
        yp = make_yp(y_max)

        # Panel header
        s.text(px, 106, letter, size=14.5, weight=700, fill=INK, family=FONT_SANS)
        s.text(px + 17, 106, title, size=11.4, weight=600, fill=INK, family=FONT_SANS)
        s.text(px + pw, 106, f"{unit} (higher is better)", size=8.6, weight=400, fill=INK_MUTED, family=FONT_MONO, anchor="end")

        x0 = px + 54.0
        x1 = px + pw - 8.0

        # Group centers (5 iso-bitrate 4.00 bpw + dashed divider + 1 2.00 bpw)
        cxs = [x0 + 34.0 + i * 68.0 for i in range(5)] + [x0 + 388.0]
        x_div = x0 + 346.0

        # Subtle regime tint behind 2.00 bpw column + dashed regime divider
        s.rect(x_div, y_top - 22, x1 - x_div, plot_h + 22, fill=SURFACE, stroke=None)
        s.line(x_div, y_top - 22, x_div, y_bot, stroke="#9AA3AE", sw=1.1, dash="4,3")

        # Regime labels above plot
        s.text((x0 + x_div) / 2.0, y_top - 10, "4.00 bpw (iso-bitrate)", size=8.5, weight=600, fill=INK_MUTED, family=FONT_MONO, anchor="middle")
        s.text((x_div + x1) / 2.0, y_top - 10, "2.00 bpw", size=8.5, weight=700, fill=C_V5_2B, family=FONT_MONO, anchor="middle")

        # Horizontal gridlines + outward ticks
        for tv in y_ticks:
            ty = yp(tv)
            if tv > 0:
                s.line(x0, ty, x1, ty, stroke=GRID, sw=0.9)
            s.line(x0 - 4.5, ty, x0, ty, stroke=INK, sw=1.0)
            tlbl = f"{tv:,}" if tv >= 1000 else str(tv)
            s.text(x0 - 8, ty + 3.2, tlbl, size=8.8, weight=400, fill=INK_SEC, family=FONT_MONO, anchor="end")

        # Open-frame axes (left + bottom spines only)
        s.line(x0, y_top - 4, x0, y_bot, stroke=INK, sw=1.1)
        s.line(x0, y_bot, x1, y_bot, stroke=INK, sw=1.1)

        # Panel-specific bars
        if p_idx == 0:
            # Panel a: Pure M=1 Decode (@128 solid vs @12,288 outlined)
            bw = 21.0
            v1_base = vs["v1"]["decode_m1_128_tok_s"]
            for i, (key, lbl, sub, col) in enumerate(order):
                rec = vs[key]
                cx = cxs[i]
                v_short = rec["decode_m1_128_tok_s"]
                v_long = rec["decode_m1_12288_tok_s"]

                # Solid bar (@128)
                h1 = (v_short / y_max) * plot_h
                y1 = y_bot - h1
                s.rect(cx - bw - 2.0, y1, bw, h1, fill=col, stroke=col, sw=0.9)
                s.text(cx - bw / 2.0 - 3.0, y1 - 5.5, f"{v_short:.1f}", size=8.5, weight=700, fill=INK if i >= 3 else INK_SEC, family=FONT_MONO, anchor="middle")

                # Outlined bar (@12,288) or WDDM spill marker
                if v_long is None:
                    sh = 14.0
                    s.rect(cx + 2.0, y_bot - sh, bw, sh, fill="url(#hatch-warn)", stroke=C_WARN, sw=1.1, dash="2,1.5")
                    s.text(cx + bw / 2.0 + 3.0, y_bot - sh - 5.0, "spill", size=8.0, weight=600, fill=C_WARN, family=FONT_MONO, anchor="middle")
                else:
                    h2 = (v_long / y_max) * plot_h
                    y2 = y_bot - h2
                    s.rect(cx + 2.0, y2, bw, h2, fill=BG, stroke=col, sw=1.7)
                    s.text(cx + bw / 2.0 + 3.0, y2 - 5.5, f"{v_long:.1f}", size=8.3, weight=500, fill=INK_SEC, family=FONT_MONO, anchor="middle")

                # Speedup badge vs v1 above key milestones (v2, v4, v5 4b, v5 2b)
                if key in ("v2", "v4", "v5_4b", "v5_2b"):
                    mult = v_short / v1_base
                    bx = cx - bw / 2.0 - 3.0
                    bg_chip = SURFACE if key == "v5_2b" else BG
                    s.rect(bx - 16.0, y1 - 27.5, 32.0, 11.5, fill=bg_chip, stroke=None)
                    s.text(bx, y1 - 18.5, f"{mult:.1f}x", size=8.4, weight=700, fill=col, family=FONT_MONO, anchor="middle")

                # X-axis tick + labels
                s.line(cx, y_bot, cx, y_bot + 4.0, stroke=INK, sw=0.9)
                s.text(cx, y_bot + 17.5, lbl, size=9.4, weight=700 if i >= 3 else 500, fill=INK if i >= 3 else INK_SEC, family=FONT_SANS, anchor="middle")
                s.text(cx, y_bot + 31.0, sub, size=8.2, weight=400, fill=INK_MUTED, family=FONT_MONO, anchor="middle")

        elif p_idx == 1:
            # Panel b: Code-Refactor 192-tok Exact Greedy Decode
            bw = 36.0
            v1_base = vs["v1"]["code_edit_best_tok_s"]
            mode_tags = {
                "v1": "M=1 only",
                "v2": "M=1 best",
                "v3": "M=1 best",
                "v4": "Spec M<=8",
                "v5_4b": "TC Spec",
                "v5_2b": "ZP4 Spec",
            }
            for i, (key, lbl, _sub, col) in enumerate(order):
                rec = vs[key]
                cx = cxs[i]
                val = rec["code_edit_best_tok_s"]
                h1 = (val / y_max) * plot_h
                y1 = y_bot - h1
                s.rect(cx - bw / 2.0, y1, bw, h1, fill=col, stroke=col, sw=0.9)
                s.text(cx, y1 - 5.5, f"{val:.1f}", size=8.8, weight=700, fill=INK if i >= 3 else INK_SEC, family=FONT_MONO, anchor="middle")
                if key in ("v2", "v4", "v5_4b", "v5_2b"):
                    mult = val / v1_base
                    ms = f"{mult:.0f}x" if mult >= 10 else f"{mult:.1f}x"
                    bg_chip = SURFACE if key == "v5_2b" else BG
                    s.rect(cx - 16.0, y1 - 28.0, 32.0, 11.5, fill=bg_chip, stroke=None)
                    s.text(cx, y1 - 19.0, ms, size=8.5, weight=700, fill=col, family=FONT_MONO, anchor="middle")

                s.line(cx, y_bot, cx, y_bot + 4.0, stroke=INK, sw=0.9)
                s.text(cx, y_bot + 17.5, lbl, size=9.4, weight=700 if i >= 3 else 500, fill=INK if i >= 3 else INK_SEC, family=FONT_SANS, anchor="middle")
                s.text(cx, y_bot + 31.0, mode_tags[key], size=8.2, weight=400, fill=INK_MUTED, family=FONT_MONO, anchor="middle")

        else:
            # Panel c: Prefill Throughput (M=1,024 solid vs M=12,288 outlined)
            bw = 21.0
            for i, (key, lbl, sub, col) in enumerate(order):
                rec = vs[key]
                cx = cxs[i]
                v_1k = rec["prefill_1024_tok_s"]
                v_12k = rec["prefill_12288_tok_s"]
                is_spill = bool(rec.get("prefill_12288_wddm_spill", False))

                # Solid bar (M=1,024)
                h1 = (v_1k / y_max) * plot_h
                y1 = y_bot - h1
                s.rect(cx - bw - 2.0, y1, bw, h1, fill=col, stroke=col, sw=0.9)
                s.text(cx - bw / 2.0 - 3.5, y1 - 5.5, f"{round(v_1k)}", size=8.4, weight=700, fill=INK if i >= 3 else INK_SEC, family=FONT_MONO, anchor="middle")

                # Outlined bar (M=12,288)
                h2 = max((v_12k / y_max) * plot_h, 5.0)
                y2 = y_bot - h2
                if is_spill:
                    s.rect(cx + 2.0, y2, bw, h2, fill="url(#hatch-warn)", stroke=C_WARN, sw=1.1, dash="2,1.5")
                    s.text(cx + bw / 2.0 + 3.5, y2 - 5.5, f"{round(v_12k)}", size=8.3, weight=700, fill=C_WARN, family=FONT_MONO, anchor="middle")
                    s.text(cx + bw / 2.0 + 3.5, y2 - 17.0, "spill", size=7.9, weight=600, fill=C_WARN, family=FONT_MONO, anchor="middle")
                else:
                    s.rect(cx + 2.0, y2, bw, h2, fill=BG, stroke=col, sw=1.7)
                    s.text(cx + bw / 2.0 + 3.5, y2 - 5.5, f"{round(v_12k)}", size=8.2, weight=500, fill=INK_SEC, family=FONT_MONO, anchor="middle")

                # Speedup badge vs v1 for v4 & v5 on M=1,024 (uniform anchor across all panels)
                if key in ("v4", "v5_4b", "v5_2b"):
                    mult = v_1k / vs["v1"]["prefill_1024_tok_s"]
                    bx = cx - bw / 2.0 - 3.5
                    bg_chip = SURFACE if key == "v5_2b" else BG
                    s.rect(bx - 16.0, y1 - 27.5, 32.0, 11.5, fill=bg_chip, stroke=None)
                    s.text(bx, y1 - 18.5, f"{mult:.1f}x", size=8.4, weight=700, fill=col, family=FONT_MONO, anchor="middle")

                s.line(cx, y_bot, cx, y_bot + 4.0, stroke=INK, sw=0.9)
                s.text(cx, y_bot + 17.5, lbl, size=9.4, weight=700 if i >= 3 else 500, fill=INK if i >= 3 else INK_SEC, family=FONT_SANS, anchor="middle")
                s.text(cx, y_bot + 31.0, sub, size=8.2, weight=400, fill=INK_MUTED, family=FONT_MONO, anchor="middle")

        # Subtle vertical divider between panels
        if p_idx < 2:
            div_x = px + pw + 14.5
            s.line(div_x, 92, div_x, H - 18, stroke=GRID, sw=1.0)

    return s.build(), W, H


def render_png_cpu(svg_path: Path, png_path: Path, width: int, height: int) -> None:
    candidates = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    ]
    browser = next((p for p in candidates if p.exists()), None)
    if browser is None:
        raise FileNotFoundError("Chrome or Edge not found for headless 2x PNG rendering")

    svg_text = svg_path.read_text(encoding="utf-8")
    html_doc = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8"/>'
        f"<style>html,body{{margin:0;padding:0;width:{width}px;height:{height}px;"
        f"overflow:hidden;background:#FFFFFF;}}svg{{display:block;width:{width}px;height:{height}px;}}</style>"
        f"</head><body>{svg_text}</body></html>"
    )
    with tempfile.TemporaryDirectory() as td:
        html_path = Path(td) / "fig.html"
        html_path.write_text(html_doc, encoding="utf-8")
        subprocess.run(
            [
                str(browser),
                "--headless=new",
                "--disable-gpu",
                "--disable-lcd-text",
                "--hide-scrollbars",
                f"--window-size={width},{height}",
                "--force-device-scale-factor=2",
                f"--screenshot={png_path}",
                html_path.as_uri(),
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate Kumiko Runtime publication figures (SVG + 2x CPU PNG).")
    ap.add_argument("--only", type=str, default=None, help="Optional comma-separated figure keys (fig1..fig5)")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    specs = [
        ("fig1", "fig1_overall_architecture", build_fig1),
        ("fig2", "fig2_pclq_polar_swar_theory", build_fig2),
        ("fig3", "fig3_streamk_lut_theory", build_fig3),
        ("fig4", "fig4_paged_kv_spec_q4_theory", build_fig4),
        ("fig5", "fig5_v1_to_v5_speed_progression", build_fig5),
    ]
    only_set = {k.strip() for k in args.only.split(",") if k.strip()} if args.only else None
    for key, stem, builder in specs:
        if only_set and key not in only_set:
            continue
        svg_text, w, h = builder()
        svg_path = OUT_DIR / f"{stem}.svg"
        png_path = OUT_DIR / f"{stem}.png"
        svg_path.write_text(svg_text, encoding="utf-8")
        render_png_cpu(svg_path, png_path, w, h)
        print(f"[OK] {stem}: SVG ({svg_path.stat().st_size:,} B) + 2x PNG ({png_path.stat().st_size:,} B) [{w*2}x{h*2}]")


if __name__ == "__main__":
    main()
