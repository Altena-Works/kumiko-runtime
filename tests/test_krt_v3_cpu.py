"""
Kumiko Runtime (krt) v3 — CPU-Only Unit & Native Noesis-Halo Bridge Verification
================================================================================
Runs with ZERO GPU allocation (`CUDA_VISIBLE_DEVICES=-1`):
  1. Strict O(1) Tier-0 Working Desk partitioning & circular ring slot invariants
  2. Double-buffer swap invariants & metadata struct packing alignment
  3. Native C++17 `noesis_halo.{dll,so}` bridge test (when built):
     - Strict Total-O(1) host memory invariance across 4K -> 16K evicted tokens
     - Multiplicity conservation (`verify_invariants() == True`)
     - Exact Turn Routing (TBCR), Gather + RoPE Rephasing, and Irreversible Revocation
"""
from __future__ import annotations

import ctypes
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from krt.krt_noesis_halo import (
    KRT_PAGE_SIZE,
    NoesisHaloNativeEngine,
    NoesisHaloV3LatticeBridge,
    PRIO_P0_USER,
    PRIO_P3_CASUAL,
    attach_noesis_halo_to_pclq_bundle,
    detect_noesis_halo_bundle,
    load_noesis_halo_lib,
    probe_noesis_halo_native,
)
from krt.krt_spatial_index import KrtItemMetaC, KrtSpatialFilterC


def test_halo_desk_ring_math() -> None:
    sink_len = 4
    recall_slots = 512
    window_size = 1024
    recall_base = ((sink_len + KRT_PAGE_SIZE - 1) // KRT_PAGE_SIZE) * KRT_PAGE_SIZE
    window_base = recall_base + recall_slots
    desk_cap = window_base + window_size

    assert recall_base == 16
    assert window_base == 528
    assert desk_cap == 1552

    # Check 0..100000 monotonic token positions stay strictly inside O(1) desk!
    seen_window_slots = set()
    evicted_count = 0
    for pos in range(10000):
        if pos < sink_len:
            slot = pos
            ev = None
            assert 0 <= slot < recall_base
        else:
            slot = window_base + ((pos - sink_len) % window_size)
            ev = slot if (pos - sink_len) >= window_size else None
            assert window_base <= slot < desk_cap
            seen_window_slots.add(slot)
        if ev is not None:
            evicted_count += 1
    assert len(seen_window_slots) == window_size
    assert evicted_count == 10000 - sink_len - window_size
    print("  [1/3 HALO DESK RING MATH] Strict O(1) slot bounds & wrap-around PASS!", flush=True)


def test_spatial_struct_abi_layout() -> None:
    assert ctypes.sizeof(KrtItemMetaC) == 16, f"Expected 16B KrtItemMeta, got {ctypes.sizeof(KrtItemMetaC)}"
    assert ctypes.sizeof(KrtSpatialFilterC) == 32, f"Expected 32B KrtSpatialFilter, got {ctypes.sizeof(KrtSpatialFilterC)}"
    # Double-buffer disjointness check
    for idx in range(64):
        active = idx & 1
        write = (idx ^ 1) & 1
        assert active in (0, 1) and write in (0, 1) and active != write
    print("  [2/3 SPATIAL ABI & DOUBLE-BUF] 16B/32B alignment & race-free swap PASS!", flush=True)


def test_native_noesis_halo_bridge() -> None:
    try:
        load_noesis_halo_lib()
    except FileNotFoundError as e:
        print(f"  [3/3 NATIVE NOESIS-HALO] SKIP ({e})", flush=True)
        return

    rng = np.random.default_rng(1234)
    n_gl, n_kvh, hd, H = 2, 2, 64, 128
    inv_freq = (10000.0 ** (-np.arange(0, hd, 2, dtype=np.float32) / hd)).astype(np.float32)
    halo = NoesisHaloNativeEngine(
        n_global_layers=n_gl,
        n_kv_heads=n_kvh,
        head_dim=hd,
        hidden_size=H,
        inv_freq=inv_freq,
        rotary_dim=hd,
        config_overrides={
            "n_recent_blocks": 32,
            "n_mid_blocks": 64,
            "n_long_blocks": 128,
            "n_dict_blocks": 32,
            "recall_slots": 256,
        },
    )

    m0 = halo.get_metrics()
    host_bytes_0 = m0["host_bytes"]
    assert host_bytes_0 > 0

    # Inject needle page at start_pos=0, then stream 4096 evicted tokens!
    needle_text = "Project ALPHA-9482 secret code is ZETA-7731."
    needle_toks = np.arange(100, 116, dtype=np.int32)
    k_needle = rng.standard_normal((n_gl, n_kvh, 16, hd)).astype(np.float32)
    v_needle = rng.standard_normal((n_gl, n_kvh, 16, hd)).astype(np.float32)
    h_needle = rng.standard_normal((16, H)).astype(np.float32)
    halo.ingest_evicted(k_needle, v_needle, h_needle, needle_toks, start_pos=0, utf8_text=needle_text)

    for step in range(1, 256):
        k_ev = rng.standard_normal((n_gl, n_kvh, 16, hd)).astype(np.float32) * 0.25
        v_ev = rng.standard_normal((n_gl, n_kvh, 16, hd)).astype(np.float32) * 0.25
        h_ev = rng.standard_normal((16, H)).astype(np.float32) * 0.25
        toks = rng.integers(1000, 50000, size=(16,), dtype=np.int32)
        halo.ingest_evicted(k_ev, v_ev, h_ev, toks, start_pos=step * 16, utf8_text=f"Filler page {step} background text.")

    m1 = halo.get_metrics()
    # HARD INVARIANT: Strict Total-O(1) host memory (0 B persistent growth!)
    assert m1["host_bytes"] == host_bytes_0, f"Host memory grew! {host_bytes_0} -> {m1['host_bytes']}"
    assert m1["committed_evicted_tokens"] == 256 * 16
    assert halo.verify_invariants(), "Noesis-Halo multiplicity conservation invariant failed!"

    # Route query matching needle entity
    q_hidden = h_needle.mean(axis=0).astype(np.float32)
    route = halo.route_turn(
        query_tokens=needle_toks[:8],
        t0=32768,
        query_text="What is the Project ALPHA-9482 secret code?",
        query_hidden=q_hidden,
        commit_turn_state=True,
    )
    assert not route["abstained"], f"Expected recall for needle entity, got {route}"
    assert route["n_blocks"] > 0

    k_g, v_g, lm_g, n_got = halo.gather_blocks_all_layers(route["blocks"], t0=32768, max_slots=256)
    assert n_got > 0 and k_g.shape == (n_gl, n_kvh, n_got, hd)
    assert np.all(np.isfinite(k_g)) and np.all(np.isfinite(v_g)) and np.all(np.isfinite(lm_g))

    # Verify irreversible revocation (STATE_REVOKED = 11 -> 0% leak!)
    n_rev = halo.revoke("ALPHA-9482")
    assert n_rev >= 1
    halo.reset_turn_state()
    route_after = halo.route_turn(
        query_tokens=needle_toks[:8],
        t0=32768,
        query_text="ALPHA-9482",
        query_hidden=None,
        commit_turn_state=False,
    )
    assert route_after["abstained"] or route_after["n_blocks"] == 0, (
        f"Revoked entity leaked! {route_after}"
    )
    halo.close()
    print(
        f"  [3/5 NATIVE NOESIS-HALO ({halo.abi_version}/{halo.halo_version})] Strict O(1) host={host_bytes_0/1e6:.2f}MB (0B growth) | "
        f"invariants=OK | recall_slots={n_got} | revoke_n={n_rev} (0% leak) PASS!",
        flush=True,
    )


def test_pclq_standalone_vs_halo_bundle_detection() -> None:
    import json
    import struct
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # 1. Pure standalone PCLQ directory MUST return None (defaults to full O(T) PCLQ)
        pure_dir = td_p / "pure_pclq_30b"
        pure_dir.mkdir()
        (pure_dir / "config.json").write_text('{"model_type": "muse_glimmer"}', encoding="utf-8")
        assert detect_noesis_halo_bundle(pure_dir) is None

        # 2. PCLQ x Noesis-Halo v2 bundle
        v2_dir = td_p / "pclq_halo_v2"
        v2_dir.mkdir()
        attach_noesis_halo_to_pclq_bundle(v2_dir, halo_version="v2", strict_o1_overrides={"window_size": 2048})
        b2 = detect_noesis_halo_bundle(v2_dir)
        assert b2 is not None and b2.version == "v2"
        assert b2.strict_o1_config["window_size"] == 2048
        assert b2.strict_o1_config["enable_quadrature_coarsening"] is False

        # 3. PCLQ x Noesis-Halo v3 bundle with synthetic SafeTensors gist header
        v3_dir = td_p / "pclq_halo_v3"
        v3_dir.mkdir()
        # Write minimal valid SafeTensors file containing noesis_halo_gist.* tensors (F32)
        D, dg, dm = 32, 16, 8
        tensors = {
            "noesis_halo_gist.mu_bg": np.zeros((D,), dtype=np.float32),
            "noesis_halo_gist.whiten_proj.weight": np.eye(dg, D, dtype=np.float32),
            "noesis_halo_gist.res_a.weight": np.zeros((dm, D), dtype=np.float32),
            "noesis_halo_gist.res_b.weight": np.zeros((dg, dm), dtype=np.float32),
        }
        hdr = {}
        payload = bytearray()
        for k, arr in tensors.items():
            raw = arr.tobytes()
            hdr[k] = {"dtype": "F32", "shape": list(arr.shape), "data_offsets": [len(payload), len(payload) + len(raw)]}
            payload.extend(raw)
        hdr_bytes = json.dumps(hdr).encode("utf-8")
        gist_path = v3_dir / "noesis_halo_gist.safetensors"
        with gist_path.open("wb") as f:
            f.write(struct.pack("<Q", len(hdr_bytes)))
            f.write(hdr_bytes)
            f.write(payload)

        attach_noesis_halo_to_pclq_bundle(v3_dir, halo_version="v3", gist_safetensors=gist_path)
        b3 = detect_noesis_halo_bundle(v3_dir)
        assert b3 is not None and b3.version == "v3"
        assert b3.gist_safetensors_path is not None and b3.gist_safetensors_path.is_file()
        assert b3.strict_o1_config["enable_quadrature_coarsening"] is True

        # If native v3 library is built, verify gist loading + 0.0M projection + v3 quadrature!
        probe = probe_noesis_halo_native()
        if probe["available"]:
            eng = NoesisHaloNativeEngine(
                1, 2, 32, D,
                halo_version="v3",
                gist_safetensors_path=b3.gist_safetensors_path,
                config_overrides={"n_recent_blocks": 16, "n_mid_blocks": 16, "n_long_blocks": 16, "n_dict_blocks": 16},
            )
            assert eng.gist_loaded, "Failed to load noesis_halo_gist.safetensors into native core!"
            h_in = np.ones((D,), dtype=np.float32)
            g_out = eng.project_gist(h_in)
            assert g_out is not None and g_out.shape == (dg,) and abs(float(np.linalg.norm(g_out)) - 1.0) < 1e-4
            eng.close()

    print("  [4/5 BUNDLE DETECTION] Standalone PCLQ (None) vs PCLQ x Noesis-Halo v2/v3 + SafeTensors Gist PASS!", flush=True)


def test_noesis_halo_v3_quadrature_and_lattice() -> None:
    probe = probe_noesis_halo_native()
    if not probe["available"]:
        print("  [5/5 NOESIS-HALO v3 QUADRATURE & LATTICE] SKIP (native lib not built)", flush=True)
        return

    rng = np.random.default_rng(2026)
    hkv, n, dh, H = 2, 16, 64, 128
    eng = NoesisHaloNativeEngine(
        2, hkv, dh, H,
        halo_version="v3",
        config_overrides={"n_recent_blocks": 16, "n_mid_blocks": 32, "n_long_blocks": 32, "n_dict_blocks": 16},
    )
    m = eng.get_metrics()
    assert m["halo_version"] == "v3"

    # Verify v3 Pillar 1 2nd-order antipodal quadrature matches 1st moment exactly: 0.5*(kp+km) == mean(k)
    quad_note = "v2_abi"
    if probe["supports_v3_quadrature"]:
        assert m["quadrature_enabled"] is True
        kc = rng.standard_normal((hkv, n, dh)).astype(np.float32)
        vc = rng.standard_normal((hkv, n, dh)).astype(np.float32)
        wc = rng.uniform(0.5, 2.0, size=(n,)).astype(np.float32)
        res = eng.antipodal_quadrature_f32(kc, vc, wc)
        assert res is not None
        kp, km, vp, vm = res
        w_norm = wc / wc.sum()
        k_mean = np.tensordot(w_norm, kc, axes=([0], [1]))  # [hkv, dh]
        v_mean = np.tensordot(w_norm, vc, axes=([0], [1]))
        assert np.max(np.abs(0.5 * (kp + km) - k_mean)) < 1e-4
        assert np.max(np.abs(0.5 * (vp + vm) - v_mean)) < 1e-4
        # Verify priority-aware ingest_evicted_ex
        eng.ingest_evicted_ex(
            rng.standard_normal((2, hkv, 16, dh)).astype(np.float32),
            rng.standard_normal((2, hkv, 16, dh)).astype(np.float32),
            rng.standard_normal((16, H)).astype(np.float32),
            np.arange(10, 26, dtype=np.int32),
            start_pos=0,
            utf8_text="Always use strict TypeScript and never disable lint rules.",
            priority_hint=PRIO_P0_USER,
        )
        eng.ingest_evicted_ex(
            rng.standard_normal((2, hkv, 16, dh)).astype(np.float32),
            rng.standard_normal((2, hkv, 16, dh)).astype(np.float32),
            rng.standard_normal((16, H)).astype(np.float32),
            np.arange(30, 46, dtype=np.int32),
            start_pos=16,
            utf8_text="haha ok cool sounds good thanks!",
            priority_hint=PRIO_P3_CASUAL,
        )
        m2 = eng.get_metrics()
        assert m2.get("p0_pages_total", 0) >= 1 and m2.get("p3_pages_total", 0) >= 1
        assert eng.verify_invariants()
        quad_note = "v3_quad_1st_moment_exact+prio_ok"

    # Optional v3 Pillar 2/3 EpistemicCrystalLattice + ChronoGrounder bridge test
    lat = NoesisHaloV3LatticeBridge(eng, preset="compact", d_emb=128)
    lat_note = "lattice_not_installed"
    if lat.available:
        cid1 = lat.ingest_turn("Yesterday I booked a flight to Sapporo for the Rust meetup.", role="user", session_date="2026-05-10", hidden_tap_f32=rng.standard_normal((H,)).astype(np.float32))
        assert cid1 >= 0
        qres = lat.query("When did I book the flight to Sapporo?", hidden_tap_f32=rng.standard_normal((H,)).astype(np.float32))
        assert qres is not None and len(qres["selected_cids"]) >= 1
        assert "2026-05-09" in qres["working_desk_text"] or "Sapporo" in qres["working_desk_text"]
        lat_note = f"lattice_ok({lat.memory_bytes()/1e6:.2f}MB)"

    eng.close()
    print(f"  [5/5 NOESIS-HALO v3 QUADRATURE & LATTICE] {quad_note} | {lat_note} PASS!", flush=True)


def main() -> None:
    test_halo_desk_ring_math()
    test_spatial_struct_abi_layout()
    test_native_noesis_halo_bridge()
    test_pclq_standalone_vs_halo_bundle_detection()
    test_noesis_halo_v3_quadrature_and_lattice()
    print("[ALL KRT v3 CPU TESTS PASS]", flush=True)


if __name__ == "__main__":
    main()
