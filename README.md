# Kumiko Runtime (`krt`)

Dedicated single-GPU inference runtime for **Polar-Coded Lattice Quantization (PCLQ, $N = 16{,}384$)** targeting NVIDIA Blackwell (`sm_120`), with Lean 4 formal proofs for runtime format invariants and an AVX-512 VNNI CPU companion kernel.

## Highlights

- **Lossless Runtime Transcode (`PCLQ-RT v1`)**: Deterministically converts archived `pclq_n16k_prefix_v1` checkpoints into warp-parallel 32-lane tiles (`0.000000 dB` quality loss) with on-disk `rt_cache` persistence.
- **On-the-Fly GPU Decoding (`csrc/pclq_sm120.cu`)**:
  - Register-only 1-warp Polar involution (`polar_warp_16384`, 0 SMEM, 0 `__syncthreads`).
  - 2-stage `cp.async` double-buffered compressed tile streaming with 32-lane × 2-way ILP canonical prefix decoding and 7-op branchless SWAR (`__dp4a` for `M=1`, `mma.m16n8k32.s8` for `M=2..16`, tile-scaled IGEMM for `M>16`).
  - Fused `RMSNorm` / `SiLU*Up` / `Sigmoid*Attn` + 2-Pass Strided Hadamard $Q_L$ + per-`blk_k` INT8 activation prep (zero integer division via Barrett reciprocal).
  - Deterministic Split-K reduction with zero `atomicAdd`.
- **Single-GPU 16 GB Runtime & OpenAI Server (`krt/`)**:
  - Pinned host-RAM `embed_tokens`, quantized INT8 `lm_head` with fused logit softcapping, static BF16 KV cache with prefix KV reuse, and CUDA Graph capture.
- **Axiom-Clean Formal Verification (`formal/PclqRtInvariants.lean`)**:
  - Proves Exact Polar Kronecker Transpose, 4-lane SWAR carry-freedom, and dual-ended stream disjointness in Lean 4 using only standard kernel axioms.

## Repository Layout

```text
kumiko-runtime/
├── csrc/
│   ├── pclq_sm120.cu               # Blackwell sm_120 CUDA kernel suite
│   └── pclq_rt_transcode_cpu.cpp   # Multi-threaded C++17/OpenMP PCLQ-RT v1 transcoder
├── krt/
│   ├── pclq_tables.py              # Binary PCLQ table loader & canonical LUT builder
│   ├── pclq_math.py                # 2-pass strided Hadamard Q_L & quantization math
│   ├── pclq_rt_format.py           # Zero-loss PCLQ-RT v1 transcoder & parity checker
│   ├── pclq_muse_io.py             # Sharded safetensors streaming I/O
│   ├── pclq_runtime.py             # Single-GPU runtime, static KV cache & CUDA Graphs
│   └── serve_pclq_openai.py        # OpenAI-compatible HTTP server (with --selftest)
├── formal/
│   ├── PclqRtInvariants.lean       # Lean 4 formal proofs for PCLQ-RT v1 invariants
│   └── lean-toolchain              # Pinned Lean 4 toolchain
├── rust/
│   ├── Cargo.toml                  # AVX-512 VNNI CPU companion crate
│   └── src/bin/pclq_cpu_gemv.rs    # Cold-L3 parity & throughput benchmark
├── docs/
│   └── architecture_v1.md          # Kumiko Runtime (krt) v1 architecture specification
├── scripts/
│   ├── build_windows.bat           # MSVC + NVCC build script
│   └── build_linux.sh              # GCC + NVCC build script
└── pyproject.toml
```

## Build

### Windows (MSVC x64 Native Tools Command Prompt + CUDA Toolkit)

```bat
scripts\build_windows.bat
```

### Linux (GCC + CUDA Toolkit)

```bash
bash scripts/build_linux.sh
```

Override the target CUDA architecture if needed with `CUDA_ARCH=sm_120` (or `sm_89`, `sm_90`). Compiled libraries are placed in `build/` and automatically discovered by `krt` (or set `PCLQ_RT_CPU_LIB` / `PCLQ_SM120_LIB`).

### Python Environment & CPU Self-Test

```bash
pip install -e .
python -m krt.serve_pclq_openai --selftest
```

### Formal Proofs (Lean 4)

```bash
cd formal
lean PclqRtInvariants.lean
```

### CPU Companion Benchmark (x86-64 AVX-512 VNNI)

```bash
cd rust
RUSTFLAGS="-C target-cpu=native" cargo run --release --bin pclq_cpu_gemv -- --table /path/to/pclq_n16k_4p00b.bin
```

## Architecture Details

See [docs/architecture_v1.md](docs/architecture_v1.md) for the complete binary format, kernel breakdown, and formal invariants.
