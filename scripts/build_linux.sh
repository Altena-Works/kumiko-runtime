#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "${ROOT}/build"

CUDA_ARCH="${CUDA_ARCH:-sm_120}"
NVCC="${NVCC:-nvcc}"
CXX="${CXX:-g++}"

echo "[1/2] Building libpclq_rt_cpu.so (${CXX} C++17 + OpenMP)..."
"${CXX}" -O3 -fopenmp -std=c++17 -shared -fPIC \
  -o "${ROOT}/build/libpclq_rt_cpu.so" \
  "${ROOT}/csrc/pclq_rt_transcode_cpu.cpp"

echo "[2/2] Building libpclq_sm120.so (CUDA ${CUDA_ARCH})..."
"${NVCC}" -O3 --use_fast_math --extended-lambda -std=c++17 -arch="${CUDA_ARCH}" \
  --shared -Xcompiler -fPIC --ptxas-options=-v \
  -o "${ROOT}/build/libpclq_sm120.so" \
  "${ROOT}/csrc/pclq_sm120.cu"

echo "[BUILD OK] Artifacts written to ${ROOT}/build/"
