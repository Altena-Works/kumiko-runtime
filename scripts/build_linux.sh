#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "${ROOT}/build"

NVCC="${NVCC:-nvcc}"
CXX="${CXX:-g++}"

echo "[1/2] Building libpclq_rt_cpu.so (${CXX} C++17 + OpenMP)..."
"${CXX}" -O3 -fopenmp -std=c++17 -shared -fPIC \
  -o "${ROOT}/build/libpclq_rt_cpu.so" \
  "${ROOT}/csrc/pclq_rt_transcode_cpu.cpp"

if [[ -n "${KRT_GENCODE:-}" ]]; then
  GENCODE_FLAGS="${KRT_GENCODE}"
elif [[ -n "${CUDA_ARCH:-}" ]]; then
  GENCODE_FLAGS="-arch=${CUDA_ARCH}"
else
  GENCODE_FLAGS="-gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90a,code=sm_90a -gencode arch=compute_120a,code=sm_120a -gencode arch=compute_80,code=compute_80"
fi

echo "[2/2] Building libkrt_cuda.so (${GENCODE_FLAGS})..."
# shellcheck disable=SC2086
"${NVCC}" -O3 --use_fast_math --extended-lambda --threads 0 -std=c++17 ${GENCODE_FLAGS} \
  --shared -Xcompiler -fPIC --ptxas-options=-v -I"${ROOT}/csrc" \
  -o "${ROOT}/build/libkrt_cuda.so" \
  "${ROOT}/csrc/krt_kernels.cu"

if [[ -n "${NOESIS_HALO_DIR:-}" ]]; then
  NH_CPP=""
  NH_INC=""
  if [[ -f "${NOESIS_HALO_DIR}/cpp/src/llama-noesis-halo.cpp" ]]; then
    NH_CPP="${NOESIS_HALO_DIR}/cpp/src/llama-noesis-halo.cpp"
    NH_INC="${NOESIS_HALO_DIR}/cpp/include"
  elif [[ -f "${NOESIS_HALO_DIR}/src/llama-noesis-halo.cpp" ]]; then
    NH_CPP="${NOESIS_HALO_DIR}/src/llama-noesis-halo.cpp"
    NH_INC="${NOESIS_HALO_DIR}/include"
  fi
  if [[ -n "${NH_CPP}" ]]; then
    echo "[3/3] Building optional libnoesis_halo.so (v2/v3) from ${NOESIS_HALO_DIR}..."
    "${CXX}" -O3 -fopenmp -std=c++17 -shared -fPIC -DLLAMA_SHARED -DLLAMA_BUILD \
      -I"${NH_INC}" \
      -o "${ROOT}/build/libnoesis_halo.so" \
      "${NH_CPP}"
  fi
fi

echo "[BUILD OK] Kumiko Runtime (krt) v5 artifacts written to ${ROOT}/build/"
