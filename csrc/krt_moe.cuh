// ==============================================================================
// krt_moe.cuh — Kumiko Runtime (krt) v3 Sparse MoE Router & Weighted Combine
// ==============================================================================
// Lightweight FP16/BF16 Router Top-K (never quantized!) + Weighted Expert Combine
// supporting Top-K <= 16 and up to 512 experts per layer.
// ==============================================================================
#pragma once

#include "krt_arch_hal.cuh"

// Router Top-K over BF16/FP32 logits [M, E]:
//   mode = 0: Softmax(logits) -> Top-K -> optional renormalize
//   mode = 1: Sigmoid(logits) -> Top-K -> optional renormalize (DeepSeek-V3 / MoE style)
// Grid: dim3(M, 1, 1), Block: 256 threads
__global__ void k_krt_moe_router_topk_f32(
    const float* __restrict__ logits,      // [M, E] FP32 router logits
    int32_t*     __restrict__ topk_ids,    // [M, K]
    float*       __restrict__ topk_weights,// [M, K]
    int M, int E, int K, int mode, int renormalize
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;
    if (m >= M) return;

    extern __shared__ float s_probs[]; // [E]
    const float* row = logits + (size_t)m * (size_t)E;

    __shared__ float s_red[8];
    __shared__ int   s_idx[8];

    if (mode == 0) {
        // Stable Softmax across E
        float lmax = -1e30f;
        for (int e = tid; e < E; e += blockDim.x) lmax = fmaxf(lmax, __ldg(&row[e]));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, o));
        if (lane == 0) s_red[warp] = lmax;
        __syncthreads();
        if (tid == 0) {
            float gm = -1e30f;
            for (int w = 0; w < n_warps; ++w) gm = fmaxf(gm, s_red[w]);
            s_red[0] = gm;
        }
        __syncthreads();
        float gm = s_red[0];

        float lsum = 0.0f;
        for (int e = tid; e < E; e += blockDim.x) {
            float p = __expf(__ldg(&row[e]) - gm);
            s_probs[e] = p;
            lsum += p;
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, o);
        if (lane == 0) s_red[warp] = lsum;
        __syncthreads();
        if (tid == 0) {
            float gs = 0.0f;
            for (int w = 0; w < n_warps; ++w) gs += s_red[w];
            s_red[0] = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
        }
        __syncthreads();
        float inv_s = s_red[0];
        for (int e = tid; e < E; e += blockDim.x) s_probs[e] *= inv_s;
    } else {
        // Sigmoid routing
        for (int e = tid; e < E; e += blockDim.x) {
            float x = __ldg(&row[e]);
            s_probs[e] = 1.0f / (1.0f + __expf(-x));
        }
    }
    __syncthreads();

    // Deterministic parallel Top-K selection
    float w_sum = 0.0f;
    const int k_eff = min(K, E);
    for (int k = 0; k < k_eff; ++k) {
        float bv = -1e30f; int bi = -1;
        for (int e = tid; e < E; e += blockDim.x) {
            float v = s_probs[e];
            if (v > bv) { bv = v; bi = e; }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
            int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_red[warp] = bv; s_idx[warp] = bi; }
        __syncthreads();
        if (tid == 0) {
            float gv = -1e30f; int gi = -1;
            for (int w = 0; w < n_warps; ++w) {
                if (s_red[w] > gv || (s_red[w] == gv && s_idx[w] >= 0 && (gi < 0 || s_idx[w] < gi))) {
                    gv = s_red[w]; gi = s_idx[w];
                }
            }
            topk_ids[(size_t)m * K + k]     = gi;
            topk_weights[(size_t)m * K + k] = gv;
            w_sum += gv;
            if (gi >= 0) s_probs[gi] = -1e31f;
        }
        __syncthreads();
    }
    if (tid == 0 && renormalize && w_sum > 1e-12f) {
        float inv_w = 1.0f / w_sum;
        for (int k = 0; k < k_eff; ++k) {
            topk_weights[(size_t)m * K + k] *= inv_w;
        }
    }
}

// Weighted Combine of Top-K expert outputs [M, K, H] + optional shared expert [M, H] -> [M, H] BF16
// Grid: dim3(M, (H + 255) / 256, 1), Block: 256 threads
__global__ void k_krt_moe_weighted_combine_bf16(
    const __nv_bfloat16* __restrict__ expert_outs,   // [M, K, H]
    const float*         __restrict__ topk_weights,  // [M, K]
    const __nv_bfloat16* __restrict__ shared_out,    // optional [M, H] (may be nullptr)
    __nv_bfloat16*       __restrict__ y_out,         // [M, H]
    int M, int K, int H
) {
    const int m = blockIdx.x;
    const int h = blockIdx.y * blockDim.x + threadIdx.x;
    if (m >= M || h >= H) return;

    float acc = (shared_out != nullptr) ? __bfloat162float(__ldg(&shared_out[(size_t)m * H + h])) : 0.0f;
    for (int k = 0; k < K; ++k) {
        float w = __ldg(&topk_weights[(size_t)m * K + k]);
        float v = __bfloat162float(__ldg(&expert_outs[((size_t)m * K + k) * H + h]));
        acc = fmaf(w, v, acc);
    }
    y_out[(size_t)m * H + h] = __float2bfloat16_rn(acc);
}
