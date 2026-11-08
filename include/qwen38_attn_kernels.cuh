#pragma once
#include "qwen38_arch.cuh"

// Full Attention kernels for the Qwen 3.8 hybrid engine (layers 3, 7, ..., 63).
// Conventions verified against HF transformers modeling_qwen3_next.py and
// llama.cpp reference-projects (src/models/qwen3next.cpp):
//   * q_proj output rows are per-head INTERLEAVED: head h owns rows
//     [h*512, h*512+256) = Q, [h*512+256, h*512+512) = output gate z.
//   * QK norms are Qwen3NextRMSNorm: norm(x) * (1 + w), zero-initialized weights.
//   * Partial RoPE on the first ROPE_DIM=64 dims, rotate-half pairing (i, i+32),
//     theta = 1e7, angles at the token's absolute position.
//   * Attended output is gated with sigmoid(z) (NOT silu; silu is the DeltaNet gate).
//   * K enters the cache post-norm and post-RoPE; V enters raw (HF cache semantics).
// Shared by the engine (src/gpu/full_attn_16.cu) and the standalone numeric
// checker (tools/check_attn_decode.cu). static like the other shared
// non-template kernels in qwen38_arch.cuh: no relocatable device code, so
// each including TU needs its own copy of the host-side launch stub.

namespace qwen38 {

// Per Q head: RMSNorm + partial RoPE, written back into the interleaved slot.
// Also (blocks 0..3 only) norm + RoPE of the layer's K and raw V to cache slots.
static __global__ void cuda_attn_process_q_k_kernel(
    float*       __restrict__ d_qz,      // [ATTN_QZ_DIM] Q processed in place
    const float* __restrict__ d_k_raw,   // [ATTN_KV_DIM] k_proj output, 4 heads * 256
    const float* __restrict__ d_v_raw,   // [ATTN_KV_DIM] v_proj output
    const float* __restrict__ d_q_norm_w,
    const float* __restrict__ d_k_norm_w,
    float*       __restrict__ d_k_slot,  // this layer's K cache slot at pos
    float*       __restrict__ d_v_slot,  // this layer's V cache slot at pos
    int pos
) {
    const int d = threadIdx.x;

    __shared__ float s_red[8];
    __shared__ float s_rms;
    __shared__ float s_val[ATTN_HEAD_DIM];

    // --- K norm + partial RoPE, then cache write; V is copied raw (blocks 0..3) ---
    if (blockIdx.x < ATTN_KV_HEADS) {
        const int kv_head = blockIdx.x;
        float k_raw = d_k_raw[kv_head * ATTN_HEAD_DIM + d];

        float k_sq = warp_reduce_sum(k_raw * k_raw);
        if (d % 32 == 0) s_red[d / 32] = k_sq;
        __syncthreads();
        if (d < 32) {
            float t = (d < 8) ? s_red[d] : 0.0f;
            t = warp_reduce_sum(t);
            if (d == 0) s_rms = rsqrtf(t / (float)ATTN_HEAD_DIM + RMS_NORM_EPS);
        }
        __syncthreads();

        s_val[d] = k_raw * s_rms * (1.0f + d_k_norm_w[d]);
        __syncthreads();

        float k_final = s_val[d];
        if (d < ROPE_DIM) {
            int half_d = d % 32;
            float freq = 1.0f / powf(ROPE_THETA, (float)(2 * half_d) / (float)ROPE_DIM);
            float angle = (float)pos * freq;
            float cos_a = cosf(angle), sin_a = sinf(angle);
            if (d < 32) k_final = s_val[d]      * cos_a - s_val[d + 32] * sin_a;
            else        k_final = s_val[d]      * cos_a + s_val[d - 32] * sin_a;
        }
        d_k_slot[kv_head * ATTN_HEAD_DIM + d] = k_final;
        d_v_slot[kv_head * ATTN_HEAD_DIM + d] = d_v_raw[kv_head * ATTN_HEAD_DIM + d];
        __syncthreads(); // s_val / s_red are reused by the Q phase below
    }

    // --- Q norm + partial RoPE, written back to its interleaved slot ---
    const int q_head = blockIdx.x;
    float q_raw = d_qz[q_head * 512 + d];

    float q_sq = warp_reduce_sum(q_raw * q_raw);
    if (d % 32 == 0) s_red[d / 32] = q_sq;
    __syncthreads();
    if (d < 32) {
        float t = (d < 8) ? s_red[d] : 0.0f;
        t = warp_reduce_sum(t);
        if (d == 0) s_rms = rsqrtf(t / (float)ATTN_HEAD_DIM + RMS_NORM_EPS);
    }
    __syncthreads();

    s_val[d] = q_raw * s_rms * (1.0f + d_q_norm_w[d]);
    __syncthreads();

    float q_final = s_val[d];
    if (d < ROPE_DIM) {
        int half_d = d % 32;
        float freq = 1.0f / powf(ROPE_THETA, (float)(2 * half_d) / (float)ROPE_DIM);
        float angle = (float)pos * freq;
        float cos_a = cosf(angle), sin_a = sinf(angle);
        if (d < 32) q_final = s_val[d]      * cos_a - s_val[d + 32] * sin_a;
        else        q_final = s_val[d]      * cos_a + s_val[d - 32] * sin_a;
    }
    d_qz[q_head * 512 + d] = q_final; // same slot; the gate half stays untouched
}

// Flash-style decode: exact causal softmax over cached K/V, GQA 24:4, sigmoid gate.
static __global__ void cuda_attn_decode_kernel(
    const float* __restrict__ d_qz,       // processed Q at [h*512, h*512+256), gate z at +256
    const float* __restrict__ d_kv_layer, // [KV_MAX_POS * (2 * ATTN_KV_DIM)] slots [K|V]
    float*       __restrict__ d_attn_out, // [ATTN_Q_DIM]
    int num_pos
) {
    const int q_head  = blockIdx.x;
    const int kv_head = q_head / (ATTN_Q_HEADS / ATTN_KV_HEADS); // GQA 24:4 = 6:1
    const int d       = threadIdx.x;
    const int warp_id = threadIdx.x / 32;
    const int lane_id = threadIdx.x % 32;

    __shared__ float s_q[ATTN_HEAD_DIM];
    __shared__ float s_acc[8][ATTN_HEAD_DIM]; // per-warp V accumulators (unnormalized)
    __shared__ float s_m[8], s_l[8];          // per-warp running max / normalizer
    __shared__ float s_M, s_L;

    s_q[d] = d_qz[q_head * 512 + d];
    s_acc[warp_id][lane_id * 8 + 0] = 0.0f;
    s_acc[warp_id][lane_id * 8 + 1] = 0.0f;
    s_acc[warp_id][lane_id * 8 + 2] = 0.0f;
    s_acc[warp_id][lane_id * 8 + 3] = 0.0f;
    s_acc[warp_id][lane_id * 8 + 4] = 0.0f;
    s_acc[warp_id][lane_id * 8 + 5] = 0.0f;
    s_acc[warp_id][lane_id * 8 + 6] = 0.0f;
    s_acc[warp_id][lane_id * 8 + 7] = 0.0f;
    __syncthreads();

    float m_w = -INFINITY, l_w = 0.0f;
    for (int t = warp_id; t < num_pos; t += 8) {
        const size_t pos_off = (size_t)t * (2 * ATTN_KV_DIM);
        const float* kt = d_kv_layer + pos_off + (size_t)kv_head * ATTN_HEAD_DIM;
        const float* vt = kt + ATTN_KV_DIM;

        float partial = 0.0f;
        #pragma unroll
        for (int j = 0; j < ATTN_HEAD_DIM / 32; ++j) {
            int i = lane_id + 32 * j;
            partial += s_q[i] * kt[i];
        }
        float s = warp_reduce_sum(partial) * 0.0625f; // head_dim^(-1/2) = 256^-0.5

        float m_new = fmaxf(m_w, s);
        float rescale = expf(m_w - m_new); // exp(-inf - s) = 0 on the first position
        l_w = l_w * rescale + expf(s - m_new);

        const int i0 = lane_id * 8;
        float p = expf(s - m_new);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            s_acc[warp_id][i0 + j] = s_acc[warp_id][i0 + j] * rescale + p * vt[i0 + j];
        }
        m_w = m_new;
    }
    s_m[warp_id] = m_w;
    s_l[warp_id] = l_w;
    __syncthreads();

    if (threadIdx.x == 0) {
        float M = -INFINITY;
        for (int w = 0; w < 8; ++w) M = fmaxf(M, s_m[w]);
        float L = 0.0f;
        for (int w = 0; w < 8; ++w) L += s_l[w] * expf(s_m[w] - M);
        s_M = M;
        s_L = L;
    }
    __syncthreads();

    float out = 0.0f;
    for (int w = 0; w < 8; ++w) out += s_acc[w][d] * expf(s_m[w] - s_M);

    float z_raw = d_qz[q_head * 512 + ATTN_HEAD_DIM + d];
    float gate  = 1.0f / (1.0f + expf(-z_raw)); // HF: attn_output * sigmoid(gate)
    d_attn_out[q_head * ATTN_HEAD_DIM + d] = (out / s_L) * gate;
}

} // namespace qwen38
