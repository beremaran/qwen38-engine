#pragma once
#include "qwen38_attn_kernels.cuh"

// MTP (native multi-token-prediction draft head) kernels. mtp.layers.0 is
// dimensionally identical to a main-model full-attention layer (reuses
// GPUFullAttnWeights, and cuda_attn_decode_kernel from qwen38_attn_kernels.cuh
// unchanged), but its Q/K norm is NOT the main model's zero-centered
// Qwen3NextRMSNorm((1+w)) convention. Checked the real trained weights
// directly (model.mtp.layers.0.self_attn.{q,k}_norm.weight): mean ~0.79,
// max ~1.97, the same "centered near 1, some values exceed 1" signature
// already confirmed for this project's other plain-multiply norms (the
// final norm, mtp.norm), not the "bounded in [-1,1], centered near 0"
// signature every other (1+w) norm in this engine shows. Hence a dedicated
// plain-multiply variant of cuda_attn_process_q_k_kernel, rather than
// reusing it: that kernel stays untouched (and still correct for the 16
// real full-attention layers), and this one only exists for mtp.layers.0.
// Shared by the engine (src/gpu/mtp_head.cu) and the standalone numeric
// checker (tools/check_mtp_head.cu).

namespace qwen38 {

static __global__ void cuda_mtp_attn_process_q_k_kernel(
    float*       __restrict__ d_qz,
    const float* __restrict__ d_k_raw,
    const float* __restrict__ d_v_raw,
    const float* __restrict__ d_q_norm_w,
    const float* __restrict__ d_k_norm_w,
    float*       __restrict__ d_k_slot,
    float*       __restrict__ d_v_slot,
    int pos
) {
    const int d = threadIdx.x;

    __shared__ float s_red[8];
    __shared__ float s_rms;
    __shared__ float s_val[ATTN_HEAD_DIM];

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

        s_val[d] = k_raw * s_rms * d_k_norm_w[d]; // plain multiply, not (1+w)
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
        __syncthreads();
    }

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

    s_val[d] = q_raw * s_rms * d_q_norm_w[d]; // plain multiply, not (1+w)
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
    d_qz[q_head * 512 + d] = q_final;
}

// Dense FFN mid-layer (SiLU(gate) * up) over the full D_FFN=17408 neurons:
// mtp.layers.0.mlp has no hot/cold GPU/CPU split (it only ever runs on a
// handful of draft tokens per step), so every neuron is evaluated densely.
// Same per-neuron warp-dot pattern as cuda_gpu_hot4096_mid_kernel in
// gate_and_ffn_gpu.cu, generalized from D_FFN_GPU_SLICE=4096 to D_FFN=17408.
static __global__ void cuda_mtp_dense_ffn_mid_kernel(
    const block_q5_K* __restrict__ w_gate,
    const block_q5_K* __restrict__ w_up,
    const block_q8_K* __restrict__ d_x_q8,
    float* __restrict__ d_mid
) {
    const int idx     = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    const int lane_id = threadIdx.x % 32;
    if (idx < D_FFN) {
        float g = cuda_warp_dot_q5_K<BLOCKS_PER_COL>(w_gate + (size_t)idx * BLOCKS_PER_COL, d_x_q8, lane_id);
        float u = cuda_warp_dot_q5_K<BLOCKS_PER_COL>(w_up   + (size_t)idx * BLOCKS_PER_COL, d_x_q8, lane_id);
        if (lane_id == 0) {
            d_mid[idx] = (g / (1.0f + expf(-g))) * u;
        }
    }
}

// Defined in src/gpu/mtp_head.cu; declared here so the driver can call it
// without needing mtp_head.cu's includes. See that file's header comment for
// the write_pos / scratch-slot contract.
void launch_mtp_draft_step(
    cudaStream_t stream,
    const MTPHeadWeights* w_mtp,
    const float* d_hidden_in, const float* d_embed_in,
    float* d_concat_buf, block_q8_K* d_concat_q8, block_q8_K* d_scratch_q8_5120,
    float* d_cur, float* d_cur_norm, block_q8_K* d_cur_q8,
    float* d_qz_buf, float* d_kv_buf,
    float* d_attn_out, block_q8_K* d_attn_q8,
    float* d_mid_buf, block_q8_K* d_mid_q8,
    float* d_kv_cache_base, int kv_num_pos, int write_pos,
    float* d_scratch_kv_slot, int rope_pos,
    float* d_mtp_hidden_out
);

} // namespace qwen38
