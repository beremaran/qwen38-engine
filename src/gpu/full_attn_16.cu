#include "../../include/qwen38_arch.cuh"

// Full gated-attention kernel and its per-layer launch sequence, for the 16
// full-attention layers (3, 7, 11, ..., 63).
//
// NOTE: cuda_fused_full_gated_attn_kernel below is ported as-is from the
// pre-split monolith. It is a placeholder, not real attention: it passes the
// current token's V straight through (nudged by a tiny RoPE'd-query term)
// with a silu gate, instead of a softmax decode over the KV cache. Real
// attention math (per-position KV cache, online-softmax decode, sigmoid
// output gate) shipped once in commit 21b9a74 and was reverted while
// chasing an unrelated deadlock; recovering it is the next commit on top of
// this split, not part of it, so this split stays behavior-preserving and
// independently verifiable.

namespace qwen38 {

static __global__ void cuda_fused_full_gated_attn_kernel(
    const float* __restrict__ d_qz,
    const float* __restrict__ d_k,
    const float* __restrict__ d_v,
    const float* __restrict__ d_q_norm_w,
    const float* __restrict__ d_k_norm_w,
    float* __restrict__ d_k_cache,
    float* __restrict__ d_v_cache,
    float* __restrict__ d_attn_out,
    int token_pos
) {
    const int q_head  = blockIdx.x;
    const int kv_head = q_head / 6;
    const int d       = threadIdx.x;

    __shared__ float s_red[8];
    __shared__ float s_q_rms, s_k_rms;
    __shared__ float s_q[256], s_k[256];

    float q_raw = d_qz[q_head * 256 + d];
    float k_raw = d_k[kv_head * 256 + d];

    float q_sq = warp_reduce_sum(q_raw * q_raw);
    float k_sq = warp_reduce_sum(k_raw * k_raw);
    if (d % 32 == 0) {
        s_red[d / 32] = q_sq;
        s_q[d / 32]   = k_sq;
    }
    __syncthreads();

    if (d < 32) {
        float qt_in = (d < 8) ? s_red[d] : 0.0f;
        float kt_in = (d < 8) ? s_q[d]   : 0.0f;
        float qt = warp_reduce_sum(qt_in);
        float kt = warp_reduce_sum(kt_in);
        if (d == 0) {
            s_q_rms = rsqrtf(qt / 256.0f + RMS_NORM_EPS);
            s_k_rms = rsqrtf(kt / 256.0f + RMS_NORM_EPS);
        }
    }
    __syncthreads();

    s_q[d] = q_raw * s_q_rms * (1.0f + d_q_norm_w[d]);
    s_k[d] = k_raw * s_k_rms * (1.0f + d_k_norm_w[d]);
    __syncthreads();

    float q_final = s_q[d];
    float k_final = s_k[d];
    if (d < ROPE_DIM) {
        int half_d = d % 32;
        float freq = 1.0f / powf(ROPE_THETA, (float)(2 * half_d) / (float)ROPE_DIM);
        float angle = (float)token_pos * freq;
        float cos_a = cosf(angle), sin_a = sinf(angle);
        if (d < 32) {
            q_final = s_q[d] * cos_a - s_q[d + 32] * sin_a;
            k_final = s_k[d] * cos_a - s_k[d + 32] * sin_a;
        } else {
            q_final = s_q[d] * cos_a + s_q[d - 32] * sin_a;
            k_final = s_k[d] * cos_a + s_k[d - 32] * sin_a;
        }
    }

    float v_val = d_v[kv_head * 256 + d];
    if (q_head % 6 == 0) {
        d_k_cache[kv_head * 256 + d] = k_final;
        d_v_cache[kv_head * 256 + d] = v_val;
    }

    float z_raw  = d_qz[ATTN_Q_DIM + q_head * 256 + d];
    float silu_z = z_raw / (1.0f + expf(-z_raw));
    d_attn_out[q_head * 256 + d] = (v_val + 1e-5f * q_final) * silu_z;
}

void launch_full_attn_layer(
    cudaStream_t stream,
    const GPUFullAttnWeights* w_fa,
    float* d_x, float* d_x_norm, block_q8_K* d_x_q8,
    float* d_qkv_z_buf, float* d_z_buf,
    float* d_k_cache_slot, float* d_v_cache_slot,
    int token_pos,
    float* d_attn_out, block_q8_K* d_attn_q8
) {
    cuda_rmsnorm_and_quant_q8K_kernel<<<1, 256, 0, stream>>>(
        d_x, w_fa->input_layernorm, d_x_norm, d_x_q8
    );
    cuda_matvec_q5K_kernel<BLOCKS_PER_COL><<<1536, 256, 0, stream>>>(
        w_fa->q_proj, d_x_q8, d_qkv_z_buf, ATTN_QZ_DIM, false
    );
    cuda_matvec_q5K_kernel<BLOCKS_PER_COL><<<128, 256, 0, stream>>>(
        w_fa->k_proj, d_x_q8, d_z_buf, ATTN_KV_DIM, false
    );
    cuda_matvec_q5K_kernel<BLOCKS_PER_COL><<<128, 256, 0, stream>>>(
        w_fa->v_proj, d_x_q8, d_z_buf + ATTN_KV_DIM, ATTN_KV_DIM, false
    );
    cuda_fused_full_gated_attn_kernel<<<24, 256, 0, stream>>>(
        d_qkv_z_buf, d_z_buf, d_z_buf + ATTN_KV_DIM,
        w_fa->q_norm, w_fa->k_norm, d_k_cache_slot, d_v_cache_slot, d_attn_out, token_pos
    );
    cuda_quantize_vec_to_q8K_kernel<BLOCKS_ATTN_OUT><<<1, 32, 0, stream>>>(d_attn_out, d_attn_q8);
    cuda_matvec_q5K_kernel<BLOCKS_ATTN_OUT><<<640, 256, 0, stream>>>(
        w_fa->o_proj, d_attn_q8, d_x, D_MODEL, true
    );
}

} // namespace qwen38
