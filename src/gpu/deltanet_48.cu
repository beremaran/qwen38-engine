#include "../../include/qwen38_deltanet_kernels.cuh"

// Gated DeltaNet recurrent kernel and its per-layer launch sequence, for the
// 48 linear-attention layers (every layer except 3, 7, 11, ..., 63). The
// conv1d pre-pass kernel lives in include/qwen38_deltanet_kernels.cuh, shared
// with tools/check_deltanet_conv.cu's independent numeric check.

namespace qwen38 {

static __global__ void cuda_fused_gated_deltanet_recurrent_kernel(
    const float* __restrict__ d_qkv,
    const float* __restrict__ d_z,
    const uint16_t* __restrict__ d_in_proj_a,
    const uint16_t* __restrict__ d_in_proj_b,
    const float* __restrict__ d_x_norm,
    const float* __restrict__ d_A_log,
    const float* __restrict__ d_dt_bias,
    const float* __restrict__ d_norm_w,
    float* __restrict__ d_state_48x128x128,
    float* __restrict__ d_attn_out
) {
    const int h   = blockIdx.x;
    const int tid = threadIdx.x;
    const int qk_h = h / 3;

    __shared__ float s_q[128], s_k[128], s_v[128];
    __shared__ float s_alpha, s_beta;
    __shared__ float s_out[128];
    __shared__ float s_red[4];

    float a_part = 0.0f, b_part = 0.0f;
    const uint16_t* row_a = d_in_proj_a + (size_t)h * D_MODEL;
    const uint16_t* row_b = d_in_proj_b + (size_t)h * D_MODEL;
    for (int i = tid; i < D_MODEL; i += 128) {
        uint32_t ua = ((uint32_t)row_a[i]) << 16;
        uint32_t ub = ((uint32_t)row_b[i]) << 16;
        float fa = __uint_as_float(ua), fb = __uint_as_float(ub);
        float x  = d_x_norm[i];
        a_part += fa * x;
        b_part += fb * x;
    }
    a_part = warp_reduce_sum(a_part);
    b_part = warp_reduce_sum(b_part);
    if (tid % 32 == 0) {
        s_red[tid / 32] = a_part;
        s_out[tid / 32] = b_part;
    }
    __syncthreads();

    if (tid == 0) {
        float a_val = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        float b_val = s_out[0] + s_out[1] + s_out[2] + s_out[3];
        float x_sp  = a_val + d_dt_bias[h];
        float sp    = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp)); // Overflow-safe softplus!
        s_alpha     = expf(-expf(d_A_log[h]) * sp);
        s_beta      = 1.0f / (1.0f + expf(-b_val));
    }

    // d_qkv already holds conv1d + SiLU (+ L2-norm for Q/K) output by this
    // point, written by cuda_deltanet_conv_prep_kernel. The 1/sqrt(128) scale
    // on Q matches the reference's post-L2-norm query scale.
    s_q[tid] = d_qkv[qk_h * 128 + tid] * 0.0883883476f;
    s_k[tid] = d_qkv[2048 + qk_h * 128 + tid];
    s_v[tid] = d_qkv[4096 + h * 128 + tid];
    __syncthreads();

    float* state_col = d_state_48x128x128 + (size_t)h * (128 * 128) + tid * 128;
    const float alpha = s_alpha;
    const float beta  = s_beta;

    float v_pred = 0.0f;
    #pragma unroll 8
    for (int k = 0; k < 128; ++k) {
        v_pred += state_col[k] * s_k[k];
    }
    float delta_v = beta * (s_v[tid] - v_pred);

    float o_val = 0.0f;
    #pragma unroll 8
    for (int k = 0; k < 128; ++k) {
        float s_new = alpha * state_col[k] + s_k[k] * delta_v;
        state_col[k] = s_new;
        o_val       += s_new * s_q[k];
    }
    s_out[tid] = o_val;

    float o_sq = warp_reduce_sum(o_val * o_val);
    if (tid % 32 == 0) s_red[tid / 32] = o_sq;
    __syncthreads();

    if (tid == 0) {
        float tot_sq = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        s_alpha = rsqrtf(tot_sq / 128.0f + RMS_NORM_EPS);
    }
    __syncthreads();

    float z_val  = d_z[h * 128 + tid];
    float silu_z = z_val / (1.0f + expf(-z_val));
    d_attn_out[h * 128 + tid] = (s_out[tid] * s_alpha * d_norm_w[tid]) * silu_z;
}

void launch_deltanet_layer(
    cudaStream_t stream,
    const GPUDeltaNetWeights* w_dn,
    float* d_x, float* d_x_norm, block_q8_K* d_x_q8,
    float* d_qkv_z_buf, float* d_z_buf,
    float* d_deltanet_state_slot, float* d_conv_history_slot,
    float* d_attn_out, block_q8_K* d_attn_q8
) {
    cuda_rmsnorm_and_quant_q8K_kernel<<<1, 256, 0, stream>>>(
        d_x, w_dn->input_layernorm, d_x_norm, d_x_q8
    );
    cuda_matvec_q5K_kernel<BLOCKS_PER_COL><<<1280, 256, 0, stream>>>(
        w_dn->in_proj_qkv, d_x_q8, d_qkv_z_buf, DELTANET_QKV_DIM, false
    );
    cuda_matvec_q5K_kernel<BLOCKS_PER_COL><<<768, 256, 0, stream>>>(
        w_dn->in_proj_z, d_x_q8, d_z_buf, DELTANET_Z_DIM, false
    );
    cuda_deltanet_conv_prep_kernel<<<DELTANET_QKV_DIM / 128, 128, 0, stream>>>(
        w_dn->conv1d_weight, d_qkv_z_buf, d_conv_history_slot
    );
    cuda_fused_gated_deltanet_recurrent_kernel<<<48, 128, 0, stream>>>(
        d_qkv_z_buf, d_z_buf, w_dn->in_proj_a, w_dn->in_proj_b, d_x_norm,
        w_dn->A_log, w_dn->dt_bias, w_dn->norm_weight,
        d_deltanet_state_slot, d_attn_out
    );
    cuda_quantize_vec_to_q8K_kernel<BLOCKS_ATTN_OUT><<<1, 32, 0, stream>>>(d_attn_out, d_attn_q8);
    cuda_matvec_q5K_kernel<BLOCKS_ATTN_OUT><<<640, 256, 0, stream>>>(
        w_dn->out_proj, d_attn_q8, d_x, D_MODEL, true
    );
}

} // namespace qwen38
