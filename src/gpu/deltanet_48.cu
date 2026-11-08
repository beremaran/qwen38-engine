#include "../../include/qwen38_deltanet_kernels.cuh"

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
        float sp    = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
        s_alpha     = expf(-expf(d_A_log[h]) * sp);
        s_beta      = 1.0f / (1.0f + expf(-b_val));
    }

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

// 3-Step Fused Conv1D + L2-Norm + History Snapshot Kernel!
// Advances conv1d history across t=0, 1, 2 in registers and writes snap0, snap1, and final live history!
static __global__ void cuda_deltanet_conv_prep_batch3_kernel(
    const float* __restrict__ d_conv_weight,
    float* __restrict__ d_qkv0,
    float* __restrict__ d_qkv1,
    float* __restrict__ d_qkv2,
    float* __restrict__ d_hist_live,
    float* __restrict__ d_hist_snap0,
    float* __restrict__ d_hist_snap1
) {
    const int c   = blockIdx.x * 128 + threadIdx.x;
    const int tid = threadIdx.x;

    float* hist = d_hist_live  + (size_t)c * 3;
    float* sn0  = d_hist_snap0 + (size_t)c * 3;
    float* sn1  = d_hist_snap1 + (size_t)c * 3;

    float h0 = hist[0], h1 = hist[1], h2 = hist[2];
    const float* w = d_conv_weight + (size_t)c * 4;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];

    float* qkv_ptrs[3] = { d_qkv0, d_qkv1, d_qkv2 };
    __shared__ float s_red[4];
    __shared__ float s_inv_norm;

    #pragma unroll
    for (int t = 0; t < 3; ++t) {
        float cur_raw = qkv_ptrs[t][c];
        float conv_out = w0 * h0 + w1 * h1 + w2 * h2 + w3 * cur_raw;
        float silu_val = conv_out / (1.0f + expf(-conv_out));

        h0 = h1; h1 = h2; h2 = cur_raw;
        if (t == 0)      { sn0[0]  = h0; sn0[1]  = h1; sn0[2]  = h2; }
        else if (t == 1) { sn1[0]  = h0; sn1[1]  = h1; sn1[2]  = h2; }
        else             { hist[0] = h0; hist[1] = h1; hist[2] = h2; }

        if (blockIdx.x < 2 * DELTANET_QK_HEADS) {
            float sq = warp_reduce_sum(silu_val * silu_val);
            if (tid % 32 == 0) s_red[tid / 32] = sq;
            __syncthreads();
            if (tid == 0) {
                s_inv_norm = rsqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3] + RMS_NORM_EPS);
            }
            __syncthreads();
            silu_val *= s_inv_norm;
        }
        qkv_ptrs[t][c] = silu_val;
    }
}

// 3-Step Fused Gated DeltaNet Recurrent Kernel!
// Loads in_proj_a/b ONCE and updates state_col across t=0, 1, 2 while writing snap0 & snap1 directly!
static __global__ void cuda_fused_gated_deltanet_recurrent_batch3_kernel(
    const float* __restrict__ d_qkv0, const float* __restrict__ d_qkv1, const float* __restrict__ d_qkv2,
    const float* __restrict__ d_z0,   const float* __restrict__ d_z1,   const float* __restrict__ d_z2,
    const uint16_t* __restrict__ d_in_proj_a,
    const uint16_t* __restrict__ d_in_proj_b,
    const float* __restrict__ d_x_norm0, const float* __restrict__ d_x_norm1, const float* __restrict__ d_x_norm2,
    const float* __restrict__ d_A_log,
    const float* __restrict__ d_dt_bias,
    const float* __restrict__ d_norm_w,
    float* __restrict__ d_state_live,
    float* __restrict__ d_state_snap0,
    float* __restrict__ d_state_snap1,
    float* __restrict__ d_attn_out0, float* __restrict__ d_attn_out1, float* __restrict__ d_attn_out2
) {
    const int h    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int qk_h = h / 3;

    __shared__ float s_q[128], s_k[128], s_v[128];
    __shared__ float s_alpha[3], s_beta[3];
    __shared__ float s_redA[4], s_redB[4];
    __shared__ float s_rms_scale;

    // 1. Read row_a and row_b ONCE for all 3 tokens!
    float a0 = 0.0f, b0 = 0.0f, a1 = 0.0f, b1 = 0.0f, a2 = 0.0f, b2 = 0.0f;
    const uint16_t* row_a = d_in_proj_a + (size_t)h * D_MODEL;
    const uint16_t* row_b = d_in_proj_b + (size_t)h * D_MODEL;
    for (int i = tid; i < D_MODEL; i += 128) {
        float fa = __uint_as_float(((uint32_t)row_a[i]) << 16);
        float fb = __uint_as_float(((uint32_t)row_b[i]) << 16);
        float x0 = d_x_norm0[i], x1 = d_x_norm1[i], x2 = d_x_norm2[i];
        a0 += fa * x0; b0 += fb * x0;
        a1 += fa * x1; b1 += fb * x1;
        a2 += fa * x2; b2 += fb * x2;
    }

    float a_arr[3] = { warp_reduce_sum(a0), warp_reduce_sum(a1), warp_reduce_sum(a2) };
    float b_arr[3] = { warp_reduce_sum(b0), warp_reduce_sum(b1), warp_reduce_sum(b2) };

    const float A_exp = expf(d_A_log[h]);
    const float dt_b  = d_dt_bias[h];

    for (int t = 0; t < 3; ++t) {
        if (tid % 32 == 0) {
            s_redA[tid / 32] = a_arr[t];
            s_redB[tid / 32] = b_arr[t];
        }
        __syncthreads();
        if (tid == 0) {
            float av = s_redA[0] + s_redA[1] + s_redA[2] + s_redA[3];
            float bv = s_redB[0] + s_redB[1] + s_redB[2] + s_redB[3];
            float x_sp = av + dt_b;
            float sp   = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
            s_alpha[t] = expf(-A_exp * sp);
            s_beta[t]  = 1.0f / (1.0f + expf(-bv));
        }
        __syncthreads();
    }

    const size_t col_off = (size_t)h * (128 * 128) + tid * 128;
    float* state_col = d_state_live  + col_off;
    float* snap0_col = d_state_snap0 + col_off;
    float* snap1_col = d_state_snap1 + col_off;

    const float* qkv_arr[3] = { d_qkv0, d_qkv1, d_qkv2 };
    const float* z_arr[3]   = { d_z0,   d_z1,   d_z2   };
    float*       out_arr[3] = { d_attn_out0, d_attn_out1, d_attn_out2 };

    const float nw = d_norm_w[tid];

    // 2. Step through t = 0, 1, 2 sequentially on the L1-cached state column!
    for (int t = 0; t < 3; ++t) {
        s_q[tid] = qkv_arr[t][qk_h * 128 + tid] * 0.0883883476f;
        s_k[tid] = qkv_arr[t][2048 + qk_h * 128 + tid];
        s_v[tid] = qkv_arr[t][4096 + h * 128 + tid];
        __syncthreads();

        const float alpha = s_alpha[t];
        const float beta  = s_beta[t];

        float v_pred = 0.0f;
        #pragma unroll 8
        for (int k = 0; k < 128; ++k) {
            v_pred += state_col[k] * s_k[k];
        }
        float delta_v = beta * (s_v[tid] - v_pred);

        float o_val = 0.0f;
        if (t == 0) {
            #pragma unroll 8
            for (int k = 0; k < 128; ++k) {
                float s_new = alpha * state_col[k] + s_k[k] * delta_v;
                state_col[k] = s_new;
                snap0_col[k] = s_new;
                o_val       += s_new * s_q[k];
            }
        } else if (t == 1) {
            #pragma unroll 8
            for (int k = 0; k < 128; ++k) {
                float s_new = alpha * state_col[k] + s_k[k] * delta_v;
                state_col[k] = s_new;
                snap1_col[k] = s_new;
                o_val       += s_new * s_q[k];
            }
        } else {
            #pragma unroll 8
            for (int k = 0; k < 128; ++k) {
                float s_new = alpha * state_col[k] + s_k[k] * delta_v;
                state_col[k] = s_new;
                o_val       += s_new * s_q[k];
            }
        }

        float o_sq = warp_reduce_sum(o_val * o_val);
        if (tid % 32 == 0) s_redA[tid / 32] = o_sq;
        __syncthreads();
        if (tid == 0) {
            float tot_sq = s_redA[0] + s_redA[1] + s_redA[2] + s_redA[3];
            s_rms_scale  = rsqrtf(tot_sq / 128.0f + RMS_NORM_EPS);
        }
        __syncthreads();

        float z_val  = z_arr[t][h * 128 + tid];
        float silu_z = z_val / (1.0f + expf(-z_val));
        out_arr[t][h * 128 + tid] = (o_val * s_rms_scale * nw) * silu_z;
        __syncthreads();
    }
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

void launch_deltanet_layer_batch3(
    cudaStream_t stream, const GPUDeltaNetWeights* w_dn,
    float* d_x0, float* d_x1, float* d_x2,
    float* d_x_norm0, float* d_x_norm1, float* d_x_norm2,
    block_q8_K* d_x0_q8, block_q8_K* d_x1_q8, block_q8_K* d_x2_q8,
    float* d_qkv0, float* d_qkv1, float* d_qkv2,
    float* d_z0, float* d_z1, float* d_z2,
    float* d_state_live, float* d_state_snap0, float* d_state_snap1,
    float* d_hist_live,  float* d_hist_snap0,  float* d_hist_snap1,
    float* d_attn_out0, float* d_attn_out1, float* d_attn_out2,
    block_q8_K* d_attn0_q8, block_q8_K* d_attn1_q8, block_q8_K* d_attn2_q8
) {
    cuda_rmsnorm_and_quant_q8K_kernel<<<1, 256, 0, stream>>>(d_x0, w_dn->input_layernorm, d_x_norm0, d_x0_q8);
    cuda_rmsnorm_and_quant_q8K_kernel<<<1, 256, 0, stream>>>(d_x1, w_dn->input_layernorm, d_x_norm1, d_x1_q8);
    cuda_rmsnorm_and_quant_q8K_kernel<<<1, 256, 0, stream>>>(d_x2, w_dn->input_layernorm, d_x_norm2, d_x2_q8);

    // 1 SINGLE VRAM READ of in_proj_qkv and in_proj_z for all 3 tokens!
    cuda_matvec_q5K_batch3_kernel<BLOCKS_PER_COL><<<1280, 256, 0, stream>>>(
        w_dn->in_proj_qkv, d_x0_q8, d_x1_q8, d_x2_q8, d_qkv0, d_qkv1, d_qkv2, DELTANET_QKV_DIM, false
    );
    cuda_matvec_q5K_batch3_kernel<BLOCKS_PER_COL><<<768, 256, 0, stream>>>(
        w_dn->in_proj_z, d_x0_q8, d_x1_q8, d_x2_q8, d_z0, d_z1, d_z2, DELTANET_Z_DIM, false
    );

    // Fused 3-step conv1d + L2-norm + history snapshots!
    cuda_deltanet_conv_prep_batch3_kernel<<<DELTANET_QKV_DIM / 128, 128, 0, stream>>>(
        w_dn->conv1d_weight, d_qkv0, d_qkv1, d_qkv2, d_hist_live, d_hist_snap0, d_hist_snap1
    );

    // Fused 3-step recurrent update + state snapshots in 1 single kernel launch!
    cuda_fused_gated_deltanet_recurrent_batch3_kernel<<<48, 128, 0, stream>>>(
        d_qkv0, d_qkv1, d_qkv2, d_z0, d_z1, d_z2,
        w_dn->in_proj_a, w_dn->in_proj_b,
        d_x_norm0, d_x_norm1, d_x_norm2,
        w_dn->A_log, w_dn->dt_bias, w_dn->norm_weight,
        d_state_live, d_state_snap0, d_state_snap1,
        d_attn_out0, d_attn_out1, d_attn_out2
    );

    cuda_quantize_vec_to_q8K_kernel<BLOCKS_ATTN_OUT><<<1, 32, 0, stream>>>(d_attn_out0, d_attn0_q8);
    cuda_quantize_vec_to_q8K_kernel<BLOCKS_ATTN_OUT><<<1, 32, 0, stream>>>(d_attn_out1, d_attn1_q8);
    cuda_quantize_vec_to_q8K_kernel<BLOCKS_ATTN_OUT><<<1, 32, 0, stream>>>(d_attn_out2, d_attn2_q8);

    // 1 SINGLE VRAM READ of out_proj for all 3 tokens!
    cuda_matvec_q5K_batch3_kernel<BLOCKS_ATTN_OUT><<<640, 256, 0, stream>>>(
        w_dn->out_proj, d_attn0_q8, d_attn1_q8, d_attn2_q8, d_x0, d_x1, d_x2, D_MODEL, true
    );
}

} // namespace qwen38