#include "../../include/qwen38_arch.cuh"

namespace qwen38 {

// Causal conv1d + SiLU (+ L2 norm for the q/k heads) over the slots in order.
// The history after slot t goes to hist_snap[t]; after the last slot, to the live history.
static __global__ void cuda_deltanet_conv_prep_batch_kernel(const float* __restrict__ d_conv_weight, SlotPtrs<float> qkv, DeltaNetState dn,
                                                            size_t hist_offset) {
  const int c = blockIdx.x * 128 + threadIdx.x;
  const int tid = threadIdx.x;
  const size_t at = hist_offset + (size_t)c * 3;

  float* hist = dn.hist + at;
  float h0 = hist[0], h1 = hist[1], h2 = hist[2];
  const float* w = d_conv_weight + (size_t)c * 4;
  const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];

  __shared__ float s_red[4];
  __shared__ float s_inv_norm;

#pragma unroll
  for (int t = 0; t < N_SPEC_DRAFT; ++t) {
    float cur_raw = qkv[t][c];
    float conv_out = w0 * h0 + w1 * h1 + w2 * h2 + w3 * cur_raw;
    float silu_val = conv_out / (1.0f + expf(-conv_out));

    h0 = h1;
    h1 = h2;
    h2 = cur_raw;
    float* out = t < N_SPEC_DRAFT - 1 ? dn.hist_snap[t] + at : hist;
    out[0] = h0;
    out[1] = h1;
    out[2] = h2;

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
    qkv[t][c] = silu_val;
  }
}

// Gated DeltaNet recurrence over the slots in order. in_proj_a/b are read once for
// all slots. The state after slot t goes to state_snap[t]; the live state ends after the last slot.
static __global__ void cuda_fused_gated_deltanet_recurrent_batch_kernel(
    SpecBuffers b, const uint16_t* __restrict__ d_in_proj_a, const uint16_t* __restrict__ d_in_proj_b, const float* __restrict__ d_A_log,
    const float* __restrict__ d_dt_bias, const float* __restrict__ d_norm_w, DeltaNetState dn, size_t state_offset) {
  constexpr int NT = N_SPEC_DRAFT;
  const int h = blockIdx.x;
  const int tid = threadIdx.x;
  const int qk_h = h / 3;

  __shared__ float s_q[128], s_k[128], s_v[128];
  __shared__ float s_alpha[NT], s_beta[NT];
  __shared__ float s_redA[4], s_redB[4];
  __shared__ float s_rms_scale;

  float a_arr[NT] = {}, b_arr[NT] = {};
  const uint16_t* row_a = d_in_proj_a + (size_t)h * D_MODEL;
  const uint16_t* row_b = d_in_proj_b + (size_t)h * D_MODEL;
  for (int i = tid; i < D_MODEL; i += 128) {
    float fa = __uint_as_float(((uint32_t)row_a[i]) << 16);
    float fb = __uint_as_float(((uint32_t)row_b[i]) << 16);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const float xv = b.x_norm[t][i];
      a_arr[t] += fa * xv;
      b_arr[t] += fb * xv;
    }
  }
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    a_arr[t] = warp_reduce_sum(a_arr[t]);
    b_arr[t] = warp_reduce_sum(b_arr[t]);
  }

  const float A_exp = expf(d_A_log[h]);
  const float dt_b = d_dt_bias[h];

#pragma unroll
  for (int t = 0; t < NT; ++t) {
    if (tid % 32 == 0) {
      s_redA[tid / 32] = a_arr[t];
      s_redB[tid / 32] = b_arr[t];
    }
    __syncthreads();
    if (tid == 0) {
      float av = s_redA[0] + s_redA[1] + s_redA[2] + s_redA[3];
      float bv = s_redB[0] + s_redB[1] + s_redB[2] + s_redB[3];
      float x_sp = av + dt_b;
      float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
      s_alpha[t] = expf(-A_exp * sp);
      s_beta[t] = 1.0f / (1.0f + expf(-bv));
    }
    __syncthreads();
  }

  const size_t col_off = state_offset + (size_t)h * (128 * 128) + tid * 128;
  float* state_col = dn.state + col_off;
  const float nw = d_norm_w[tid];

#pragma unroll
  for (int t = 0; t < NT; ++t) {
    s_q[tid] = b.qkv[t][qk_h * 128 + tid] * 0.0883883476f;
    s_k[tid] = b.qkv[t][2048 + qk_h * 128 + tid];
    s_v[tid] = b.qkv[t][4096 + h * 128 + tid];
    __syncthreads();

    const float alpha = s_alpha[t];
    const float beta = s_beta[t];

    float v_pred = 0.0f;
#pragma unroll 8
    for (int k = 0; k < 128; ++k) {
      v_pred += state_col[k] * s_k[k];
    }
    float delta_v = beta * (s_v[tid] - v_pred);

    float o_val = 0.0f;
    float* snap_col = t < NT - 1 ? dn.state_snap[t] + col_off : nullptr;
#pragma unroll 8
    for (int k = 0; k < 128; ++k) {
      float s_new = alpha * state_col[k] + s_k[k] * delta_v;
      state_col[k] = s_new;
      if (t < NT - 1) snap_col[k] = s_new;
      o_val += s_new * s_q[k];
    }

    float o_sq = warp_reduce_sum(o_val * o_val);
    if (tid % 32 == 0) s_redA[tid / 32] = o_sq;
    __syncthreads();
    if (tid == 0) {
      float tot_sq = s_redA[0] + s_redA[1] + s_redA[2] + s_redA[3];
      s_rms_scale = rsqrtf(tot_sq / 128.0f + RMS_NORM_EPS);
    }
    __syncthreads();

    float z_val = b.z[t][h * 128 + tid];
    float silu_z = z_val / (1.0f + expf(-z_val));
    b.attn_out[t][h * 128 + tid] = (o_val * s_rms_scale * nw) * silu_z;
    __syncthreads();
  }
}

void launch_deltanet_layer_batch(cudaStream_t stream, const GPUDeltaNetWeights* w_dn, const SpecBuffers& b, const DeltaNetState& dn,
                                 size_t state_offset, size_t hist_offset) {
  for (int t = 0; t < N_SPEC_DRAFT; ++t)
    cuda_rmsnorm_and_quant_q8K_kernel<<<1, 256, 0, stream>>>(b.x[t], w_dn->input_layernorm, b.x_norm[t], b.x_q8[t]);

  cuda_matvec_q5K_batch_kernel<BLOCKS_PER_COL>
      <<<DELTANET_QKV_DIM / 8, 256, 0, stream>>>(w_dn->in_proj_qkv, b.x_q8, b.qkv, DELTANET_QKV_DIM);
  cuda_matvec_q5K_batch_kernel<BLOCKS_PER_COL><<<DELTANET_Z_DIM / 8, 256, 0, stream>>>(w_dn->in_proj_z, b.x_q8, b.z, DELTANET_Z_DIM);

  cuda_deltanet_conv_prep_batch_kernel<<<DELTANET_QKV_DIM / 128, 128, 0, stream>>>(w_dn->conv1d_weight, b.qkv, dn, hist_offset);
  cuda_fused_gated_deltanet_recurrent_batch_kernel<<<DELTANET_V_HEADS, 128, 0, stream>>>(
      b, w_dn->in_proj_a, w_dn->in_proj_b, w_dn->A_log, w_dn->dt_bias, w_dn->norm_weight, dn, state_offset);

  for (int t = 0; t < N_SPEC_DRAFT; ++t)
    cuda_quantize_vec_to_q8K_kernel<BLOCKS_ATTN_OUT><<<1, 32, 0, stream>>>(b.attn_out[t], b.attn_q8[t]);
  cuda_matvec_q5K_batch_kernel<BLOCKS_ATTN_OUT><<<D_MODEL / 8, 256, 0, stream>>>(w_dn->out_proj, b.attn_q8, b.x, D_MODEL, true);
}

}  // namespace qwen38
