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

__device__ __forceinline__ float warp_allreduce_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffff, v, offset);
  return v;
}

__device__ __forceinline__ float dot4(float4 a, float4 b) {
  return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

// The rank-1 update, spelled out so the forward kernel and the replay round the same way.
__device__ __forceinline__ void dn_update(float4& st, float alpha, float4 k, float delta) {
  st.x = __fmaf_rn(k.x, delta, __fmul_rn(alpha, st.x));
  st.y = __fmaf_rn(k.y, delta, __fmul_rn(alpha, st.y));
  st.z = __fmaf_rn(k.z, delta, __fmul_rn(alpha, st.z));
  st.w = __fmaf_rn(k.w, delta, __fmul_rn(alpha, st.w));
}

constexpr size_t kDnLayerStateFloats = (size_t)DELTANET_V_HEADS * DELTANET_HEAD_DIM * DELTANET_HEAD_DIM;
constexpr size_t kDnLayerHistFloats = (size_t)DELTANET_QKV_DIM * (CONV_KERNEL - 1);

constexpr int kDnWarps = 16;
constexpr int kDnColsPerWarp = DELTANET_HEAD_DIM / kDnWarps;

// Gated DeltaNet recurrence over the slots in order, one block per value head.
// The state is [head][v column][k]. Warp w keeps columns 8w..8w+7 in registers;
// lane l owns k = 4l..4l+3, so every state load and store is a coalesced float4.
// The state before the step goes to state_prev and each slot's update to the step log.
static __global__ void __launch_bounds__(kDnWarps * 32)
    cuda_fused_gated_deltanet_recurrent_batch_kernel(SpecBuffers b, const uint16_t* __restrict__ d_in_proj_a,
                                                     const uint16_t* __restrict__ d_in_proj_b, const float* __restrict__ d_A_log,
                                                     const float* __restrict__ d_dt_bias, const float* __restrict__ d_norm_w,
                                                     DeltaNetState dn, int dn_idx) {
  constexpr int NT = N_SPEC_DRAFT;
  constexpr int HD = DELTANET_HEAD_DIM;
  const int h = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int lane = tid % 32;
  const int qk_h = h / 3;

  __shared__ float4 s_q[NT][HD / 4], s_k[NT][HD / 4];
  __shared__ float s_v[NT][HD], s_o[NT][HD];
  __shared__ float s_redA[kDnWarps][NT], s_redB[kDnWarps][NT];
  __shared__ float s_alpha[NT], s_beta[NT], s_rms_scale[NT];

  float a_arr[NT] = {}, b_arr[NT] = {};
  const uint16_t* row_a = d_in_proj_a + (size_t)h * D_MODEL;
  const uint16_t* row_b = d_in_proj_b + (size_t)h * D_MODEL;
  for (int i = tid; i < D_MODEL; i += kDnWarps * 32) {
    const float fa = __uint_as_float(((uint32_t)row_a[i]) << 16);
    const float fb = __uint_as_float(((uint32_t)row_b[i]) << 16);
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
    if (lane == 0) {
      s_redA[warp][t] = a_arr[t];
      s_redB[warp][t] = b_arr[t];
    }
  }
  for (int i = tid; i < NT * HD; i += kDnWarps * 32) {
    const int t = i / HD, j = i % HD;
    reinterpret_cast<float*>(s_q[t])[j] = b.qkv[t][qk_h * HD + j] * 0.0883883476f;
    reinterpret_cast<float*>(s_k[t])[j] = b.qkv[t][2048 + qk_h * HD + j];
    s_v[t][j] = b.qkv[t][4096 + h * HD + j];
  }
  __syncthreads();
  if (tid < NT) {
    float av = 0.0f, bv = 0.0f;
    for (int w = 0; w < kDnWarps; ++w) {
      av += s_redA[w][tid];
      bv += s_redB[w][tid];
    }
    const float x_sp = av + d_dt_bias[h];
    const float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
    s_alpha[tid] = expf(-expf(d_A_log[h]) * sp);
    s_beta[tid] = 1.0f / (1.0f + expf(-bv));
  }
  __syncthreads();

  DeltaNetStepLog& log = dn.log[dn_idx];
  if (tid < NT) log.alpha[tid][h] = s_alpha[tid];
  if (h % 3 == 0) {
    for (int i = tid; i < NT * HD; i += kDnWarps * 32) {
      const int t = i / HD, j = i % HD;
      log.k[t][qk_h * HD + j] = reinterpret_cast<const float*>(s_k[t])[j];
    }
  }

  const size_t head_off = (size_t)dn_idx * kDnLayerStateFloats + (size_t)h * (HD * HD);
  float4 st[kDnColsPerWarp];
#pragma unroll
  for (int c = 0; c < kDnColsPerWarp; ++c) {
    const size_t at = head_off + (size_t)(warp * kDnColsPerWarp + c) * HD;
    st[c] = reinterpret_cast<const float4*>(dn.state + at)[lane];
    reinterpret_cast<float4*>(dn.state_prev + at)[lane] = st[c];
  }

#pragma unroll
  for (int t = 0; t < NT; ++t) {
    const float alpha = s_alpha[t];
    const float beta = s_beta[t];
    const float4 k4 = s_k[t][lane];
    const float4 q4 = s_q[t][lane];
#pragma unroll
    for (int c = 0; c < kDnColsPerWarp; ++c) {
      const int col = warp * kDnColsPerWarp + c;
      // The state decays before the delta rule reads it: v_pred = (alpha * S) . k.
      const float delta_v = beta * (s_v[t][col] - alpha * warp_allreduce_sum(dot4(st[c], k4)));
      dn_update(st[c], alpha, k4, delta_v);
      if (lane == 0) log.delta[t][h * HD + col] = delta_v;
      const float o = warp_allreduce_sum(dot4(st[c], q4));
      if (lane == 0) s_o[t][col] = o;
    }
  }
#pragma unroll
  for (int c = 0; c < kDnColsPerWarp; ++c) {
    reinterpret_cast<float4*>(dn.state + head_off + (size_t)(warp * kDnColsPerWarp + c) * HD)[lane] = st[c];
  }
  __syncthreads();

  if (warp < NT) {
    float sq = 0.0f;
    for (int j = lane; j < HD; j += 32) sq += s_o[warp][j] * s_o[warp][j];
    sq = warp_allreduce_sum(sq);
    if (lane == 0) s_rms_scale[warp] = rsqrtf(sq / (float)HD + RMS_NORM_EPS);
  }
  __syncthreads();

  for (int i = tid; i < NT * HD; i += kDnWarps * 32) {
    const int t = i / HD, j = i % HD;
    const float z_val = b.z[t][h * HD + j];
    const float silu_z = z_val / (1.0f + expf(-z_val));
    b.attn_out[t][h * HD + j] = (s_o[t][j] * s_rms_scale[t] * d_norm_w[j]) * silu_z;
  }
}

// One block per (layer, head): state = state_prev, then the logged updates of slots 0..slot.
static __global__ void __launch_bounds__(kDnWarps * 32) cuda_deltanet_replay_kernel(DeltaNetState dn, int slot) {
  constexpr int HD = DELTANET_HEAD_DIM;
  const int layer = blockIdx.x / DELTANET_V_HEADS;
  const int h = blockIdx.x % DELTANET_V_HEADS;
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const DeltaNetStepLog& log = dn.log[layer];
  const size_t head_off = (size_t)layer * kDnLayerStateFloats + (size_t)h * (HD * HD);
  for (int c = 0; c < kDnColsPerWarp; ++c) {
    const int col = warp * kDnColsPerWarp + c;
    const size_t at = head_off + (size_t)col * HD;
    float4 st = reinterpret_cast<const float4*>(dn.state_prev + at)[lane];
    for (int t = 0; t <= slot; ++t) {
      const float4 k4 = reinterpret_cast<const float4*>(log.k[t] + (h / 3) * HD)[lane];
      dn_update(st, log.alpha[t][h], k4, log.delta[t][h * HD + col]);
    }
    reinterpret_cast<float4*>(dn.state + at)[lane] = st;
  }
}

void launch_deltanet_replay(cudaStream_t stream, const DeltaNetState& dn, int slot, int n_layers) {
  cuda_deltanet_replay_kernel<<<n_layers * DELTANET_V_HEADS, kDnWarps * 32, 0, stream>>>(dn, slot);
}

void launch_deltanet_layer_batch(cudaStream_t stream, const GPUDeltaNetWeights* w_dn, const SpecBuffers& b, const DeltaNetState& dn,
                                 int dn_idx, const block_q8_32* hp_qkv) {
  cuda_rmsnorm_and_quant_q8K_batch_kernel<<<N_SPEC_DRAFT, 256, 0, stream>>>(b.x, w_dn->input_layernorm, b.x_norm, b.x_q8);

  if (hp_qkv)
    launch_matvec_qw_batch<BLOCKS_PER_COL>(stream, hp_qkv, b.x_q8, b.qkv, DELTANET_QKV_DIM);
  else
    launch_matvec_qw_batch<BLOCKS_PER_COL>(stream, w_dn->in_proj_qkv, b.x_q8, b.qkv, DELTANET_QKV_DIM);
  launch_matvec_qw_batch<BLOCKS_PER_COL>(stream, w_dn->in_proj_z, b.x_q8, b.z, DELTANET_Z_DIM);

  cuda_deltanet_conv_prep_batch_kernel<<<DELTANET_QKV_DIM / 128, 128, 0, stream>>>(w_dn->conv1d_weight, b.qkv, dn,
                                                                                   dn_idx * kDnLayerHistFloats);
  cuda_fused_gated_deltanet_recurrent_batch_kernel<<<DELTANET_V_HEADS, kDnWarps * 32, 0, stream>>>(
      b, w_dn->in_proj_a, w_dn->in_proj_b, w_dn->A_log, w_dn->dt_bias, w_dn->norm_weight, dn, dn_idx);

  cuda_quantize_vec_to_q8K_batch_kernel<<<dim3(BLOCKS_ATTN_OUT, N_SPEC_DRAFT), 32, 0, stream>>>(b.attn_out, b.attn_q8);
  launch_matvec_qw_batch<BLOCKS_ATTN_OUT>(stream, w_dn->out_proj, b.attn_q8, b.x, D_MODEL, true);
}

void launch_deltanet_layer_multi(cudaStream_t stream, const GPUDeltaNetWeights* w_dn, const MultiSpecBuffers& b,
                                 const DeltaNetState* const dns[], int n_sessions, int dn_idx, const block_q8_32* hp_qkv) {
  const int n_tok = n_sessions * N_SPEC_DRAFT;
  cuda_rmsnorm_and_quant_q8K_multi_kernel<<<n_tok, 256, 0, stream>>>(b.x, w_dn->input_layernorm, b.x_norm, b.x_q8);

  if (hp_qkv)
    launch_matvec_qw_multi<BLOCKS_PER_COL>(stream, hp_qkv, b.x_q8, b.qkv, DELTANET_QKV_DIM, n_sessions);
  else
    launch_matvec_qw_multi<BLOCKS_PER_COL>(stream, w_dn->in_proj_qkv, b.x_q8, b.qkv, DELTANET_QKV_DIM, n_sessions);
  launch_matvec_qw_multi<BLOCKS_PER_COL>(stream, w_dn->in_proj_z, b.x_q8, b.z, DELTANET_Z_DIM, n_sessions);

  for (int s = 0; s < n_sessions; ++s) {
    const SpecBuffers sb = b.slice(s);
    const DeltaNetState& dn = *dns[s];
    cuda_deltanet_conv_prep_batch_kernel<<<DELTANET_QKV_DIM / 128, 128, 0, stream>>>(w_dn->conv1d_weight, sb.qkv, dn,
                                                                                     dn_idx * kDnLayerHistFloats);
    cuda_fused_gated_deltanet_recurrent_batch_kernel<<<DELTANET_V_HEADS, kDnWarps * 32, 0, stream>>>(
        sb, w_dn->in_proj_a, w_dn->in_proj_b, w_dn->A_log, w_dn->dt_bias, w_dn->norm_weight, dn, dn_idx);
  }

  cuda_quantize_vec_to_q8K_multi_kernel<<<dim3(BLOCKS_ATTN_OUT, n_tok), 32, 0, stream>>>(b.attn_out, b.attn_q8);
  launch_matvec_qw_multi<BLOCKS_ATTN_OUT>(stream, w_dn->out_proj, b.attn_q8, b.x, D_MODEL, n_sessions, true);
}

}  // namespace qwen38
