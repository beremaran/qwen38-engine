#pragma once
#include <cuda_fp16.h>

#include "include/qwen38_common.hpp"

// Batched (many tokens per launch) counterparts of the decode kernels that are not
// plain matrix products: norms, the DeltaNet conv / recurrence / gates. They compute
// the same math as the single-token kernels in include/qwen38_*_kernels.cuh and
// src/gpu/deltanet_48.cu, over a batch of consecutive tokens in order.

namespace qwen38 {

namespace prefill_detail {

__device__ __forceinline__ float block_sum_128(float v, float* s_red) {
  for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffff, v, offset);
  __syncthreads();
  if (threadIdx.x % 32 == 0) s_red[threadIdx.x / 32] = v;
  __syncthreads();
  return s_red[0] + s_red[1] + s_red[2] + s_red[3];
}

}  // namespace prefill_detail

// y = x * rsqrt(mean(x^2) + eps) * (1 + w), one block per token. Writes fp16 to
// out_h[t*ld_out + col_off ...] and, when out_f is non-null, fp32 to out_f[t*D_MODEL ...].
static __global__ void cuda_prefill_rmsnorm_kernel(const float* __restrict__ d_x, const float* __restrict__ d_norm_w,
                                                   float* __restrict__ out_f, __half* __restrict__ out_h, int ld_out, int col_off) {
  __shared__ float s_red[8];
  const float* x = d_x + (size_t)blockIdx.x * D_MODEL;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < D_MODEL; i += 256) ss += x[i] * x[i];
  for (int offset = 16; offset > 0; offset >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, offset);
  if (threadIdx.x % 32 == 0) s_red[threadIdx.x / 32] = ss;
  __syncthreads();
  float total = 0.0f;
  for (int w = 0; w < 8; ++w) total += s_red[w];
  const float inv_rms = rsqrtf(total / (float)D_MODEL + RMS_NORM_EPS);
  for (int i = threadIdx.x; i < D_MODEL; i += 256) {
    const float v = x[i] * inv_rms * (1.0f + d_norm_w[i]);
    if (out_f) out_f[(size_t)blockIdx.x * D_MODEL + i] = v;
    out_h[(size_t)blockIdx.x * ld_out + col_off + i] = __float2half(v);
  }
}

// DeltaNet gates from the fp32 normed input: alpha = exp(-exp(A_log) * softplus(a + dt_bias)),
// beta = sigmoid(b), per token and value head. Grid (48, tokens), block 128.
static __global__ void cuda_prefill_deltanet_gates_kernel(const float* __restrict__ d_xn, const uint16_t* __restrict__ d_in_proj_a,
                                                          const uint16_t* __restrict__ d_in_proj_b, const float* __restrict__ d_A_log,
                                                          const float* __restrict__ d_dt_bias, float* __restrict__ d_alpha,
                                                          float* __restrict__ d_beta) {
  const int h = blockIdx.x, t = blockIdx.y;
  __shared__ float s_red[4];
  const float* xn = d_xn + (size_t)t * D_MODEL;
  const uint16_t* row_a = d_in_proj_a + (size_t)h * D_MODEL;
  const uint16_t* row_b = d_in_proj_b + (size_t)h * D_MODEL;
  float a = 0.0f, b = 0.0f;
  for (int i = threadIdx.x; i < D_MODEL; i += 128) {
    const float x = xn[i];
    a += __uint_as_float(((uint32_t)row_a[i]) << 16) * x;
    b += __uint_as_float(((uint32_t)row_b[i]) << 16) * x;
  }
  const float a_sum = prefill_detail::block_sum_128(a, s_red);
  const float b_sum = prefill_detail::block_sum_128(b, s_red);
  if (threadIdx.x == 0) {
    const float x_sp = a_sum + d_dt_bias[h];
    const float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
    d_alpha[(size_t)t * DELTANET_V_HEADS + h] = expf(-expf(d_A_log[h]) * sp);
    d_beta[(size_t)t * DELTANET_V_HEADS + h] = 1.0f / (1.0f + expf(-b_sum));
  }
}

// Causal depthwise conv1d (kernel 4) + SiLU over a batch, then L2 norm of the Q and K
// channel heads, in place on d_qkv[t][10240]. One thread per channel walks the tokens,
// so the 3-deep history stays in registers; history is carried across batches.
static __global__ void cuda_prefill_deltanet_conv_kernel(const float* __restrict__ d_conv_weight, float* __restrict__ d_qkv,
                                                         float* __restrict__ d_conv_history, int n_tokens) {
  const int c = blockIdx.x * 128 + threadIdx.x;
  __shared__ float s_red[4];
  float* hist = d_conv_history + (size_t)c * (CONV_KERNEL - 1);
  float h0 = hist[0], h1 = hist[1], h2 = hist[2];
  const float* w = d_conv_weight + (size_t)c * CONV_KERNEL;
  const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
  const bool l2 = blockIdx.x < 2 * DELTANET_QK_HEADS;
  for (int t = 0; t < n_tokens; ++t) {
    float* p = d_qkv + (size_t)t * DELTANET_QKV_DIM + c;
    const float cur = *p;
    const float conv = w0 * h0 + w1 * h1 + w2 * h2 + w3 * cur;
    float v = conv / (1.0f + expf(-conv));
    h0 = h1;
    h1 = h2;
    h2 = cur;
    if (l2) v *= rsqrtf(prefill_detail::block_sum_128(v * v, s_red) + RMS_NORM_EPS);
    *p = v;
  }
  hist[0] = h0;
  hist[1] = h1;
  hist[2] = h2;
}

// Gated delta-rule recurrence over the batch, one block per value head. Thread v owns
// state row v (128 floats) in registers for the whole batch. Output is the per-head
// RMS-normed, SiLU(z)-gated value, written as fp16 for the out_proj GEMM.
static __global__ void __launch_bounds__(128)
    cuda_prefill_deltanet_recurrent_kernel(const float* __restrict__ d_qkv, const float* __restrict__ d_z,
                                           const float* __restrict__ d_alpha, const float* __restrict__ d_beta,
                                           const float* __restrict__ d_norm_w, float* __restrict__ d_state, __half* __restrict__ d_out,
                                           int n_tokens) {
  const int h = blockIdx.x, tid = threadIdx.x;
  const int qk_h = h / 3;
  __shared__ float s_q[128], s_k[128];
  __shared__ float s_red[4];

  float* state_col = d_state + (size_t)h * (128 * 128) + tid * 128;
  float st[128];
#pragma unroll
  for (int k = 0; k < 128; ++k) st[k] = state_col[k];
  const float nw = d_norm_w[tid];

  for (int t = 0; t < n_tokens; ++t) {
    const float* qkv = d_qkv + (size_t)t * DELTANET_QKV_DIM;
    __syncthreads();
    s_q[tid] = qkv[qk_h * 128 + tid] * 0.0883883476f;
    s_k[tid] = qkv[2048 + qk_h * 128 + tid];
    const float v = qkv[4096 + h * 128 + tid];
    __syncthreads();
    const float alpha = d_alpha[(size_t)t * DELTANET_V_HEADS + h];
    const float beta = d_beta[(size_t)t * DELTANET_V_HEADS + h];

    float v_pred = 0.0f;
#pragma unroll
    for (int k = 0; k < 128; ++k) v_pred += st[k] * s_k[k];
    const float delta_v = beta * (v - v_pred);
    float o = 0.0f;
#pragma unroll
    for (int k = 0; k < 128; ++k) {
      st[k] = alpha * st[k] + s_k[k] * delta_v;
      o += st[k] * s_q[k];
    }
    const float scale = rsqrtf(prefill_detail::block_sum_128(o * o, s_red) / 128.0f + RMS_NORM_EPS);
    const float z = d_z[(size_t)t * DELTANET_Z_DIM + h * 128 + tid];
    d_out[(size_t)t * DELTANET_Z_DIM + h * 128 + tid] = __float2half((o * scale * nw) * (z / (1.0f + expf(-z))));
  }
#pragma unroll
  for (int k = 0; k < 128; ++k) state_col[k] = st[k];
}

}  // namespace qwen38
