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
// beta = sigmoid(b), per token and value head. One warp per 8 tokens x 3 heads, so each weight
// load serves 8 tokens; a block's kGateWarps warps take consecutive head groups.
// Grid (ceil(tokens / 8), 16 / kGateWarps), block 32 * kGateWarps.
constexpr int kGateTokens = 8;
constexpr int kGateHeads = 3;
constexpr int kGateWarps = 4;
static __global__ void __launch_bounds__(32 * kGateWarps)
    cuda_prefill_deltanet_gates_kernel(const float* __restrict__ d_xn, const uint16_t* __restrict__ d_in_proj_a,
                                       const uint16_t* __restrict__ d_in_proj_b, const float* __restrict__ d_A_log,
                                       const float* __restrict__ d_dt_bias, float* __restrict__ d_alpha, float* __restrict__ d_beta,
                                       int n_tokens) {
  static_assert(DELTANET_V_HEADS % kGateHeads == 0 && D_MODEL % 128 == 0, "gate tiling");
  static_assert((DELTANET_V_HEADS / kGateHeads) % kGateWarps == 0, "whole head groups per block");
  const int t0 = blockIdx.x * kGateTokens, h0 = (blockIdx.y * kGateWarps + threadIdx.x / 32) * kGateHeads, lane = threadIdx.x % 32;
  float a[kGateTokens][kGateHeads] = {}, b[kGateTokens][kGateHeads] = {};
#pragma unroll 4
  for (int k = lane * 4; k < D_MODEL; k += 128) {
    float wa[kGateHeads][4], wb[kGateHeads][4];
#pragma unroll
    for (int h = 0; h < kGateHeads; ++h) {
      const uint2 ra = __ldg(reinterpret_cast<const uint2*>(d_in_proj_a + (size_t)(h0 + h) * D_MODEL + k));
      const uint2 rb = __ldg(reinterpret_cast<const uint2*>(d_in_proj_b + (size_t)(h0 + h) * D_MODEL + k));
      wa[h][0] = __uint_as_float(ra.x << 16), wa[h][1] = __uint_as_float(ra.x & 0xFFFF0000u);
      wa[h][2] = __uint_as_float(ra.y << 16), wa[h][3] = __uint_as_float(ra.y & 0xFFFF0000u);
      wb[h][0] = __uint_as_float(rb.x << 16), wb[h][1] = __uint_as_float(rb.x & 0xFFFF0000u);
      wb[h][2] = __uint_as_float(rb.y << 16), wb[h][3] = __uint_as_float(rb.y & 0xFFFF0000u);
    }
#pragma unroll
    for (int t = 0; t < kGateTokens; ++t) {
      if (t0 + t >= n_tokens) break;
      const float4 x = *reinterpret_cast<const float4*>(d_xn + (size_t)(t0 + t) * D_MODEL + k);
#pragma unroll
      for (int h = 0; h < kGateHeads; ++h) {
        a[t][h] += wa[h][0] * x.x + wa[h][1] * x.y + wa[h][2] * x.z + wa[h][3] * x.w;
        b[t][h] += wb[h][0] * x.x + wb[h][1] * x.y + wb[h][2] * x.z + wb[h][3] * x.w;
      }
    }
  }
#pragma unroll
  for (int t = 0; t < kGateTokens; ++t)
#pragma unroll
    for (int h = 0; h < kGateHeads; ++h)
      for (int offset = 16; offset > 0; offset >>= 1) {
        a[t][h] += __shfl_xor_sync(0xffffffff, a[t][h], offset);
        b[t][h] += __shfl_xor_sync(0xffffffff, b[t][h], offset);
      }
#pragma unroll
  for (int t = 0; t < kGateTokens; ++t)
#pragma unroll
    for (int h = 0; h < kGateHeads; ++h) {
      if (lane != t * kGateHeads + h || t0 + t >= n_tokens) continue;
      const int head = h0 + h;
      const float x_sp = a[t][h] + d_dt_bias[head];
      const float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
      d_alpha[(size_t)(t0 + t) * DELTANET_V_HEADS + head] = expf(-expf(d_A_log[head]) * sp);
      d_beta[(size_t)(t0 + t) * DELTANET_V_HEADS + head] = 1.0f / (1.0f + expf(-b[t][h]));
    }
}

// Causal depthwise conv1d (kernel 4) + SiLU over a batch, then L2 norm of the Q and K
// channel heads, in place on d_qkv[t][10240]. The batch is cut into chunks of kConvChunk
// tokens that run in parallel; in each, one thread per channel walks the tokens with the
// 3-deep history in registers. The history at each chunk start comes from
// cuda_prefill_deltanet_conv_bounds_kernel, which runs first and also advances the history
// that is carried across batches.
constexpr int kConvChunk = 64;

// Grid DELTANET_QKV_DIM / 128, block 128. d_bounds: [chunks][DELTANET_QKV_DIM][3].
static __global__ void cuda_prefill_deltanet_conv_bounds_kernel(const float* __restrict__ d_qkv, float* __restrict__ d_conv_history,
                                                                float* __restrict__ d_bounds, int n_tokens) {
  const int c = blockIdx.x * 128 + threadIdx.x;
  float* hist = d_conv_history + (size_t)c * (CONV_KERNEL - 1);
  const auto raw = [&](int t) { return t < 0 ? hist[t + CONV_KERNEL - 1] : d_qkv[(size_t)t * DELTANET_QKV_DIM + c]; };
  const int chunks = (n_tokens + kConvChunk - 1) / kConvChunk;
  for (int j = 0; j < chunks; ++j)
    for (int i = 0; i < CONV_KERNEL - 1; ++i)
      d_bounds[((size_t)j * DELTANET_QKV_DIM + c) * (CONV_KERNEL - 1) + i] = raw(j * kConvChunk - (CONV_KERNEL - 1) + i);
  float next[CONV_KERNEL - 1];
  for (int i = 0; i < CONV_KERNEL - 1; ++i) next[i] = raw(n_tokens - (CONV_KERNEL - 1) + i);
  for (int i = 0; i < CONV_KERNEL - 1; ++i) hist[i] = next[i];
}

// Grid (DELTANET_QKV_DIM / 128, chunks), block 128.
static __global__ void cuda_prefill_deltanet_conv_kernel(const float* __restrict__ d_conv_weight, float* __restrict__ d_qkv,
                                                         const float* __restrict__ d_bounds, int n_tokens) {
  const int c = blockIdx.x * 128 + threadIdx.x;
  __shared__ float s_red[4];
  const float* bound = d_bounds + ((size_t)blockIdx.y * DELTANET_QKV_DIM + c) * (CONV_KERNEL - 1);
  float h0 = bound[0], h1 = bound[1], h2 = bound[2];
  const float* w = d_conv_weight + (size_t)c * CONV_KERNEL;
  const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
  const bool l2 = blockIdx.x < 2 * DELTANET_QK_HEADS;
  const int t_end = min(n_tokens, (int)(blockIdx.y + 1) * kConvChunk);
  for (int t = blockIdx.y * kConvChunk; t < t_end; ++t) {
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
}

// Gated delta-rule recurrence over the batch. Each warp owns 16 value columns of one head
// (grid 48 * 8, block 32). Column c is split over a lane pair: lane 2c + half keeps state
// rows [64 * half, 64 * half + 64) of column c in registers for the whole batch, and the two
// halves join with one shuffle. The next token's q, k, v and gates are loaded while the
// current one computes. The raw output o goes to the token's V slot of d_qkv (read just
// before), in place; cuda_prefill_deltanet_out_q8_kernel then norms, gates and quantizes it.
constexpr int kRecurSplit = DELTANET_HEAD_DIM / 16;
static __global__ void __launch_bounds__(32)
    cuda_prefill_deltanet_recurrent_kernel(float* __restrict__ d_qkv, const float* __restrict__ d_alpha, const float* __restrict__ d_beta,
                                           float* __restrict__ d_state, int n_tokens) {
  const int h = blockIdx.x / kRecurSplit, lane = threadIdx.x;
  const int col = (blockIdx.x % kRecurSplit) * 16 + lane / 2, half = lane % 2;
  const int qk_h = h / 3;
  __shared__ float4 s_q[2][32], s_k[2][32];

  float* state_part = d_state + (size_t)h * (128 * 128) + col * 128 + half * 64;
  float st[64];
#pragma unroll
  for (int k = 0; k < 64; ++k) st[k] = state_part[k];

  const auto qkv_row = [&](int t) { return d_qkv + (size_t)t * DELTANET_QKV_DIM; };
  float4 nq = reinterpret_cast<const float4*>(qkv_row(0) + qk_h * 128)[lane];
  float4 nk = reinterpret_cast<const float4*>(qkv_row(0) + 2048 + qk_h * 128)[lane];
  float nv = qkv_row(0)[4096 + h * 128 + col];
  float nalpha = d_alpha[h], nbeta = d_beta[h];

  for (int t = 0; t < n_tokens; ++t) {
    const int buf = t & 1;
    constexpr float kQScale = 0.0883883476f;
    s_q[buf][lane] = make_float4(nq.x * kQScale, nq.y * kQScale, nq.z * kQScale, nq.w * kQScale);
    s_k[buf][lane] = nk;
    const float v = nv, alpha = nalpha, beta = nbeta;
    __syncwarp();
    if (t + 1 < n_tokens) {
      nq = reinterpret_cast<const float4*>(qkv_row(t + 1) + qk_h * 128)[lane];
      nk = reinterpret_cast<const float4*>(qkv_row(t + 1) + 2048 + qk_h * 128)[lane];
      nv = qkv_row(t + 1)[4096 + h * 128 + col];
      nalpha = d_alpha[(size_t)(t + 1) * DELTANET_V_HEADS + h];
      nbeta = d_beta[(size_t)(t + 1) * DELTANET_V_HEADS + h];
    }
    const float* kf = reinterpret_cast<const float*>(s_k[buf]) + half * 64;
    const float* qf = reinterpret_cast<const float*>(s_q[buf]) + half * 64;
    // 2 partial sums each (measured best): one long FMA chain would leave the warp waiting on FMA latency,
    // and there are only a few warps per SM to hide it.
    constexpr int kParts = 2;
    float vp[kParts] = {}, op[kParts] = {};
#pragma unroll
    for (int k = 0; k < 64; ++k) vp[k % kParts] += st[k] * kf[k];
    float v_pred = vp[0] + vp[1];
    v_pred += __shfl_xor_sync(0xffffffff, v_pred, 1);   // commutative: both lanes get the same sum
    const float delta_v = beta * (v - alpha * v_pred);  // the state decays before the delta rule reads it
#pragma unroll
    for (int k = 0; k < 64; ++k) {
      st[k] = alpha * st[k] + kf[k] * delta_v;
      op[k % kParts] += st[k] * qf[k];
    }
    float o = op[0] + op[1];
    o += __shfl_xor_sync(0xffffffff, o, 1);
    if (half == 0) qkv_row(t)[4096 + h * 128 + col] = o;
  }
#pragma unroll
  for (int k = 0; k < 64; ++k) state_part[k] = st[k];
}

// Embedding rows of the batch's tokens from the bf16 table (mapped host memory): fp32 into x,
// bf16 into emb (kept for the MTP head). Grid tokens, block 256.
static __global__ void cuda_prefill_embed_kernel(const uint16_t* __restrict__ table, const int* __restrict__ tokens, float* __restrict__ x,
                                                 uint16_t* __restrict__ emb) {
  const int t = blockIdx.x;
  const uint4* row = reinterpret_cast<const uint4*>(table + (size_t)tokens[t] * D_MODEL);
  for (int i = threadIdx.x; i < D_MODEL / 8; i += blockDim.x) {
    const uint4 v = row[i];
    if (emb) reinterpret_cast<uint4*>(emb + (size_t)t * D_MODEL)[i] = v;
    if (x) {
      const uint32_t w[4] = {v.x, v.y, v.z, v.w};
      float4* o = reinterpret_cast<float4*>(x + (size_t)t * D_MODEL + i * 8);
      o[0] = make_float4(__uint_as_float(w[0] << 16), __uint_as_float(w[0] & 0xFFFF0000u), __uint_as_float(w[1] << 16),
                         __uint_as_float(w[1] & 0xFFFF0000u));
      o[1] = make_float4(__uint_as_float(w[2] << 16), __uint_as_float(w[2] & 0xFFFF0000u), __uint_as_float(w[3] << 16),
                         __uint_as_float(w[3] & 0xFFFF0000u));
    }
  }
}

}  // namespace qwen38
