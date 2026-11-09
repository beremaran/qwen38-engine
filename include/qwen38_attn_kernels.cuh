#pragma once
#include "../src/kv/kv_format.hpp"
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
//     Both are stored as 32-value int8 blocks with an fp16 scale (see src/kv/kv_format.hpp).
// Shared by the engine (src/gpu/full_attn_16.cu) and the standalone numeric
// checker (tools/check_attn_decode.cu). static like the other shared
// non-template kernels in qwen38_arch.cuh: no relocatable device code, so
// each including TU needs its own copy of the host-side launch stub.

namespace qwen38 {

// Quantizes one value per lane to the KV format. The whole warp must call it: the
// 32 lanes are one quantization block. Writes lane's int8 and, from lane 0, the fp16 scale.
__device__ __forceinline__ void kv_quantize_store(float v, int8_t* q_out, uint16_t* s_out) {
  float a = fabsf(v);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, offset));
  const __half scale_h = __float2half(a / 127.0f);
  const float scale = __half2float(scale_h);
  const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
  const int q = max(-127, min(127, __float2int_rn(v * inv)));
  q_out[threadIdx.x % 32] = (int8_t)q;
  if (threadIdx.x % 32 == 0) *s_out = __half_as_ushort(scale_h);
}

// Grid (24, n_tokens). Per Q head: RMSNorm + partial RoPE, written back into the interleaved slot.
// Also (blocks 0..3 only) norm + RoPE of the layer's K and raw V, quantized into the cache slot.
static __global__ void cuda_attn_process_q_k_kernel(float* __restrict__ d_qz,           // [ATTN_QZ_DIM] Q processed in place
                                                    const float* __restrict__ d_k_raw,  // [ATTN_KV_DIM] k_proj output, 4 heads * 256
                                                    const float* __restrict__ d_v_raw,  // [ATTN_KV_DIM] v_proj output
                                                    const float* __restrict__ d_q_norm_w, const float* __restrict__ d_k_norm_w,
                                                    KvPos* __restrict__ d_ring,  // this layer's ring of cache slots
                                                    int ring_size,
                                                    int pos0,       // position of token 0; token i is at pos0 + i
                                                    int qz_stride,  // floats between consecutive tokens' qz / k_raw / v_raw
                                                    int kv_stride,
                                                    bool do_q  // false: only K and V are wanted (MTP prefill)
) {
  const int d = threadIdx.x;
  const int pos = pos0 + blockIdx.y;
  KvPos* d_slot = d_ring + (pos % ring_size);
  d_qz += (size_t)blockIdx.y * qz_stride;
  d_k_raw += (size_t)blockIdx.y * kv_stride;
  d_v_raw += (size_t)blockIdx.y * kv_stride;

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
      if (d < 32)
        k_final = s_val[d] * cos_a - s_val[d + 32] * sin_a;
      else
        k_final = s_val[d] * cos_a + s_val[d - 32] * sin_a;
    }
    const int blk = kv_head * (ATTN_HEAD_DIM / KV_QBLOCK) + d / KV_QBLOCK;
    kv_quantize_store(k_final, d_slot->k_q + kv_head * ATTN_HEAD_DIM + (d / KV_QBLOCK) * KV_QBLOCK, d_slot->k_s + blk);
    kv_quantize_store(d_v_raw[kv_head * ATTN_HEAD_DIM + d], d_slot->v_q + kv_head * ATTN_HEAD_DIM + (d / KV_QBLOCK) * KV_QBLOCK,
                      d_slot->v_s + blk);
    __syncthreads();  // s_val / s_red are reused by the Q phase below
  }

  // --- Q norm + partial RoPE, written back to its interleaved slot ---
  if (!do_q) return;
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
    if (d < 32)
      q_final = s_val[d] * cos_a - s_val[d + 32] * sin_a;
    else
      q_final = s_val[d] * cos_a + s_val[d - 32] * sin_a;
  }
  d_qz[q_head * 512 + d] = q_final;  // same slot; the gate half stays untouched
}

}  // namespace qwen38
