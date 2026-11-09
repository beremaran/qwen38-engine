#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "qwen38_common.hpp"

namespace qwen38 {

class KvCache;

// One device pointer per speculative batch slot, passed to kernels by value.
template <typename T>
struct SlotPtrs {
  T* p[N_SPEC_DRAFT];
  __host__ __device__ T* operator[](int t) const { return p[t]; }
};

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) val += __shfl_down_sync(0xffffffff, val, offset);
  return val;
}

// One warp quantizes 256 floats into one Q8_K block. Lane l owns elements 8l..8l+7.
__device__ __forceinline__ void warp_quantize_q8K_block(const float* __restrict__ xb, block_q8_K* __restrict__ out, int lane) {
  float v[8];
  float max_abs = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    v[i] = xb[lane * 8 + i];
    max_abs = fmaxf(max_abs, fabsf(v[i]));
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) max_abs = fmaxf(max_abs, __shfl_xor_sync(0xffffffff, max_abs, offset));
  const float id = (max_abs > 0.0f) ? (127.0f / max_abs) : 0.0f;
  int bsum = 0;
  uint32_t packed[2] = {0, 0};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int q = max(-127, min(127, __float2int_rn(v[i] * id)));
    bsum += q;
    packed[i / 4] |= (uint32_t)(uint8_t)(int8_t)q << (8 * (i % 4));
  }
  bsum += __shfl_xor_sync(0xffffffff, bsum, 1);
  uint32_t* qs = reinterpret_cast<uint32_t*>(out->qs) + lane * 2;
  qs[0] = packed[0];
  qs[1] = packed[1];
  if (lane % 2 == 0) out->bsums[lane / 2] = (int16_t)bsum;
  if (lane == 0) out->d = max_abs / 127.0f;
}

// RMS norm of one D_MODEL vector by a 256-thread block, then Q8_K. d_x_norm_out may be null.
__device__ __forceinline__ void block_rmsnorm_and_quant_q8K(const float* __restrict__ d_x, const float* __restrict__ d_norm_w,
                                                            float* __restrict__ d_x_norm_out, block_q8_K* __restrict__ d_x_q8) {
  __shared__ float s_sum_sq[8];
  __shared__ float s_inv_rms;
  __shared__ float s_norm[D_MODEL];

  const int tid = threadIdx.x;
  const int warp_id = tid / 32;
  const int lane_id = tid % 32;

  float sum_sq = 0.0f;
  for (int i = tid; i < D_MODEL; i += 256) {
    float v = d_x[i];
    sum_sq += v * v;
  }
  sum_sq = warp_reduce_sum(sum_sq);
  if (lane_id == 0) s_sum_sq[warp_id] = sum_sq;
  __syncthreads();

  if (warp_id == 0) {
    float total = (lane_id < 8) ? s_sum_sq[lane_id] : 0.0f;
    total = warp_reduce_sum(total);
    if (lane_id == 0) s_inv_rms = rsqrtf(total / (float)D_MODEL + RMS_NORM_EPS);
  }
  __syncthreads();

  const float inv_rms = s_inv_rms;
  for (int i = tid; i < D_MODEL; i += 256) {
    float val = d_x[i] * inv_rms * (1.0f + d_norm_w[i]);
    s_norm[i] = val;
    if (d_x_norm_out) d_x_norm_out[i] = val;
  }
  __syncthreads();

  for (int b = warp_id; b < BLOCKS_PER_COL; b += 8) warp_quantize_q8K_block(s_norm + b * QK_K, d_x_q8 + b, lane_id);
}

// Launch with 256 threads.
static __global__ void cuda_rmsnorm_and_quant_q8K_kernel(const float* __restrict__ d_x, const float* __restrict__ d_norm_w,
                                                         float* __restrict__ d_x_norm_out, block_q8_K* __restrict__ d_x_q8) {
  block_rmsnorm_and_quant_q8K(d_x, d_norm_w, d_x_norm_out, d_x_q8);
}

// Launch with N_SPEC_DRAFT blocks of 256 threads, one block per slot. Null x_norm slots are not written.
static __global__ void cuda_rmsnorm_and_quant_q8K_batch_kernel(SlotPtrs<float> x, const float* __restrict__ d_norm_w,
                                                               SlotPtrs<float> x_norm, SlotPtrs<block_q8_K> x_q8) {
  const int t = blockIdx.x;
  block_rmsnorm_and_quant_q8K(x[t], d_norm_w, x_norm[t], x_q8[t]);
}

// One warp dots a Q4_K or Q5_K row against NT Q8_K vectors, reading each weight once.
// Lane l owns 4 bytes of every block: sub-block pair c = l / 8, offset 4 * (l % 8),
// so qs, qh and the activations load as 32-bit words and multiply with dp4a.
// out[t] is the full dot product on every lane.
template <int N_BLOCKS, int NT, typename Q8Ptr, class B>
__device__ __forceinline__ void cuda_warp_dot_qw(const B* __restrict__ w_row, const Q8Ptr (&x)[NT], int lane_id, float (&out)[NT]) {
  const int c = lane_id >> 3;
  const int o = (lane_id & 7) * 4;
  const int is = 2 * c;
  float acc[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

#pragma unroll 4
  for (int b = 0; b < N_BLOCKS; ++b) {
    const B& w = w_row[b];
    const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&w.d));
    int sc1, m1, sc2, m2;
    if (c < 2) {
      sc1 = w.scales[is] & 63;
      m1 = w.scales[is + 4] & 63;
      sc2 = w.scales[is + 1] & 63;
      m2 = w.scales[is + 5] & 63;
    } else {
      sc1 = (w.scales[is + 4] & 0xF) | ((w.scales[is - 4] >> 6) << 4);
      m1 = (w.scales[is + 4] >> 4) | ((w.scales[is - 0] >> 6) << 4);
      sc2 = (w.scales[is + 5] & 0xF) | ((w.scales[is - 3] >> 6) << 4);
      m2 = (w.scales[is + 5] >> 4) | ((w.scales[is + 1] >> 6) << 4);
    }
    const uint32_t qs = *reinterpret_cast<const uint32_t*>(w.qs + 32 * c + o);
    int q_lo, q_hi;
    if constexpr (kHasHighBit<B>) {
      const uint32_t qh = *reinterpret_cast<const uint32_t*>(w.qh + o);
      q_lo = int((qs & 0x0F0F0F0Fu) | (((qh >> is) & 0x01010101u) << 4));
      q_hi = int(((qs >> 4) & 0x0F0F0F0Fu) | (((qh >> (is + 1)) & 0x01010101u) << 4));
    } else {
      q_lo = int(qs & 0x0F0F0F0Fu);
      q_hi = int((qs >> 4) & 0x0F0F0F0Fu);
    }

#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const block_q8_K& xb = x[t][b];
      const int x_lo = *reinterpret_cast<const int*>(xb.qs + 64 * c + o);
      const int x_hi = *reinterpret_cast<const int*>(xb.qs + 64 * c + 32 + o);
      const int dot = sc1 * __dp4a(q_lo, x_lo, 0) + sc2 * __dp4a(q_hi, x_hi, 0);
      const int mins = m1 * __dp4a(0x01010101, x_lo, 0) + m2 * __dp4a(0x01010101, x_hi, 0);
      acc[t] += xb.d * (dm.x * float(dot) - dm.y * float(mins));
    }
  }
#pragma unroll
  for (int t = 0; t < NT; ++t) out[t] = warp_reduce_sum(acc[t]);
}

template <int N_BLOCKS, class B>
__device__ __forceinline__ float cuda_warp_dot_qw(const B* __restrict__ w_row, const block_q8_K* x_q8, int lane_id) {
  const block_q8_K* const x[1] = {x_q8};
  float out[1];
  cuda_warp_dot_qw<N_BLOCKS, 1>(w_row, x, lane_id, out);
  return out[0];
}

template <int N_BLOCKS, class B = block_qw>
__global__ void cuda_matvec_qw_kernel(const B* __restrict__ W, const block_q8_K* __restrict__ d_x_q8, float* __restrict__ d_out, int n_rows,
                                      bool add_residual = false) {
  const int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
  const int lane_id = threadIdx.x % 32;
  if (row < n_rows) {
    float sum = cuda_warp_dot_qw<N_BLOCKS>(W + (size_t)row * N_BLOCKS, d_x_q8, lane_id);
    if (lane_id == 0) {
      if (add_residual)
        d_out[row] += sum;
      else
        d_out[row] = sum;
    }
  }
}

template <int N_BLOCKS, class B = block_qw>
__global__ void cuda_matvec_qw_batch_kernel(const B* __restrict__ W, SlotPtrs<block_q8_K> x, SlotPtrs<float> out, int n_rows,
                                            bool add_residual = false) {
  const int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
  const int lane_id = threadIdx.x % 32;
  if (row < n_rows) {
    float s[N_SPEC_DRAFT];
    cuda_warp_dot_qw<N_BLOCKS, N_SPEC_DRAFT>(W + (size_t)row * N_BLOCKS, x.p, lane_id, s);
    if (lane_id == 0) {
#pragma unroll
      for (int t = 0; t < N_SPEC_DRAFT; ++t) out[t][row] = add_residual ? out[t][row] + s[t] : s[t];
    }
  }
}

// Launch with grid N_BLOCKS and 32 threads.
static __global__ void cuda_quantize_vec_to_q8K_kernel(const float* __restrict__ d_vec, block_q8_K* __restrict__ d_vec_q8) {
  warp_quantize_q8K_block(d_vec + blockIdx.x * QK_K, d_vec_q8 + blockIdx.x, threadIdx.x);
}

// Launch with grid (N_BLOCKS, N_SPEC_DRAFT) and 32 threads.
static __global__ void cuda_quantize_vec_to_q8K_batch_kernel(SlotPtrs<float> vec, SlotPtrs<block_q8_K> vec_q8) {
  const int t = blockIdx.y;
  warp_quantize_q8K_block(vec[t] + blockIdx.x * QK_K, vec_q8[t] + blockIdx.x, threadIdx.x);
}

// x[t] += sum over the 8 CPU workers of their partial FFN output for slot t.
static __global__ void cuda_add_cpu_partials_batch_kernel(SlotPtrs<float> x, const float* __restrict__ d_cpu_partials_8xNx5120) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= D_MODEL) return;
#pragma unroll
  for (int t = 0; t < N_SPEC_DRAFT; ++t) {
    float sum = x[t][idx];
#pragma unroll
    for (int c = 0; c < 8; ++c) sum += d_cpu_partials_8xNx5120[((size_t)c * N_SPEC_DRAFT + t) * D_MODEL + idx];
    x[t][idx] = sum;
  }
}

// Device scratch for one speculative batch, one buffer per slot.
struct SpecBuffers {
  SlotPtrs<float> x, x_norm, qkv, z, attn_out, mid;
  SlotPtrs<block_q8_K> x_q8, attn_q8, mid_q8;
};

// Per decode step, per DeltaNet layer: the values each slot's rank-1 state update used.
struct DeltaNetStepLog {
  float alpha[N_SPEC_DRAFT][DELTANET_V_HEADS];
  float k[N_SPEC_DRAFT][DELTANET_QK_HEADS * DELTANET_HEAD_DIM];
  float delta[N_SPEC_DRAFT][DELTANET_V_HEADS * DELTANET_HEAD_DIM];
};

// DeltaNet recurrent state and conv history. A decode step keeps the state from before
// the step in state_prev and logs its updates, so a rollback replays the kept slots;
// the conv history is small, so it is kept after each slot except the last.
struct DeltaNetState {
  float* state;
  float* hist;
  float* state_prev;
  DeltaNetStepLog* log;  // one per DeltaNet layer
  float* hist_snap[N_SPEC_DRAFT - 1];
};

void launch_ffn_gate_batch_kernel(cudaStream_t stream, const block_qw* w_gate_cpu, SlotPtrs<block_q8_K> x_q8, float* d_gate_vals);

void launch_ffn_gpu_hot_batch_kernel(cudaStream_t stream, const block_qw* w_gate_gpu, const block_qw* w_up_gpu, SlotPtrs<block_q8_K> x_q8,
                                     SlotPtrs<float> mid);

// dn_idx selects this layer inside every buffer of `dn`.
void launch_deltanet_layer_batch(cudaStream_t stream, const GPUDeltaNetWeights* w_dn, const SpecBuffers& b, const DeltaNetState& dn,
                                 int dn_idx);

// Sets every layer's state to the state after slot `slot` of the last decode step,
// bit-identical to what that step computed.
void launch_deltanet_replay(cudaStream_t stream, const DeltaNetState& dn, int slot);

void launch_full_attn_layer_batch(cudaStream_t stream, const GPUFullAttnWeights* w_fa, const SpecBuffers& b, KvCache& kv, int kv_layer,
                                  const int pos[N_SPEC_DRAFT]);

}  // namespace qwen38
