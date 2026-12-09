#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "qwen38_common.hpp"
#include "qwen38_mma_multi.cuh"

namespace qwen38 {

class KvCache;

// One device pointer per speculative batch slot, passed to kernels by value.
template <typename T>
struct SlotPtrs {
  T* p[N_SPEC_DRAFT];
  __host__ __device__ T* operator[](int t) const { return p[t]; }
};

// Device pointers for up to MAX_CONCURRENT_SESSIONS * N_SPEC_DRAFT tokens in one batched decode step.
template <typename T>
struct BatchPtrs {
  T* p[MAX_BATCH_TOKENS];
  __host__ __device__ T* operator[](int t) const { return p[t]; }
  __host__ __device__ SlotPtrs<T> slice(int s) const {
    SlotPtrs<T> out;
#pragma unroll
    for (int t = 0; t < N_SPEC_DRAFT; ++t) out.p[t] = p[s * N_SPEC_DRAFT + t];
    return out;
  }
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

// Multi-session version: launch with (S * N_SPEC_DRAFT) blocks of 256 threads.
static __global__ void cuda_rmsnorm_and_quant_q8K_multi_kernel(BatchPtrs<float> x, const float* __restrict__ d_norm_w,
                                                               BatchPtrs<float> x_norm, BatchPtrs<block_q8_K> x_q8) {
  const int t = blockIdx.x;
  block_rmsnorm_and_quant_q8K(x[t], d_norm_w, x_norm[t], x_q8[t]);
}

// One warp dots R weight rows (block_q4_K, block_q5_K, or block_q8_32) against NT Q8_K vectors.
template <int N_BLOCKS, int NT, int R, typename BlockT, typename Q8Ptr>
__device__ __forceinline__ void cuda_warp_dot_qw_rows(const BlockT* const (&w_rows)[R], const Q8Ptr (&x)[NT], int lane_id,
                                                      float (&out)[R][NT]) {
  static_assert(sizeof(BlockT) % 16 == 0, "weight block must be 16-byte aligned");
  const int sub = lane_id & 7, bl = lane_id >> 3;
  float acc[R][NT];
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;

  if constexpr (std::is_same_v<BlockT, block_q8_32>) {
    // Lane owns sub-block `sub` (32 weights = 2 uint4s) of block `b0 + bl`.
#pragma unroll
    for (int b0 = 0; b0 < N_BLOCKS; b0 += 4) {
      const int b = b0 + bl;
      if (N_BLOCKS % 4 != 0 && b >= N_BLOCKS) break;
      uint4 q0[R], q1[R];
      float wd[R];
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const block_q8_32& wb = w_rows[r][b];
        const uint4* p = reinterpret_cast<const uint4*>(wb.qs + 32 * sub);
        q0[r] = p[0];
        q1[r] = p[1];
        wd[r] = __half2float(*reinterpret_cast<const __half*>(&wb.d[sub]));
      }
      int xv[NT][8];
      float xd[NT];
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        const block_q8_K& xb = x[t][b];
        const int* xp = reinterpret_cast<const int*>(xb.qs + 32 * sub);
#pragma unroll
        for (int i = 0; i < 8; ++i) xv[t][i] = xp[i];
        xd[t] = xb.d;
      }
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const int wv[8] = {int(q0[r].x), int(q0[r].y), int(q0[r].z), int(q0[r].w),
                           int(q1[r].x), int(q1[r].y), int(q1[r].z), int(q1[r].w)};
#pragma unroll
        for (int t = 0; t < NT; ++t) {
          int dot = 0;
#pragma unroll
          for (int i = 0; i < 8; ++i) dot = __dp4a(wv[i], xv[t][i], dot);
          acc[r][t] += xd[t] * wd[r] * float(dot);
        }
      }
    }
  } else {
    const int c = sub >> 1, h = sub & 1;
    const int is = 2 * c;
    constexpr int kQsOff = kHasHighBit<BlockT> ? 3 : 1;  // header (1) + optional qh (2)
#pragma unroll
    for (int b0 = 0; b0 < N_BLOCKS; b0 += 4) {
      const int b = b0 + bl;
      if (N_BLOCKS % 4 != 0 && b >= N_BLOCKS) break;
      uint4 hdr[R], q[R], qh[R];
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const uint4* p = reinterpret_cast<const uint4*>(w_rows[r] + b);
        hdr[r] = p[0];
        if constexpr (kHasHighBit<BlockT>) qh[r] = p[1 + h];
        q[r] = p[kQsOff + 2 * c + h];
      }
      int x_lo[NT][4], x_hi[NT][4], xsum_lo[NT], xsum_hi[NT];
      float xd[NT];
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        const block_q8_K& xb = x[t][b];
        const int* lo = reinterpret_cast<const int*>(xb.qs + 64 * c + 16 * h);
        const int* hi = reinterpret_cast<const int*>(xb.qs + 64 * c + 32 + 16 * h);
        int s_lo = 0, s_hi = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          x_lo[t][i] = lo[i];
          x_hi[t][i] = hi[i];
          s_lo = __dp4a(0x01010101, x_lo[t][i], s_lo);
          s_hi = __dp4a(0x01010101, x_hi[t][i], s_hi);
        }
        xsum_lo[t] = s_lo;
        xsum_hi[t] = s_hi;
        xd[t] = xb.d;
      }
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const uint32_t hw[4] = {hdr[r].x, hdr[r].y, hdr[r].z, hdr[r].w};
        const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&hw[0]));
        const uint8_t* scales = reinterpret_cast<const uint8_t*>(&hw[1]);
        int sc1, m1, sc2, m2;
        if (c < 2) {
          sc1 = scales[is] & 63;
          m1 = scales[is + 4] & 63;
          sc2 = scales[is + 1] & 63;
          m2 = scales[is + 5] & 63;
        } else {
          sc1 = (scales[is + 4] & 0xF) | ((scales[is - 4] >> 6) << 4);
          m1 = (scales[is + 4] >> 4) | ((scales[is - 0] >> 6) << 4);
          sc2 = (scales[is + 5] & 0xF) | ((scales[is - 3] >> 6) << 4);
          m2 = (scales[is + 5] >> 4) | ((scales[is + 1] >> 6) << 4);
        }
        const uint32_t qw[4] = {q[r].x, q[r].y, q[r].z, q[r].w};
        uint32_t qhw[4];
        if constexpr (kHasHighBit<BlockT>) {
          qhw[0] = qh[r].x;
          qhw[1] = qh[r].y;
          qhw[2] = qh[r].z;
          qhw[3] = qh[r].w;
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
          int dot_lo = 0, dot_hi = 0;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            uint32_t lo_b = qw[i] & 0x0F0F0F0Fu;
            uint32_t hi_b = (qw[i] >> 4) & 0x0F0F0F0Fu;
            if constexpr (kHasHighBit<BlockT>) {
              lo_b |= ((qhw[i] >> (2 * c)) & 0x01010101u) << 4;
              hi_b |= ((qhw[i] >> (2 * c + 1)) & 0x01010101u) << 4;
            }
            dot_lo = __dp4a(int(lo_b), x_lo[t][i], dot_lo);
            dot_hi = __dp4a(int(hi_b), x_hi[t][i], dot_hi);
          }
          const int dot = sc1 * dot_lo + sc2 * dot_hi;
          const int mins = m1 * xsum_lo[t] + m2 * xsum_hi[t];
          acc[r][t] += xd[t] * (dm.x * float(dot) - dm.y * float(mins));
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int t = 0; t < NT; ++t) out[r][t] = warp_reduce_sum(acc[r][t]);
}

template <int N_BLOCKS, int NT, typename BlockT, typename Q8Ptr>
__device__ __forceinline__ void cuda_warp_dot_qw(const BlockT* __restrict__ w_row, const Q8Ptr (&x)[NT], int lane_id,
                                                 float (&out)[NT]) {
  const BlockT* const rows[1] = {w_row};
  float o[1][NT];
  cuda_warp_dot_qw_rows<N_BLOCKS, NT, 1>(rows, x, lane_id, o);
#pragma unroll
  for (int t = 0; t < NT; ++t) out[t] = o[0][t];
}

template <int N_BLOCKS, typename BlockT>
__device__ __forceinline__ float cuda_warp_dot_qw(const BlockT* __restrict__ w_row, const block_q8_K* x_q8, int lane_id) {
  const block_q8_K* const x[1] = {x_q8};
  float out[1];
  cuda_warp_dot_qw<N_BLOCKS, 1>(w_row, x, lane_id, out);
  return out[0];
}

template <int N_BLOCKS, typename BlockT>
__global__ void cuda_matvec_qw_kernel(const BlockT* __restrict__ W, const block_q8_K* __restrict__ d_x_q8, float* __restrict__ d_out,
                                      int n_rows, bool add_residual = false) {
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

template <int N_BLOCKS>
constexpr int kBatchRowsPerWarp = N_BLOCKS > 20 ? 2 : 4;

template <int N_BLOCKS, typename BlockT>
__global__ void cuda_matvec_qw_batch_kernel(const BlockT* __restrict__ W, SlotPtrs<block_q8_K> x, SlotPtrs<float> out, int n_rows,
                                            bool add_residual = false) {
  constexpr int R = kBatchRowsPerWarp<N_BLOCKS>;
  const int row0 = (blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32)) * R;
  const int lane_id = threadIdx.x % 32;
  if (row0 >= n_rows) return;
  const BlockT* rows[R];
#pragma unroll
  for (int r = 0; r < R; ++r) rows[r] = W + (size_t)min(row0 + r, n_rows - 1) * N_BLOCKS;
  float s[R][N_SPEC_DRAFT];
  cuda_warp_dot_qw_rows<N_BLOCKS, N_SPEC_DRAFT, R>(rows, x.p, lane_id, s);
  if (lane_id == 0) {
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (row0 + r >= n_rows) break;
#pragma unroll
      for (int t = 0; t < N_SPEC_DRAFT; ++t) out[t][row0 + r] = add_residual ? out[t][row0 + r] + s[r][t] : s[r][t];
    }
  }
}

template <int N_BLOCKS, typename BlockT>
void launch_matvec_qw_batch(cudaStream_t stream, const BlockT* W, SlotPtrs<block_q8_K> x, SlotPtrs<float> out, int n_rows,
                            bool add_residual = false) {
  constexpr int R = kBatchRowsPerWarp<N_BLOCKS>;
  const unsigned blocks = (unsigned)((n_rows + 8 * R - 1) / (8 * R));
  cuda_matvec_qw_batch_kernel<N_BLOCKS><<<blocks, 256, 0, stream>>>(W, x, out, n_rows, add_residual);
}

template <int N_BLOCKS, int S, int R>
__device__ __forceinline__ void cuda_warp_dot_qw_multi(const block_qw* const (&w_rows)[R], const BatchPtrs<block_q8_K>& x, int lane_id,
                                                       float (&out)[R][S * N_SPEC_DRAFT]) {
  for (int s = 0; s < S; ++s) {
    float sub_out[R][N_SPEC_DRAFT];
    cuda_warp_dot_qw_rows<N_BLOCKS, N_SPEC_DRAFT, R>(w_rows, x.slice(s).p, lane_id, sub_out);
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int t = 0; t < N_SPEC_DRAFT; ++t) out[r][s * N_SPEC_DRAFT + t] = sub_out[r][t];
  }
}

template <int N_BLOCKS, typename BlockT>
void launch_matvec_qw_multi(cudaStream_t stream, const BlockT* W, BatchPtrs<block_q8_K> x, BatchPtrs<float> out, int n_rows,
                            int n_sessions, bool add_residual = false) {
  if (n_sessions == 1) {
    launch_matvec_qw_batch<N_BLOCKS>(stream, W, x.slice(0), out.slice(0), n_rows, add_residual);
    return;
  }
  const int n_tok = n_sessions * N_SPEC_DRAFT;
  if (add_residual && N_BLOCKS >= 24) {
    constexpr int kSplits = N_BLOCKS >= 64 ? 4 : 2;
    constexpr int kTiles = N_BLOCKS >= 64 ? 4 : 2;
    constexpr int kBlockRows = 4 * kTiles * 8;
    const dim3 grid((unsigned)((n_rows + kBlockRows - 1) / kBlockRows), kSplits);
    cuda_gemm_q8_m16_kernel<N_BLOCKS, kSplits, kTiles, BlockT><<<grid, 128, 0, stream>>>(W, x, out, n_rows, n_tok, true);
  } else {
    if (n_rows >= 4096) {
      const unsigned blocks = (unsigned)((n_rows + 63) / 64);
      cuda_gemm_q8_m16_kernel<N_BLOCKS, 1, 2, BlockT><<<blocks, 128, 0, stream>>>(W, x, out, n_rows, n_tok, add_residual);
    } else {
      const unsigned blocks = (unsigned)((n_rows + 31) / 32);
      cuda_gemm_q8_m16_kernel<N_BLOCKS, 1, 1, BlockT><<<blocks, 128, 0, stream>>>(W, x, out, n_rows, n_tok, add_residual);
    }
  }
}

// Launch with grid (N_BLOCKS, S * N_SPEC_DRAFT) and 32 threads.
static __global__ void cuda_quantize_vec_to_q8K_multi_kernel(BatchPtrs<float> vec, BatchPtrs<block_q8_K> vec_q8) {
  const int t = blockIdx.y;
  warp_quantize_q8K_block(vec[t] + blockIdx.x * QK_K, vec_q8[t] + blockIdx.x, threadIdx.x);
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
// Neurons per partial sum of the streamed cold FFN.
constexpr int kColdStreamGroup = 16;
constexpr int kColdStreamGroups = D_FFN_STREAM_SLICE / kColdStreamGroup;
static_assert(D_FFN_STREAM_SLICE % kColdStreamGroup == 0, "whole groups");

// x[t] += the 8 CPU cores' partials and the streamed groups' partials, in a fixed order.
static __global__ void cuda_add_cold_partials_batch_kernel(SlotPtrs<float> x, const float* __restrict__ d_cpu_partials_8xNx5120,
                                                           const float* __restrict__ d_stream_partials) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= D_MODEL) return;
#pragma unroll
  for (int t = 0; t < N_SPEC_DRAFT; ++t) {
    float sum = x[t][idx];
#pragma unroll
    for (int c = 0; c < 8; ++c) sum += d_cpu_partials_8xNx5120[((size_t)c * N_SPEC_DRAFT + t) * D_MODEL + idx];
    for (int g = 0; g < kColdStreamGroups; ++g) sum += d_stream_partials[((size_t)g * N_SPEC_DRAFT + t) * D_MODEL + idx];
    x[t][idx] = sum;
  }
}

// Device scratch for one speculative batch, one buffer per slot.
struct SpecBuffers {
  SlotPtrs<float> x, x_norm, qkv, z, attn_out, mid;
  SlotPtrs<block_q8_K> x_q8, attn_q8, mid_q8;
};

// Device scratch for up to MAX_CONCURRENT_SESSIONS batched decode sessions.
struct MultiSpecBuffers {
  BatchPtrs<float> x, x_norm, qkv, z, attn_out, mid;
  BatchPtrs<block_q8_K> x_q8, attn_q8, mid_q8;
  SpecBuffers slice(int s) const {
    return {x.slice(s), x_norm.slice(s), qkv.slice(s), z.slice(s), attn_out.slice(s), mid.slice(s),
            x_q8.slice(s), attn_q8.slice(s), mid_q8.slice(s)};
  }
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

void launch_cold_stream_ffn(cudaStream_t stream, const NeuronPacket* stream_packets, const block_qw* w_gate_cpu,
                            SlotPtrs<block_q8_K> x_q8, float* d_partials);

void launch_ffn_gpu_hot_batch_kernel(cudaStream_t stream, const block_qw* w_gate_gpu, const block_qw* w_up_gpu,
                                     SlotPtrs<block_q8_K> x_q8, SlotPtrs<float> mid);

void launch_ffn_gpu_full_batch_kernel(cudaStream_t stream, const block_qw* w_gate, const block_qw* w_up,
                                      SlotPtrs<block_q8_K> x_q8, SlotPtrs<float> mid);

void launch_ffn_gpu_full_multi_kernel(cudaStream_t stream, const block_qw* w_gate, const block_qw* w_up,
                                      BatchPtrs<block_q8_K> x_q8, BatchPtrs<float> mid, int n_sessions);

// dn_idx selects this layer inside every buffer of `dn`.
void launch_deltanet_layer_batch(cudaStream_t stream, const GPUDeltaNetWeights* w_dn, const SpecBuffers& b, const DeltaNetState& dn,
                                 int dn_idx, const block_q8_32* hp_qkv = nullptr);

void launch_deltanet_layer_multi(cudaStream_t stream, const GPUDeltaNetWeights* w_dn, const MultiSpecBuffers& b,
                                 const DeltaNetState* const dns[], int n_sessions, int dn_idx, const block_q8_32* hp_qkv = nullptr);

// Sets every layer's state to the state after slot `slot` of the last decode step,
// bit-identical to what that step computed.
void launch_deltanet_replay(cudaStream_t stream, const DeltaNetState& dn, int slot, int n_layers = DELTANET_LAYERS);

void launch_full_attn_layer_batch(cudaStream_t stream, const GPUFullAttnWeights* w_fa, const SpecBuffers& b, KvCache& kv, int kv_layer,
                                  const int pos[N_SPEC_DRAFT], const block_q8_32* hp_v = nullptr);

void launch_full_attn_layer_multi(cudaStream_t stream, const GPUFullAttnWeights* w_fa, const MultiSpecBuffers& b, KvCache* const kvs[],
                                  int n_sessions, int kv_layer, const int pos[][N_SPEC_DRAFT], const block_q8_32* hp_v = nullptr);

}  // namespace qwen38
