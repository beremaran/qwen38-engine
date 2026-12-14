#include "../../include/qwen38_arch.cuh"
#include "../../include/qwen38_kquant.cuh"

namespace qwen38 {

// SiLU(gate) of the cold neurons the CPU cores compute (the first kCpuNeurons), for every batch
// slot; the cores multiply it by up.
// Each warp dots kGateNeuronsPerWarp neurons at once (see cuda_warp_dot_qw_rows).
constexpr int kGateNeuronsPerWarp = 4;
constexpr int kCpuNeurons = 8 * NEURONS_PER_CORE;
static __global__ void cuda_cold_gate_batch_kernel(const block_qw* __restrict__ w_gate_cpu_slice, SlotPtrs<block_q8_K> x,
                                                   float* __restrict__ d_gate_vals) {
  constexpr int R = kGateNeuronsPerWarp;
  const int idx0 = (blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32)) * R;
  const int lane_id = threadIdx.x % 32;
  if (idx0 >= kCpuNeurons) return;
  const block_qw* rows[R];
#pragma unroll
  for (int r = 0; r < R; ++r) rows[r] = w_gate_cpu_slice + (size_t)min(idx0 + r, kCpuNeurons - 1) * BLOCKS_PER_COL;
  float z[R][N_SPEC_DRAFT];
  cuda_warp_dot_qw_rows<BLOCKS_PER_COL, N_SPEC_DRAFT, R>(rows, x.p, lane_id, z);
  if (lane_id == 0) {
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (idx0 + r >= kCpuNeurons) break;
#pragma unroll
      for (int t = 0; t < N_SPEC_DRAFT; ++t) d_gate_vals[t * D_FFN_CPU_SLICE + idx0 + r] = z[r][t] / (1.0f + expf(-z[r][t]));
    }
  }
}

// mid = SiLU(gate) * up of every neuron; each warp takes kHotNeuronsPerWarp neurons, so it
// dots their gate and up rows at once.
constexpr int kHotNeuronsPerWarp = 2;
template <int N_NEURONS>
static __global__ void cuda_hot_mid_batch_kernel(const block_qw* __restrict__ w_gate_gpu, const block_qw* __restrict__ w_up_gpu,
                                                 SlotPtrs<block_q8_K> x, SlotPtrs<float> mid) {
  constexpr int N = kHotNeuronsPerWarp;
  const int idx0 = (blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32)) * N;
  const int lane_id = threadIdx.x % 32;
  if (idx0 >= N_NEURONS) return;
  const block_qw* rows[2 * N];
#pragma unroll
  for (int n = 0; n < N; ++n) {
    const size_t idx = (size_t)min(idx0 + n, N_NEURONS - 1);
    rows[2 * n] = w_gate_gpu + idx * BLOCKS_PER_COL;
    rows[2 * n + 1] = w_up_gpu + idx * BLOCKS_PER_COL;
  }
  float gu[2 * N][N_SPEC_DRAFT];
  cuda_warp_dot_qw_rows<BLOCKS_PER_COL, N_SPEC_DRAFT, 2 * N>(rows, x.p, lane_id, gu);
  if (lane_id == 0) {
#pragma unroll
    for (int n = 0; n < N; ++n) {
      if (idx0 + n >= N_NEURONS) break;
#pragma unroll
      for (int t = 0; t < N_SPEC_DRAFT; ++t) {
        const float g = gu[2 * n][t], u = gu[2 * n + 1][t];
        mid[t][idx0 + n] = (g / (1.0f + expf(-g))) * u;
      }
    }
  }
}

void launch_ffn_gate_batch_kernel(cudaStream_t stream, const block_qw* w_gate_cpu, SlotPtrs<block_q8_K> x_q8, float* d_gate_vals) {
  constexpr int kPerBlock = 8 * kGateNeuronsPerWarp;
  cuda_cold_gate_batch_kernel<<<(kCpuNeurons + kPerBlock - 1) / kPerBlock, 256, 0, stream>>>(w_gate_cpu, x_q8, d_gate_vals);
}

void launch_ffn_gpu_hot_batch_kernel(cudaStream_t stream, const block_qw* w_gate_gpu, const block_qw* w_up_gpu, SlotPtrs<block_q8_K> x_q8,
                                     SlotPtrs<float> mid) {
  constexpr int kPerBlock = 8 * kHotNeuronsPerWarp;
  cuda_hot_mid_batch_kernel<D_FFN_GPU_SLICE>
      <<<(D_FFN_GPU_SLICE + kPerBlock - 1) / kPerBlock, 256, 0, stream>>>(w_gate_gpu, w_up_gpu, x_q8, mid);
}

void launch_ffn_gpu_full_batch_kernel(cudaStream_t stream, const block_qw* w_gate, const block_qw* w_up, SlotPtrs<block_q8_K> x_q8,
                                      SlotPtrs<float> mid) {
  constexpr int kPerBlock = 8 * kHotNeuronsPerWarp;
  cuda_hot_mid_batch_kernel<D_FFN><<<(D_FFN + kPerBlock - 1) / kPerBlock, 256, 0, stream>>>(w_gate, w_up, x_q8, mid);
}

template <int S>
static __global__ void cuda_full_mid_multi_kernel(const block_qw* __restrict__ w_gate, const block_qw* __restrict__ w_up,
                                                  BatchPtrs<block_q8_K> x, BatchPtrs<float> mid) {
  // 1 neuron (2 rows: gate + up) per warp keeps registers compact when S >= 2.
  constexpr int N = 1;
  const int idx0 = (blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32)) * N;
  const int lane_id = threadIdx.x % 32;
  if (idx0 >= D_FFN) return;
  const block_qw* rows[2 * N];
#pragma unroll
  for (int n = 0; n < N; ++n) {
    const size_t idx = (size_t)min(idx0 + n, D_FFN - 1);
    rows[2 * n] = w_gate + idx * BLOCKS_PER_COL;
    rows[2 * n + 1] = w_up + idx * BLOCKS_PER_COL;
  }
  float gu[2 * N][S * N_SPEC_DRAFT];
  cuda_warp_dot_qw_multi<BLOCKS_PER_COL, S, 2 * N>(rows, x, lane_id, gu);
  if (lane_id == 0) {
#pragma unroll
    for (int n = 0; n < N; ++n) {
      if (idx0 + n >= D_FFN) break;
#pragma unroll
      for (int k = 0; k < S * N_SPEC_DRAFT; ++k) {
        const float g = gu[2 * n][k], u = gu[2 * n + 1][k];
        mid[k][idx0 + n] = (g / (1.0f + expf(-g))) * u;
      }
    }
  }
}

void launch_ffn_gpu_full_multi_kernel(cudaStream_t stream, const block_qw* w_gate, const block_qw* w_up, BatchPtrs<block_q8_K> x_q8,
                                      BatchPtrs<float> mid, int n_sessions) {
  if (n_sessions == 1) {
    launch_ffn_gpu_full_batch_kernel(stream, w_gate, w_up, x_q8.slice(0), mid.slice(0));
    return;
  }
  const int n_tok = n_sessions * N_SPEC_DRAFT;
  const unsigned blocks = (unsigned)((D_FFN + 63) / 64);
  cuda_ffn_silu_mul_m16_kernel<BLOCKS_PER_COL><<<blocks, 128, 0, stream>>>(w_gate, w_up, x_q8, mid, D_FFN, n_tok);
}

// --- Streamed cold neurons: the last D_FFN_STREAM_SLICE of the cold slice, computed on the GPU
// from their packets, which a copy engine brings over PCIe while the CPU cores read the rest.

constexpr int kFirstStreamNeuron = kCpuNeurons;  // index in the cold slice

// Each kernel first copies whole blocks into shared memory with 16-byte loads, then computes from
// there (from host RAM over PCIe, few large reads beat many small ones).
template <int N16>
__device__ __forceinline__ void copy16(uint4* dst, const uint4* src, int lane, int lanes) {
  for (int i = lane; i < N16; i += lanes) dst[i] = src[i];
}

// One block per group g of kColdStreamGroup streamed neurons. First each warp computes
// m[k][t] = silu(gate[t]) * up[t] of its neurons, with the gate row from VRAM and the up row
// from host RAM (so the kernel needs nothing but x and can start with the layer's FFN); then, for each 256-output block b,
// the block copies down block b of its neurons and thread tid adds output 256 * b + tid into the
// group's partial. Only kColdStreamGroups blocks run, so the PCIe reads stay in flight while
// most of the GPU is left to the hot FFN beside it. A token's sum runs over fixed neuron groups in
// a fixed order, whatever its batch companions.
static __global__ void __launch_bounds__(256)
    cuda_cold_stream_ffn_kernel(const NeuronPacket* __restrict__ packets, const block_qw* __restrict__ w_gate, SlotPtrs<block_q8_K> x,
                                float* __restrict__ d_partials) {
  constexpr int kRow16 = BLOCKS_PER_COL * sizeof(block_qw) / 16;
  constexpr int kBlk16 = sizeof(block_qw) / 16;
  static_assert(sizeof(block_qw) % 16 == 0, "blocks copy as uint4");
  __shared__ uint4 s_buf[kColdStreamGroup * kBlk16 > 8 * kRow16 ? kColdStreamGroup * kBlk16 : 8 * kRow16];
  __shared__ float s_m[kColdStreamGroup][N_SPEC_DRAFT];
  const int g = blockIdx.x, tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const NeuronPacket* group = packets + g * kColdStreamGroup;
  const block_qw* gate_rows = w_gate + (size_t)g * kColdStreamGroup * BLOCKS_PER_COL;

  // Up products: warp w takes neurons w, w + 8, ...
  uint4* row = s_buf + warp * kRow16;
  for (int kk = warp; kk < kColdStreamGroup; kk += 8) {
    copy16<kRow16>(row, reinterpret_cast<const uint4*>(group[kk].w_up_row), lane, 32);
    __syncwarp();
    const block_qw* const rows[2] = {gate_rows + (size_t)kk * BLOCKS_PER_COL, reinterpret_cast<const block_qw*>(row)};
    float gu[2][N_SPEC_DRAFT];
    cuda_warp_dot_qw_rows<BLOCKS_PER_COL, N_SPEC_DRAFT, 2>(rows, x.p, lane, gu);
    if (lane == 0) {
#pragma unroll
      for (int t = 0; t < N_SPEC_DRAFT; ++t) s_m[kk][t] = gu[0][t] / (1.0f + expf(-gu[0][t])) * gu[1][t];
    }
    __syncwarp();
  }

  // Down columns, one 256-output block at a time.
  const int jj = tid / 64, pos = tid % 64;
  const bool high = pos >= 32;
  for (int b = 0; b < BLOCKS_PER_COL; ++b) {
    __syncthreads();  // s_m is complete; the previous b is done with s_buf
    for (int i = tid; i < kColdStreamGroup * kBlk16; i += 256)
      s_buf[i] = reinterpret_cast<const uint4*>(&group[i / kBlk16].w_down_col[b])[i % kBlk16];
    __syncthreads();
    float acc[N_SPEC_DRAFT] = {};
    for (int kk = 0; kk < kColdStreamGroup; ++kk) {
      const uint4* blk16 = s_buf + kk * kBlk16;
      const block_qw& blk = *reinterpret_cast<const block_qw*>(blk16);
      uint32_t sc1, m1, sc2, m2;
      chunk_scale_ints(blk16[0], jj, sc1, m1, sc2, m2);
      const float2 dm = block_d_dmin(blk16[0]);
      uint32_t q = blk.qs[jj * 32 + pos % 32];
      q = high ? q >> 4 : q & 0xF;
#if defined(QWEN38_QUANT_Q5_K)
      if (blk.qh[pos % 32] & (1u << (2 * jj + (high ? 1 : 0)))) q |= 16u;
#endif
      const float w = dm.x * (float)(high ? sc2 : sc1) * (float)q - dm.y * (float)(high ? m2 : m1);
#pragma unroll
      for (int t = 0; t < N_SPEC_DRAFT; ++t) acc[t] += s_m[kk][t] * w;
    }
#pragma unroll
    for (int t = 0; t < N_SPEC_DRAFT; ++t) d_partials[((size_t)g * N_SPEC_DRAFT + t) * D_MODEL + b * QK_K + tid] = acc[t];
  }
}

void launch_cold_stream_ffn(cudaStream_t stream, const NeuronPacket* stream_packets, const block_qw* w_gate_cpu, SlotPtrs<block_q8_K> x_q8,
                            float* d_partials) {
  cuda_cold_stream_ffn_kernel<<<kColdStreamGroups, 256, 0, stream>>>(
      stream_packets, w_gate_cpu + (size_t)kFirstStreamNeuron * BLOCKS_PER_COL, x_q8, d_partials);
}

}  // namespace qwen38
