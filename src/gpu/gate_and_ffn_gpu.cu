#include "../../include/qwen38_arch.cuh"

namespace qwen38 {

// Gates the cold slice for every batch slot. Each slot is gated and energy-rescaled
// by its own activations only, so draft slots never change slot 0's result.
// active_bitmask is the union over slots.
static __global__ void cuda_cold_gate_batch_kernel(const block_q5_K* __restrict__ w_gate_cpu_slice, SlotPtrs<block_q8_K> x,
                                                   float* __restrict__ d_gate_vals, uint64_t* __restrict__ d_active_bitmask,
                                                   float relative_factor) {
  const int word_idx = blockIdx.x;
  const int warp_id = threadIdx.x / 32;
  const int lane_id = threadIdx.x % 32;

  constexpr int NT = N_SPEC_DRAFT;
  __shared__ float s_vals[NT][64];
  __shared__ float s_sum_abs[NT];
  __shared__ float s_total_sq[NT];
  __shared__ float s_kept_sq[NT];
  __shared__ uint64_t s_mask;

  if (threadIdx.x < NT) {
    s_sum_abs[threadIdx.x] = 0.0f;
    s_total_sq[threadIdx.x] = 0.0f;
    s_kept_sq[threadIdx.x] = 0.0f;
  }
  if (threadIdx.x == 0) s_mask = 0ULL;
  __syncthreads();

  for (int n = warp_id; n < 64; n += blockDim.x / 32) {
    int cpu_neuron_idx = word_idx * 64 + n;
    const block_q5_K* row_ptr = w_gate_cpu_slice + (size_t)cpu_neuron_idx * BLOCKS_PER_COL;

    float z[NT];
    cuda_warp_dot_q5_K<BLOCKS_PER_COL, NT>(row_ptr, x.p, lane_id, z);
    if (lane_id == 0) {
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        const float g = z[t] / (1.0f + expf(-z[t]));
        s_vals[t][n] = g;
        atomicAdd(&s_sum_abs[t], fabsf(g));
        atomicAdd(&s_total_sq[t], g * g);
      }
    }
  }
  __syncthreads();

  if (threadIdx.x < 64) {
    const int n = threadIdx.x;
    bool any_active = false;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      float thresh = (s_sum_abs[t] / 64.0f) * relative_factor;
      float v = s_vals[t][n];
      if (fabsf(v) >= thresh) {
        any_active = true;
        atomicAdd(&s_kept_sq[t], v * v);
      } else {
        s_vals[t][n] = 0.0f;  // Zero out so token `t` is completely unaffected if another token activates `n`!
      }
    }
    if (any_active) {
      atomicOr((unsigned long long*)&s_mask, (1ULL << n));
    }
  }
  __syncthreads();

  if (threadIdx.x < 64) {
    const int n = threadIdx.x;
    const int cpu_neuron_idx = word_idx * 64 + n;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      float norm_rescale = (s_kept_sq[t] > 1e-12f && relative_factor > 0.0f) ? fminf(1.25f, sqrtf(s_total_sq[t] / s_kept_sq[t])) : 1.0f;
      d_gate_vals[t * D_FFN_CPU_SLICE + cpu_neuron_idx] = s_vals[t][n] * norm_rescale;
    }
  }
  if (threadIdx.x == 0) d_active_bitmask[word_idx] = s_mask;
}

static __global__ void cuda_hot_mid_batch_kernel(const block_q5_K* __restrict__ w_gate_gpu, const block_q5_K* __restrict__ w_up_gpu,
                                                 SlotPtrs<block_q8_K> x, SlotPtrs<float> mid) {
  const int idx = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
  const int lane_id = threadIdx.x % 32;
  if (idx < D_FFN_GPU_SLICE) {
    float g[N_SPEC_DRAFT], u[N_SPEC_DRAFT];
    cuda_warp_dot_q5_K<BLOCKS_PER_COL, N_SPEC_DRAFT>(w_gate_gpu + (size_t)idx * BLOCKS_PER_COL, x.p, lane_id, g);
    cuda_warp_dot_q5_K<BLOCKS_PER_COL, N_SPEC_DRAFT>(w_up_gpu + (size_t)idx * BLOCKS_PER_COL, x.p, lane_id, u);
    if (lane_id == 0) {
#pragma unroll
      for (int t = 0; t < N_SPEC_DRAFT; ++t) mid[t][idx] = (g[t] / (1.0f + expf(-g[t]))) * u[t];
    }
  }
}

void launch_ffn_gate_batch_kernel(cudaStream_t stream, const block_q5_K* w_gate_cpu, SlotPtrs<block_q8_K> x_q8, float* d_gate_vals,
                                  uint64_t* d_active_bitmask, float sparsity_threshold) {
  cuda_cold_gate_batch_kernel<<<TOTAL_MASK_WORDS, 256, 0, stream>>>(w_gate_cpu, x_q8, d_gate_vals, d_active_bitmask, sparsity_threshold);
}

void launch_ffn_gpu_hot_batch_kernel(cudaStream_t stream, const block_q5_K* w_gate_gpu, const block_q5_K* w_up_gpu,
                                     SlotPtrs<block_q8_K> x_q8, SlotPtrs<float> mid) {
  cuda_hot_mid_batch_kernel<<<D_FFN_GPU_SLICE / 8, 256, 0, stream>>>(w_gate_gpu, w_up_gpu, x_q8, mid);
}

}  // namespace qwen38
