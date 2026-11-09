#include "../../include/qwen38_arch.cuh"

namespace qwen38 {

// SiLU(gate) of every cold neuron for every batch slot; the CPU multiplies it by up.
static __global__ void cuda_cold_gate_batch_kernel(const block_q5_K* __restrict__ w_gate_cpu_slice, SlotPtrs<block_q8_K> x,
                                                   float* __restrict__ d_gate_vals) {
  const int idx = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
  const int lane_id = threadIdx.x % 32;
  if (idx < D_FFN_CPU_SLICE) {
    float z[N_SPEC_DRAFT];
    cuda_warp_dot_q5_K<BLOCKS_PER_COL, N_SPEC_DRAFT>(w_gate_cpu_slice + (size_t)idx * BLOCKS_PER_COL, x.p, lane_id, z);
    if (lane_id == 0) {
#pragma unroll
      for (int t = 0; t < N_SPEC_DRAFT; ++t) d_gate_vals[t * D_FFN_CPU_SLICE + idx] = z[t] / (1.0f + expf(-z[t]));
    }
  }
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

void launch_ffn_gate_batch_kernel(cudaStream_t stream, const block_q5_K* w_gate_cpu, SlotPtrs<block_q8_K> x_q8, float* d_gate_vals) {
  cuda_cold_gate_batch_kernel<<<D_FFN_CPU_SLICE / 8, 256, 0, stream>>>(w_gate_cpu, x_q8, d_gate_vals);
}

void launch_ffn_gpu_hot_batch_kernel(cudaStream_t stream, const block_q5_K* w_gate_gpu, const block_q5_K* w_up_gpu,
                                     SlotPtrs<block_q8_K> x_q8, SlotPtrs<float> mid) {
  cuda_hot_mid_batch_kernel<<<D_FFN_GPU_SLICE / 8, 256, 0, stream>>>(w_gate_gpu, w_up_gpu, x_q8, mid);
}

}  // namespace qwen38
