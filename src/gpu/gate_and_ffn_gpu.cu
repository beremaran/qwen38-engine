#include "../../include/qwen38_arch.cuh"

// GPU-side FFN gating: evaluates the gate projection for the 13,312 cold
// (CPU-resident) neurons to produce the sparsity bitmask the CPU workers
// act on, and evaluates gate+up for the 4,096 hot (GPU-resident) neurons.
// The driver interleaves these with the CPU dispatch and the final
// down-projection, so this file owns only the two GPU kernels, not the
// cross-device orchestration.

namespace qwen38 {

static __global__ void cuda_w_gate_vram_13312_kernel(
    const block_q5_K* __restrict__ w_gate_cpu_slice,
    const block_q8_K* __restrict__ d_x_q8,
    float* __restrict__ d_gate_vals,
    uint64_t* __restrict__ d_active_bitmask,
    float sparsity_threshold
) {
    const int word_idx = blockIdx.x;
    const int warp_id  = threadIdx.x / 32;
    const int lane_id  = threadIdx.x % 32;

    __shared__ uint64_t s_mask;
    if (threadIdx.x == 0) s_mask = 0ULL;
    __syncthreads();

    for (int n = warp_id; n < 64; n += 8) {
        int cpu_neuron_idx = word_idx * 64 + n;
        const block_q5_K* row_ptr = w_gate_cpu_slice + (size_t)cpu_neuron_idx * BLOCKS_PER_COL;

        float z = cuda_warp_dot_q5_K<BLOCKS_PER_COL>(row_ptr, d_x_q8, lane_id);
        if (lane_id == 0) {
            float silu_val = z / (1.0f + expf(-z));
            d_gate_vals[cpu_neuron_idx] = silu_val;
            if (fabsf(silu_val) > sparsity_threshold) {
                atomicOr((unsigned long long*)&s_mask, (1ULL << n));
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) d_active_bitmask[word_idx] = s_mask;
}

static __global__ void cuda_gpu_hot4096_mid_kernel(
    const block_q5_K* __restrict__ w_gate_gpu,
    const block_q5_K* __restrict__ w_up_gpu,
    const block_q8_K* __restrict__ d_x_q8,
    float* __restrict__ d_mid_gpu
) {
    const int idx     = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    const int lane_id = threadIdx.x % 32;
    if (idx < D_FFN_GPU_SLICE) {
        float g = cuda_warp_dot_q5_K<BLOCKS_PER_COL>(w_gate_gpu + (size_t)idx * BLOCKS_PER_COL, d_x_q8, lane_id);
        float u = cuda_warp_dot_q5_K<BLOCKS_PER_COL>(w_up_gpu   + (size_t)idx * BLOCKS_PER_COL, d_x_q8, lane_id);
        if (lane_id == 0) {
            d_mid_gpu[idx] = (g / (1.0f + expf(-g))) * u;
        }
    }
}

void launch_ffn_gate_kernel(
    cudaStream_t stream,
    const block_q5_K* w_gate_cpu,
    const block_q8_K* d_x_q8,
    float* d_gate_vals,
    uint64_t* d_active_bitmask,
    float sparsity_threshold
) {
    cuda_w_gate_vram_13312_kernel<<<TOTAL_MASK_WORDS, 256, 0, stream>>>(
        w_gate_cpu, d_x_q8, d_gate_vals, d_active_bitmask, sparsity_threshold
    );
}

void launch_ffn_gpu_hot_kernel(
    cudaStream_t stream,
    const block_q5_K* w_gate_gpu,
    const block_q5_K* w_up_gpu,
    const block_q8_K* d_x_q8,
    float* d_mid_gpu
) {
    cuda_gpu_hot4096_mid_kernel<<<512, 256, 0, stream>>>(
        w_gate_gpu, w_up_gpu, d_x_q8, d_mid_gpu
    );
}

} // namespace qwen38
