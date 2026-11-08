#include "../../include/qwen38_arch.cuh"

namespace qwen38 {

static __global__ void cuda_w_gate_vram_13312_kernel(
    const block_q5_K* __restrict__ w_gate_cpu_slice,
    const block_q8_K* __restrict__ d_x_q8,
    float* __restrict__ d_gate_vals,
    uint64_t* __restrict__ d_active_bitmask,
    float relative_factor
) {
    const int word_idx = blockIdx.x;
    const int warp_id  = threadIdx.x / 32;
    const int lane_id  = threadIdx.x % 32;

    __shared__ float    s_vals[64];
    __shared__ float    s_sum_abs;
    __shared__ uint64_t s_mask;

    if (threadIdx.x == 0) {
        s_sum_abs = 0.0f;
        s_mask    = 0ULL;
    }
    __syncthreads();

    for (int n = warp_id; n < 64; n += 8) {
        int cpu_neuron_idx = word_idx * 64 + n;
        const block_q5_K* row_ptr = w_gate_cpu_slice + (size_t)cpu_neuron_idx * BLOCKS_PER_COL;

        float z = cuda_warp_dot_q5_K<BLOCKS_PER_COL>(row_ptr, d_x_q8, lane_id);
        if (lane_id == 0) {
            float silu_val = z / (1.0f + expf(-z));
            d_gate_vals[cpu_neuron_idx] = silu_val;
            s_vals[n] = silu_val;
            atomicAdd(&s_sum_abs, fabsf(silu_val));
        }
    }
    __syncthreads();

    if (threadIdx.x < 64) {
        float adaptive_thresh = (s_sum_abs / 64.0f) * relative_factor;
        if (fabsf(s_vals[threadIdx.x]) > adaptive_thresh) {
            atomicOr((unsigned long long*)&s_mask, (1ULL << threadIdx.x));
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) d_active_bitmask[word_idx] = s_mask;
}

// 3-Token Batched Gate Kernel: Reads w_gate_cpu ONCE from VRAM for all 3 candidate tokens!
static __global__ void cuda_w_gate_vram_13312_batch3_kernel(
    const block_q5_K* __restrict__ w_gate_cpu_slice,
    const block_q8_K* __restrict__ d_x0_q8,
    const block_q8_K* __restrict__ d_x1_q8,
    const block_q8_K* __restrict__ d_x2_q8,
    float* __restrict__ d_gate_vals_3x, // [3 * D_FFN_CPU_SLICE] contiguous!
    uint64_t* __restrict__ d_active_bitmask,
    float relative_factor
) {
    const int word_idx = blockIdx.x;
    const int warp_id  = threadIdx.x / 32;
    const int lane_id  = threadIdx.x % 32;

    __shared__ float    s_vals[64];
    __shared__ float    s_sum_abs;
    __shared__ uint64_t s_mask;

    if (threadIdx.x == 0) {
        s_sum_abs = 0.0f;
        s_mask    = 0ULL;
    }
    __syncthreads();

    for (int n = warp_id; n < 64; n += 8) {
        int cpu_neuron_idx = word_idx * 64 + n;
        const block_q5_K* row_ptr = w_gate_cpu_slice + (size_t)cpu_neuron_idx * BLOCKS_PER_COL;

        float z0, z1, z2;
        cuda_warp_dot_q5_K_batch3<BLOCKS_PER_COL>(row_ptr, d_x0_q8, d_x1_q8, d_x2_q8, lane_id, z0, z1, z2);
        if (lane_id == 0) {
            float g0 = z0 / (1.0f + expf(-z0));
            float g1 = z1 / (1.0f + expf(-z1));
            float g2 = z2 / (1.0f + expf(-z2));

            d_gate_vals_3x[0 * D_FFN_CPU_SLICE + cpu_neuron_idx] = g0;
            d_gate_vals_3x[1 * D_FFN_CPU_SLICE + cpu_neuron_idx] = g1;
            d_gate_vals_3x[2 * D_FFN_CPU_SLICE + cpu_neuron_idx] = g2;

            float max_g = fmaxf(fabsf(g0), fmaxf(fabsf(g1), fabsf(g2)));
            s_vals[n] = max_g;
            atomicAdd(&s_sum_abs, max_g);
        }
    }
    __syncthreads();

    if (threadIdx.x < 64) {
        float adaptive_thresh = (s_sum_abs / 64.0f) * relative_factor;
        if (s_vals[threadIdx.x] > adaptive_thresh) {
            atomicOr((unsigned long long*)&s_mask, (1ULL << threadIdx.x));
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

// 3-Token Batched Hot-4096 FFN Kernel: Reads w_gate_gpu & w_up_gpu ONCE from VRAM for all 3 tokens!
static __global__ void cuda_gpu_hot4096_mid_batch3_kernel(
    const block_q5_K* __restrict__ w_gate_gpu,
    const block_q5_K* __restrict__ w_up_gpu,
    const block_q8_K* __restrict__ d_x0_q8,
    const block_q8_K* __restrict__ d_x1_q8,
    const block_q8_K* __restrict__ d_x2_q8,
    float* __restrict__ d_mid0_gpu,
    float* __restrict__ d_mid1_gpu,
    float* __restrict__ d_mid2_gpu
) {
    const int idx     = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    const int lane_id = threadIdx.x % 32;
    if (idx < D_FFN_GPU_SLICE) {
        float g0, g1, g2, u0, u1, u2;
        cuda_warp_dot_q5_K_batch3<BLOCKS_PER_COL>(w_gate_gpu + (size_t)idx * BLOCKS_PER_COL, d_x0_q8, d_x1_q8, d_x2_q8, lane_id, g0, g1, g2);
        cuda_warp_dot_q5_K_batch3<BLOCKS_PER_COL>(w_up_gpu   + (size_t)idx * BLOCKS_PER_COL, d_x0_q8, d_x1_q8, d_x2_q8, lane_id, u0, u1, u2);
        if (lane_id == 0) {
            d_mid0_gpu[idx] = (g0 / (1.0f + expf(-g0))) * u0;
            d_mid1_gpu[idx] = (g1 / (1.0f + expf(-g1))) * u1;
            d_mid2_gpu[idx] = (g2 / (1.0f + expf(-g2))) * u2;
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

void launch_ffn_gate_batch3_kernel(
    cudaStream_t stream,
    const block_q5_K* w_gate_cpu,
    const block_q8_K* d_x0_q8, const block_q8_K* d_x1_q8, const block_q8_K* d_x2_q8,
    float* d_gate_vals_3x,
    uint64_t* d_active_bitmask,
    float sparsity_threshold
) {
    cuda_w_gate_vram_13312_batch3_kernel<<<TOTAL_MASK_WORDS, 256, 0, stream>>>(
        w_gate_cpu, d_x0_q8, d_x1_q8, d_x2_q8, d_gate_vals_3x, d_active_bitmask, sparsity_threshold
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

void launch_ffn_gpu_hot_batch3_kernel(
    cudaStream_t stream,
    const block_q5_K* w_gate_gpu,
    const block_q5_K* w_up_gpu,
    const block_q8_K* d_x0_q8, const block_q8_K* d_x1_q8, const block_q8_K* d_x2_q8,
    float* d_mid0_gpu, float* d_mid1_gpu, float* d_mid2_gpu
) {
    cuda_gpu_hot4096_mid_batch3_kernel<<<512, 256, 0, stream>>>(
        w_gate_gpu, w_up_gpu, d_x0_q8, d_x1_q8, d_x2_q8, d_mid0_gpu, d_mid1_gpu, d_mid2_gpu
    );
}

} // namespace qwen38