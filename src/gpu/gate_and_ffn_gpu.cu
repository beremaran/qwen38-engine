#include "../../include/qwen38_arch.cuh"

namespace qwen38 {

// Single-token Gate Kernel with Per-Block Energy Compensation (Prevents 64-Layer Norm Shrinkage!)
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
    __shared__ float    s_total_sq;
    __shared__ float    s_kept_sq;
    __shared__ uint64_t s_mask;

    if (threadIdx.x == 0) {
        s_sum_abs  = 0.0f;
        s_total_sq = 0.0f;
        s_kept_sq  = 0.0f;
        s_mask     = 0ULL;
    }
    __syncthreads();

    for (int n = warp_id; n < 64; n += blockDim.x / 32) {
        int cpu_neuron_idx = word_idx * 64 + n;
        const block_q5_K* row_ptr = w_gate_cpu_slice + (size_t)cpu_neuron_idx * BLOCKS_PER_COL;

        float z = cuda_warp_dot_q5_K<BLOCKS_PER_COL>(row_ptr, d_x_q8, lane_id);
        if (lane_id == 0) {
            float silu_val = z / (1.0f + expf(-z));
            s_vals[n] = silu_val;
            atomicAdd(&s_sum_abs,  fabsf(silu_val));
            atomicAdd(&s_total_sq, silu_val * silu_val);
        }
    }
    __syncthreads();

    if (threadIdx.x < 64) {
        float adaptive_thresh = (s_sum_abs / 64.0f) * relative_factor;
        float v = s_vals[threadIdx.x];
        if (fabsf(v) >= adaptive_thresh) {
            atomicOr((unsigned long long*)&s_mask, (1ULL << threadIdx.x));
            atomicAdd(&s_kept_sq, v * v);
        } else {
            s_vals[threadIdx.x] = 0.0f;
        }
    }
    __syncthreads();

    if (threadIdx.x < 64) {
        // Energy-preserving rescale so FFN output variance never shrinks across 64 layers
        float norm_rescale = (s_kept_sq > 1e-12f && relative_factor > 0.0f)
                             ? fminf(1.25f, sqrtf(s_total_sq / s_kept_sq))
                             : 1.0f;
        int cpu_neuron_idx = word_idx * 64 + threadIdx.x;
        d_gate_vals[cpu_neuron_idx] = s_vals[threadIdx.x] * norm_rescale;
    }
    if (threadIdx.x == 0) d_active_bitmask[word_idx] = s_mask;
}

// 3-Token Batched Gate Kernel with STRICT Per-Token Independence!
// Each token t=0,1,2 is gated and energy-rescaled purely by its OWN activations;
// unactivated slots for token t are zeroed to 0.0f so draft tokens NEVER contaminate token 0!
static __global__ void cuda_w_gate_vram_13312_batch3_kernel(
    const block_q5_K* __restrict__ w_gate_cpu_slice,
    const block_q8_K* __restrict__ d_x0_q8,
    const block_q8_K* __restrict__ d_x1_q8,
    const block_q8_K* __restrict__ d_x2_q8,
    float* __restrict__ d_gate_vals_3x,
    uint64_t* __restrict__ d_active_bitmask,
    float relative_factor
) {
    const int word_idx = blockIdx.x;
    const int warp_id  = threadIdx.x / 32;
    const int lane_id  = threadIdx.x % 32;

    __shared__ float    s_vals[3][64];
    __shared__ float    s_sum_abs[3];
    __shared__ float    s_total_sq[3];
    __shared__ float    s_kept_sq[3];
    __shared__ uint64_t s_mask;

    if (threadIdx.x < 3) {
        s_sum_abs[threadIdx.x]  = 0.0f;
        s_total_sq[threadIdx.x] = 0.0f;
        s_kept_sq[threadIdx.x]  = 0.0f;
    }
    if (threadIdx.x == 0) s_mask = 0ULL;
    __syncthreads();

    for (int n = warp_id; n < 64; n += blockDim.x / 32) {
        int cpu_neuron_idx = word_idx * 64 + n;
        const block_q5_K* row_ptr = w_gate_cpu_slice + (size_t)cpu_neuron_idx * BLOCKS_PER_COL;

        const block_q8_K* const x[3] = {d_x0_q8, d_x1_q8, d_x2_q8};
        float z[3];
        cuda_warp_dot_q5_K<BLOCKS_PER_COL, 3>(row_ptr, x, lane_id, z);
        const float z0 = z[0], z1 = z[1], z2 = z[2];
        if (lane_id == 0) {
            float g[3] = {
                z0 / (1.0f + expf(-z0)),
                z1 / (1.0f + expf(-z1)),
                z2 / (1.0f + expf(-z2))
            };
            #pragma unroll
            for (int t = 0; t < 3; ++t) {
                s_vals[t][n] = g[t];
                atomicAdd(&s_sum_abs[t],  fabsf(g[t]));
                atomicAdd(&s_total_sq[t], g[t] * g[t]);
            }
        }
    }
    __syncthreads();

    if (threadIdx.x < 64) {
        const int n = threadIdx.x;
        bool any_active = false;
        #pragma unroll
        for (int t = 0; t < 3; ++t) {
            float thresh = (s_sum_abs[t] / 64.0f) * relative_factor;
            float v = s_vals[t][n];
            if (fabsf(v) >= thresh) {
                any_active = true;
                atomicAdd(&s_kept_sq[t], v * v);
            } else {
                s_vals[t][n] = 0.0f; // Zero out so token `t` is completely unaffected if another token activates `n`!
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
        for (int t = 0; t < 3; ++t) {
            float norm_rescale = (s_kept_sq[t] > 1e-12f && relative_factor > 0.0f)
                                 ? fminf(1.25f, sqrtf(s_total_sq[t] / s_kept_sq[t]))
                                 : 1.0f;
            d_gate_vals_3x[t * D_FFN_CPU_SLICE + cpu_neuron_idx] = s_vals[t][n] * norm_rescale;
        }
    }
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
        const block_q8_K* const x[3] = {d_x0_q8, d_x1_q8, d_x2_q8};
        float g[3], u[3];
        cuda_warp_dot_q5_K<BLOCKS_PER_COL, 3>(w_gate_gpu + (size_t)idx * BLOCKS_PER_COL, x, lane_id, g);
        cuda_warp_dot_q5_K<BLOCKS_PER_COL, 3>(w_up_gpu   + (size_t)idx * BLOCKS_PER_COL, x, lane_id, u);
        const float g0 = g[0], g1 = g[1], g2 = g[2], u0 = u[0], u1 = u[1], u2 = u[2];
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