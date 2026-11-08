#pragma once
#include "../qwen38_common.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace qwen38 {

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;
}

static __global__ void cuda_rmsnorm_and_quant_q8K_kernel(
    const float* __restrict__ d_x,
    const float* __restrict__ d_norm_w,
    float* __restrict__ d_x_norm_out,
    block_q8_K* __restrict__ d_x_q8
) {
    __shared__ float s_sum_sq[32];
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
        d_x_norm_out[i] = val;
    }
    __syncthreads();

    if (tid < BLOCKS_PER_COL) {
        const int b = tid;
        const float* xb = s_norm + b * QK_K;
        float max_abs = 0.0f;
        for (int i = 0; i < QK_K; ++i) max_abs = fmaxf(max_abs, fabsf(xb[i]));
        float d = max_abs / 127.0f;
        float id = (max_abs > 0.0f) ? (127.0f / max_abs) : 0.0f;

        d_x_q8[b].d = d;
        for (int j = 0; j < 16; ++j) {
            int bsum = 0;
            for (int i = 0; i < 16; ++i) {
                int q = max(-127, min(127, __float2int_rn(xb[16 * j + i] * id)));
                d_x_q8[b].qs[16 * j + i] = (int8_t)q;
                bsum += q;
            }
            d_x_q8[b].bsums[j] = (int16_t)bsum;
        }
    }
}

template<int N_BLOCKS>
__device__ __forceinline__ float cuda_warp_dot_q5_K(
    const block_q5_K* __restrict__ w_row,
    const block_q8_K* __restrict__ d_x_q8,
    int lane_id
) {
    float acc = 0.0f;
    for (int b = 0; b < N_BLOCKS; ++b) {
        const float d_all = __half2float(*reinterpret_cast<const __half*>(&w_row[b].d))    * d_x_q8[b].d;
        const float m_all = __half2float(*reinterpret_cast<const __half*>(&w_row[b].dmin)) * d_x_q8[b].d;

        const uint8_t* ql = w_row[b].qs;
        const uint8_t* qh = w_row[b].qh;
        const int8_t*  q8 = d_x_q8[b].qs;
        const uint8_t  qh_byte = qh[lane_id];

        float block_sum = 0.0f;
        uint8_t u1 = 1, u2 = 2;
        int is = 0;

        #pragma unroll
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            if (is < 4) {
                sc1 = w_row[b].scales[is] & 63;     m1 = w_row[b].scales[is + 4] & 63;
                sc2 = w_row[b].scales[is + 1] & 63; m2 = w_row[b].scales[is + 5] & 63;
            } else {
                sc1 = (w_row[b].scales[is + 4] & 0xF) | ((w_row[b].scales[is - 4] >> 6) << 4);
                m1  = (w_row[b].scales[is + 4] >>  4) | ((w_row[b].scales[is - 0] >> 6) << 4);
                sc2 = (w_row[b].scales[is + 5] & 0xF) | ((w_row[b].scales[is - 3] >> 6) << 4);
                m2  = (w_row[b].scales[is + 5] >>  4) | ((w_row[b].scales[is + 1] >> 6) << 4);
            }

            uint8_t ql_byte = ql[lane_id];
            int q1 = (ql_byte & 0x0F) + ((qh_byte & u1) ? 16 : 0);
            int q2 = (ql_byte >>   4) + ((qh_byte & u2) ? 16 : 0);

            int x1 = q8[j + lane_id];
            int x2 = q8[j + 32 + lane_id];

            block_sum += d_all * (sc1 * (q1 * x1) + sc2 * (q2 * x2))
                       - m_all * (m1  * x1        + m2  * x2);

            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
        acc += block_sum;
    }
    return warp_reduce_sum(acc);
}

// SINGLE-VRAM-READ 3-TOKEN BATCHED WARP DOT PRODUCT!
// Reads w_row[b] ONCE from GDDR6X VRAM and dots against 3 token activations simultaneously in registers!
template<int N_BLOCKS>
__device__ __forceinline__ void cuda_warp_dot_q5_K_batch3(
    const block_q5_K* __restrict__ w_row,
    const block_q8_K* __restrict__ d_x0_q8,
    const block_q8_K* __restrict__ d_x1_q8,
    const block_q8_K* __restrict__ d_x2_q8,
    int lane_id,
    float& out0, float& out1, float& out2
) {
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
    for (int b = 0; b < N_BLOCKS; ++b) {
        const float d_w   = __half2float(*reinterpret_cast<const __half*>(&w_row[b].d));
        const float min_w = __half2float(*reinterpret_cast<const __half*>(&w_row[b].dmin));

        const float d0 = d_w * d_x0_q8[b].d, m0 = min_w * d_x0_q8[b].d;
        const float d1 = d_w * d_x1_q8[b].d, m1_s = min_w * d_x1_q8[b].d;
        const float d2 = d_w * d_x2_q8[b].d, m2_s = min_w * d_x2_q8[b].d;

        const uint8_t* ql = w_row[b].qs;
        const uint8_t  qh_byte = w_row[b].qh[lane_id];

        const int8_t* q8_0 = d_x0_q8[b].qs;
        const int8_t* q8_1 = d_x1_q8[b].qs;
        const int8_t* q8_2 = d_x2_q8[b].qs;

        uint8_t u1 = 1, u2 = 2;
        int is = 0;

        #pragma unroll
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            if (is < 4) {
                sc1 = w_row[b].scales[is] & 63;     m1 = w_row[b].scales[is + 4] & 63;
                sc2 = w_row[b].scales[is + 1] & 63; m2 = w_row[b].scales[is + 5] & 63;
            } else {
                sc1 = (w_row[b].scales[is + 4] & 0xF) | ((w_row[b].scales[is - 4] >> 6) << 4);
                m1  = (w_row[b].scales[is + 4] >>  4) | ((w_row[b].scales[is - 0] >> 6) << 4);
                sc2 = (w_row[b].scales[is + 5] & 0xF) | ((w_row[b].scales[is - 3] >> 6) << 4);
                m2  = (w_row[b].scales[is + 5] >>  4) | ((w_row[b].scales[is + 1] >> 6) << 4);
            }

            uint8_t ql_byte = ql[lane_id];
            int q1 = (ql_byte & 0x0F) + ((qh_byte & u1) ? 16 : 0);
            int q2 = (ql_byte >>   4) + ((qh_byte & u2) ? 16 : 0);

            int x0_1 = q8_0[j + lane_id], x0_2 = q8_0[j + 32 + lane_id];
            int x1_1 = q8_1[j + lane_id], x1_2 = q8_1[j + 32 + lane_id];
            int x2_1 = q8_2[j + lane_id], x2_2 = q8_2[j + 32 + lane_id];

            acc0 += d0   * (sc1 * (q1 * x0_1) + sc2 * (q2 * x0_2)) - m0   * (m1 * x0_1 + m2 * x0_2);
            acc1 += d1   * (sc1 * (q1 * x1_1) + sc2 * (q2 * x1_2)) - m1_s * (m1 * x1_1 + m2 * x1_2);
            acc2 += d2   * (sc1 * (q1 * x2_1) + sc2 * (q2 * x2_2)) - m2_s * (m1 * x2_1 + m2 * x2_2);

            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    out0 = warp_reduce_sum(acc0);
    out1 = warp_reduce_sum(acc1);
    out2 = warp_reduce_sum(acc2);
}

template<int N_BLOCKS>
__global__ void cuda_matvec_q5K_kernel(
    const block_q5_K* __restrict__ W,
    const block_q8_K* __restrict__ d_x_q8,
    float* __restrict__ d_out,
    int n_rows,
    bool add_residual = false
) {
    const int row     = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    const int lane_id = threadIdx.x % 32;
    if (row < n_rows) {
        float sum = cuda_warp_dot_q5_K<N_BLOCKS>(W + (size_t)row * N_BLOCKS, d_x_q8, lane_id);
        if (lane_id == 0) {
            if (add_residual) d_out[row] += sum;
            else              d_out[row]  = sum;
        }
    }
}

template<int N_BLOCKS>
__global__ void cuda_matvec_q5K_batch3_kernel(
    const block_q5_K* __restrict__ W,
    const block_q8_K* __restrict__ d_x0_q8,
    const block_q8_K* __restrict__ d_x1_q8,
    const block_q8_K* __restrict__ d_x2_q8,
    float* __restrict__ d_out0,
    float* __restrict__ d_out1,
    float* __restrict__ d_out2,
    int n_rows,
    bool add_residual = false
) {
    const int row     = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    const int lane_id = threadIdx.x % 32;
    if (row < n_rows) {
        float s0, s1, s2;
        cuda_warp_dot_q5_K_batch3<N_BLOCKS>(W + (size_t)row * N_BLOCKS, d_x0_q8, d_x1_q8, d_x2_q8, lane_id, s0, s1, s2);
        if (lane_id == 0) {
            if (add_residual) {
                d_out0[row] += s0;
                d_out1[row] += s1;
                d_out2[row] += s2;
            } else {
                d_out0[row] = s0;
                d_out1[row] = s1;
                d_out2[row] = s2;
            }
        }
    }
}

template<int N_BLOCKS>
__global__ void cuda_quantize_vec_to_q8K_kernel(
    const float* __restrict__ d_vec,
    block_q8_K* __restrict__ d_vec_q8
) {
    const int b = threadIdx.x;
    if (b < N_BLOCKS) {
        const float* xb = d_vec + b * QK_K;
        float max_abs = 0.0f;
        for (int i = 0; i < QK_K; ++i) max_abs = fmaxf(max_abs, fabsf(xb[i]));
        float d = max_abs / 127.0f;
        float id = (max_abs > 0.0f) ? (127.0f / max_abs) : 0.0f;
        d_vec_q8[b].d = d;
        for (int j = 0; j < 16; ++j) {
            int bsum = 0;
            for (int i = 0; i < 16; ++i) {
                int q = max(-127, min(127, __float2int_rn(xb[16 * j + i] * id)));
                d_vec_q8[b].qs[16 * j + i] = (int8_t)q;
                bsum += q;
            }
            d_vec_q8[b].bsums[j] = (int16_t)bsum;
        }
    }
}

static __global__ void cuda_add_cpu_partials_kernel(
    float* __restrict__ d_x,
    const float* __restrict__ d_cpu_partials_8x5120
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < D_MODEL) {
        float sum = d_x[idx];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            sum += d_cpu_partials_8x5120[c * D_MODEL + idx];
        }
        d_x[idx] = sum;
    }
}

static_assert(N_SPEC_DRAFT == 3, "cuda_add_cpu_partials_batch_kernel is hardcoded to 3 slots");
static __global__ void cuda_add_cpu_partials_batch_kernel(
    float* __restrict__ d_x0, float* __restrict__ d_x1, float* __restrict__ d_x2,
    const float* __restrict__ d_cpu_partials_8xNx5120
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < D_MODEL) {
        float sum0 = d_x0[idx], sum1 = d_x1[idx], sum2 = d_x2[idx];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float* base = d_cpu_partials_8xNx5120 + (size_t)c * (N_SPEC_DRAFT * D_MODEL);
            sum0 += base[0 * D_MODEL + idx];
            sum1 += base[1 * D_MODEL + idx];
            sum2 += base[2 * D_MODEL + idx];
        }
        d_x0[idx] = sum0; d_x1[idx] = sum1; d_x2[idx] = sum2;
    }
}

void launch_deltanet_layer(
    cudaStream_t stream, const GPUDeltaNetWeights* w_dn,
    float* d_x, float* d_x_norm, block_q8_K* d_x_q8,
    float* d_qkv_z_buf, float* d_z_buf,
    float* d_deltanet_state_slot, float* d_conv_history_slot,
    float* d_attn_out, block_q8_K* d_attn_q8
);

void launch_full_attn_layer(
    cudaStream_t stream, const GPUFullAttnWeights* w_fa,
    float* d_x, float* d_x_norm, block_q8_K* d_x_q8,
    float* d_qkv_z_buf, float* d_z_buf,
    float* d_kv_layer, int pos,
    float* d_attn_out, block_q8_K* d_attn_q8
);

void launch_ffn_gate_kernel(
    cudaStream_t stream, const block_q5_K* w_gate_cpu, const block_q8_K* d_x_q8,
    float* d_gate_vals, uint64_t* d_active_bitmask, float sparsity_threshold
);

void launch_ffn_gate_batch3_kernel(
    cudaStream_t stream, const block_q5_K* w_gate_cpu,
    const block_q8_K* d_x0_q8, const block_q8_K* d_x1_q8, const block_q8_K* d_x2_q8,
    float* d_gate_vals_3x, uint64_t* d_active_bitmask, float sparsity_threshold
);

void launch_ffn_gpu_hot_kernel(
    cudaStream_t stream, const block_q5_K* w_gate_gpu, const block_q5_K* w_up_gpu,
    const block_q8_K* d_x_q8, float* d_mid_gpu
);

void launch_ffn_gpu_hot_batch3_kernel(
    cudaStream_t stream, const block_q5_K* w_gate_gpu, const block_q5_K* w_up_gpu,
    const block_q8_K* d_x0_q8, const block_q8_K* d_x1_q8, const block_q8_K* d_x2_q8,
    float* d_mid0_gpu, float* d_mid1_gpu, float* d_mid2_gpu
);

void launch_deltanet_layer_batch3(
    cudaStream_t stream, const GPUDeltaNetWeights* w_dn,
    float* d_x0, float* d_x1, float* d_x2,
    float* d_x_norm0, float* d_x_norm1, float* d_x_norm2,
    block_q8_K* d_x0_q8, block_q8_K* d_x1_q8, block_q8_K* d_x2_q8,
    float* d_qkv0, float* d_qkv1, float* d_qkv2,
    float* d_z0, float* d_z1, float* d_z2,
    float* d_state_live, float* d_state_snap0, float* d_state_snap1,
    float* d_hist_live,  float* d_hist_snap0,  float* d_hist_snap1,
    float* d_attn_out0, float* d_attn_out1, float* d_attn_out2,
    block_q8_K* d_attn0_q8, block_q8_K* d_attn1_q8, block_q8_K* d_attn2_q8
);

void launch_full_attn_layer_batch3(
    cudaStream_t stream, const GPUFullAttnWeights* w_fa,
    float* d_x0, float* d_x1, float* d_x2,
    float* d_x_norm,
    block_q8_K* d_x0_q8, block_q8_K* d_x1_q8, block_q8_K* d_x2_q8,
    float* d_qz0, float* d_qz1, float* d_qz2,
    float* d_kv0, float* d_kv1, float* d_kv2,
    float* d_kv_layer, const int pos[3],
    float* d_attn_out0, float* d_attn_out1, float* d_attn_out2,
    block_q8_K* d_attn0_q8, block_q8_K* d_attn1_q8, block_q8_K* d_attn2_q8
);

} // namespace qwen38