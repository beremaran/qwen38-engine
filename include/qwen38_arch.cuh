#pragma once
#include "../qwen38_common.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace qwen38 {

class KvCache;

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

// One warp dots a Q5_K row against NT Q8_K vectors, reading each weight once.
// Lane l owns 4 bytes of every block: sub-block pair c = l / 8, offset 4 * (l % 8),
// so qs, qh and the activations load as 32-bit words and multiply with dp4a.
// out[t] is the full dot product on every lane.
template<int N_BLOCKS, int NT>
__device__ __forceinline__ void cuda_warp_dot_q5_K(
    const block_q5_K* __restrict__ w_row,
    const block_q8_K* const (&x)[NT],
    int lane_id,
    float (&out)[NT]
) {
    const int c = lane_id >> 3;
    const int o = (lane_id & 7) * 4;
    const int is = 2 * c;
    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    #pragma unroll 4
    for (int b = 0; b < N_BLOCKS; ++b) {
        const block_q5_K& w = w_row[b];
        const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&w.d));
        int sc1, m1, sc2, m2;
        if (c < 2) {
            sc1 = w.scales[is] & 63;     m1 = w.scales[is + 4] & 63;
            sc2 = w.scales[is + 1] & 63; m2 = w.scales[is + 5] & 63;
        } else {
            sc1 = (w.scales[is + 4] & 0xF) | ((w.scales[is - 4] >> 6) << 4);
            m1  = (w.scales[is + 4] >>  4) | ((w.scales[is - 0] >> 6) << 4);
            sc2 = (w.scales[is + 5] & 0xF) | ((w.scales[is - 3] >> 6) << 4);
            m2  = (w.scales[is + 5] >>  4) | ((w.scales[is + 1] >> 6) << 4);
        }
        const uint32_t qs = *reinterpret_cast<const uint32_t*>(w.qs + 32 * c + o);
        const uint32_t qh = *reinterpret_cast<const uint32_t*>(w.qh + o);
        const int q_lo = int((qs & 0x0F0F0F0Fu) | (((qh >> is) & 0x01010101u) << 4));
        const int q_hi = int(((qs >> 4) & 0x0F0F0F0Fu) | (((qh >> (is + 1)) & 0x01010101u) << 4));

        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const block_q8_K& xb = x[t][b];
            const int x_lo = *reinterpret_cast<const int*>(xb.qs + 64 * c + o);
            const int x_hi = *reinterpret_cast<const int*>(xb.qs + 64 * c + 32 + o);
            const int dot  = sc1 * __dp4a(q_lo, x_lo, 0) + sc2 * __dp4a(q_hi, x_hi, 0);
            const int mins = m1 * __dp4a(0x01010101, x_lo, 0) + m2 * __dp4a(0x01010101, x_hi, 0);
            acc[t] += xb.d * (dm.x * float(dot) - dm.y * float(mins));
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) out[t] = warp_reduce_sum(acc[t]);
}

template<int N_BLOCKS>
__device__ __forceinline__ float cuda_warp_dot_q5_K(const block_q5_K* __restrict__ w_row, const block_q8_K* x_q8, int lane_id) {
    const block_q8_K* const x[1] = {x_q8};
    float out[1];
    cuda_warp_dot_q5_K<N_BLOCKS, 1>(w_row, x, lane_id, out);
    return out[0];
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
        const block_q8_K* const x[3] = {d_x0_q8, d_x1_q8, d_x2_q8};
        float s[3];
        cuda_warp_dot_q5_K<N_BLOCKS, 3>(W + (size_t)row * N_BLOCKS, x, lane_id, s);
        const float s0 = s[0], s1 = s[1], s2 = s[2];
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

void launch_ffn_gate_batch3_kernel(
    cudaStream_t stream, const block_q5_K* w_gate_cpu,
    const block_q8_K* d_x0_q8, const block_q8_K* d_x1_q8, const block_q8_K* d_x2_q8,
    float* d_gate_vals_3x, uint64_t* d_active_bitmask, float sparsity_threshold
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
    KvCache& kv, int kv_layer, const int pos[3],
    float* d_attn_out0, float* d_attn_out1, float* d_attn_out2,
    block_q8_K* d_attn0_q8, block_q8_K* d_attn1_q8, block_q8_K* d_attn2_q8
);

} // namespace qwen38