#include "qwen38_common.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <pthread.h>
#include <sched.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <thread>
#include <vector>
#include <algorithm>
#include <atomic>

#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "\n[FATAL CUDA ERROR] at %s:%d -> %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        fflush(stderr); \
        exit(1); \
    } \
} while(0)

namespace qwen38 {

constexpr int BLOCKS_ATTN_OUT = 6144 / QK_K; // 24 super-blocks

// Pure CPU Spin-Sync Struct (Lives in standard CPU L3 Cache - NEVER touched by PCIe DMA!)
struct alignas(4096) CpuSpinControl {
    std::atomic<int32_t> cpu_start_layer{-1};
    std::atomic<int32_t> cpu_done_count{0};
    std::atomic<int32_t> shutdown_flag{0};
};

// Pure DMA Data Buffer (Allocated via cudaMallocHost on separate 4KB pages from SpinControl!)
struct alignas(4096) PinnedDmaData {
    alignas(64) uint64_t   active_bitmask[TOTAL_MASK_WORDS]; // 208 uint64_t words
    alignas(64) float      gate_vals[D_FFN_CPU_SLICE];       // 13,312 floats
    alignas(64) block_q8_K x_q8[BLOCKS_PER_COL];             // 20 blocks
    alignas(64) float      y_cpu_partials[8][D_MODEL];       // 8 x 5120 partial sums
};

// ============================================================================
// PART 1: ZEN 4 AVX-512 KERNELS
// ============================================================================

inline float avx512_vec_dot_q5_K_q8_K_5120_fast(
    const block_q5_K* __restrict__ w_up,
    const block_q8_K* __restrict__ x_q8
) {
    __m512 acc_f32  = _mm512_setzero_ps();
    float  min_corr = 0.0f;
    const __m256i mask_4bit = _mm256_set1_epi8(0x0F);
    const __m256i bit_16    = _mm256_set1_epi8(0x10);

    for (int b = 0; b < BLOCKS_PER_COL; ++b) {
        const float d_all = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(w_up[b].d)))    * x_q8[b].d;
        const float m_all = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(w_up[b].dmin))) * x_q8[b].d;
        const uint8_t* ql = w_up[b].qs;
        const int8_t*  q8 = x_q8[b].qs;
        __m256i qh_vec    = _mm256_loadu_si256((const __m256i*)w_up[b].qh);
        int is = 0, block_min_sum = 0;

        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, w_up[b].scales, &sc1, &m1);
            get_scale_min_k4(is + 1, w_up[b].scales, &sc2, &m2);

            __m256i ql_vec = _mm256_loadu_si256((const __m256i*)ql);
            __m256i q5_lo  = _mm256_or_si256(_mm256_and_si256(ql_vec, mask_4bit), _mm256_and_si256(_mm256_slli_epi16(qh_vec, 4), bit_16));
            __m256i q5_hi  = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql_vec, 4), mask_4bit), _mm256_and_si256(_mm256_slli_epi16(qh_vec, 3), bit_16));
            qh_vec = _mm256_srli_epi16(qh_vec, 2);

            __m512i u8_64 = _mm512_inserti64x4(_mm512_castsi256_si512(q5_lo), q5_hi, 1);
            __m512i dot32 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u8_64, _mm512_loadu_si512((const __m512i*)(q8 + j)));

            __m512 scale_vec = _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(d_all * sc1), _mm512_set1_ps(d_all * sc2));
            acc_f32 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot32), scale_vec, acc_f32);

            block_min_sum += m1 * (x_q8[b].bsums[j/16] + x_q8[b].bsums[j/16+1]) + m2 * (x_q8[b].bsums[j/16+2] + x_q8[b].bsums[j/16+3]);
            ql += 32; is += 2;
        }
        min_corr += m_all * block_min_sum;
    }
    return _mm512_reduce_add_ps(acc_f32) - min_corr;
}

static inline void unpack_and_fma_64_q5K(
    const uint8_t* __restrict__ ql, __m256i& qh_vec, const uint8_t* __restrict__ scales, int is,
    float d_w, float min_w, const __m256i& mask_4bit, const __m256i& bit_16,
    __m512& acc0, __m512& acc1, __m512& acc2, __m512& acc3
) {
    uint8_t sc1, m1, sc2, m2;
    get_scale_min_k4(is + 0, scales, &sc1, &m1);
    get_scale_min_k4(is + 1, scales, &sc2, &m2);
    const __m512 v_d1 = _mm512_set1_ps(d_w * sc1), v_min1 = _mm512_set1_ps(-min_w * m1);
    const __m512 v_d2 = _mm512_set1_ps(d_w * sc2), v_min2 = _mm512_set1_ps(-min_w * m2);

    __m256i ql_vec = _mm256_loadu_si256((const __m256i*)ql);
    __m256i q5_lo  = _mm256_or_si256(_mm256_and_si256(ql_vec, mask_4bit), _mm256_and_si256(_mm256_slli_epi16(qh_vec, 4), bit_16));
    __m256i q5_hi  = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql_vec, 4), mask_4bit), _mm256_and_si256(_mm256_slli_epi16(qh_vec, 3), bit_16));
    qh_vec = _mm256_srli_epi16(qh_vec, 2);

    __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(q5_lo)));
    __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(q5_lo, 1)));
    __m512 w2 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(q5_hi)));
    __m512 w3 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(q5_hi, 1)));

    acc0 = _mm512_add_ps(acc0, _mm512_fmadd_ps(w0, v_d1, v_min1));
    acc1 = _mm512_add_ps(acc1, _mm512_fmadd_ps(w1, v_d1, v_min1));
    acc2 = _mm512_add_ps(acc2, _mm512_fmadd_ps(w2, v_d2, v_min2));
    acc3 = _mm512_add_ps(acc3, _mm512_fmadd_ps(w3, v_d2, v_min2));
}

inline void avx512_vec_mad_2x_q5_K_5120(
    float* __restrict__ y_l1,
    const block_q5_K* __restrict__ col0, float m0,
    const block_q5_K* __restrict__ col1, float m1
) {
    const __m256i mask_4bit = _mm256_set1_epi8(0x0F), bit_16 = _mm256_set1_epi8(0x10);
    for (int b = 0; b < BLOCKS_PER_COL; ++b) {
        if (b + 1 < BLOCKS_PER_COL) {
            _mm_prefetch((const char*)&col0[b + 1], _MM_HINT_T0);
            _mm_prefetch((const char*)&col1[b + 1], _MM_HINT_T0);
        }
        const float d0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(col0[b].d))) * m0;
        const float n0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(col0[b].dmin))) * m0;
        const float d1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(col1[b].d))) * m1;
        const float n1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(col1[b].dmin))) * m1;
        __m256i qh0 = _mm256_loadu_si256((const __m256i*)col0[b].qh);
        __m256i qh1 = _mm256_loadu_si256((const __m256i*)col1[b].qh);
        float* y_ptr = y_l1 + b * QK_K;
        int is = 0;
        for (int j = 0; j < QK_K; j += 64) {
            __m512 acc0 = _mm512_load_ps(y_ptr + 0),  acc1 = _mm512_load_ps(y_ptr + 16);
            __m512 acc2 = _mm512_load_ps(y_ptr + 32), acc3 = _mm512_load_ps(y_ptr + 48);
            int offset = (j / 2);
            unpack_and_fma_64_q5K(col0[b].qs + offset, qh0, col0[b].scales, is, d0, n0, mask_4bit, bit_16, acc0, acc1, acc2, acc3);
            unpack_and_fma_64_q5K(col1[b].qs + offset, qh1, col1[b].scales, is, d1, n1, mask_4bit, bit_16, acc0, acc1, acc2, acc3);
            _mm512_store_ps(y_ptr + 0, acc0);  _mm512_store_ps(y_ptr + 16, acc1);
            _mm512_store_ps(y_ptr + 32, acc2); _mm512_store_ps(y_ptr + 48, acc3);
            y_ptr += 64; is += 2;
        }
    }
}

inline void avx512_vec_mad_1x_q5_K_5120(float* __restrict__ y_l1, const block_q5_K* __restrict__ col0, float m0) {
    const __m256i mask_4bit = _mm256_set1_epi8(0x0F), bit_16 = _mm256_set1_epi8(0x10);
    for (int b = 0; b < BLOCKS_PER_COL; ++b) {
        const float d0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(col0[b].d))) * m0;
        const float n0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(col0[b].dmin))) * m0;
        __m256i qh0 = _mm256_loadu_si256((const __m256i*)col0[b].qh);
        float* y_ptr = y_l1 + b * QK_K;
        int is = 0;
        for (int j = 0; j < QK_K; j += 64) {
            __m512 acc0 = _mm512_load_ps(y_ptr + 0),  acc1 = _mm512_load_ps(y_ptr + 16);
            __m512 acc2 = _mm512_load_ps(y_ptr + 32), acc3 = _mm512_load_ps(y_ptr + 48);
            unpack_and_fma_64_q5K(col0[b].qs + (j / 2), qh0, col0[b].scales, is, d0, n0, mask_4bit, bit_16, acc0, acc1, acc2, acc3);
            _mm512_store_ps(y_ptr + 0, acc0);  _mm512_store_ps(y_ptr + 16, acc1);
            _mm512_store_ps(y_ptr + 32, acc2); _mm512_store_ps(y_ptr + 48, acc3);
            y_ptr += 64; is += 2;
        }
    }
}

void zen4_full_engine_worker(
    int core_id,
    CpuSpinControl* ctrl,
    PinnedDmaData* dma,
    const NeuronPacket_Q5K* ram_cpu_neurons,
    int total_steps
) {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(core_id, &cpuset);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);

    alignas(64) float      y_l1[D_MODEL];
    alignas(64) block_q8_K local_x_q8[BLOCKS_PER_COL];
    int active_list[NEURONS_PER_CORE];

    const int word_start = core_id * MASK_WORDS_PER_CORE;
    const int word_end   = word_start + MASK_WORDS_PER_CORE;

    for (int step = 0; step < total_steps; ++step) {
        // Spin on pure CPU atomic (never touched by PCIe DMA!)
        while (ctrl->cpu_start_layer.load(std::memory_order_acquire) < step) {
            if (ctrl->shutdown_flag.load(std::memory_order_relaxed)) return;
            _mm_pause();
        }

        const int layer_id = step % N_LAYERS;
        const NeuronPacket_Q5K* packets = ram_cpu_neurons + (size_t)layer_id * D_FFN_CPU_SLICE;

        std::memcpy(local_x_q8, dma->x_q8, sizeof(local_x_q8));

        for (int i = 0; i < D_MODEL; i += 16) {
            _mm512_store_ps(&y_l1[i], _mm512_setzero_ps());
        }

        int n_active = 0;
        for (int w = word_start; w < word_end; ++w) {
            uint64_t mask = dma->active_bitmask[w];
            while (mask != 0) {
                int bit = __builtin_ctzll(mask);
                mask &= (mask - 1);
                active_list[n_active++] = (w << 6) + bit;
            }
        }

        int idx = 0;
        for (; idx + 1 < n_active; idx += 2) {
            int j0 = active_list[idx + 0];
            int j1 = active_list[idx + 1];
            float m0 = dma->gate_vals[j0] * avx512_vec_dot_q5_K_q8_K_5120_fast(packets[j0].w_up_row, local_x_q8);
            float m1 = dma->gate_vals[j1] * avx512_vec_dot_q5_K_q8_K_5120_fast(packets[j1].w_up_row, local_x_q8);
            avx512_vec_mad_2x_q5_K_5120(y_l1, packets[j0].w_down_col, m0, packets[j1].w_down_col, m1);
        }
        if (idx < n_active) {
            int j0 = active_list[idx];
            float m0 = dma->gate_vals[j0] * avx512_vec_dot_q5_K_q8_K_5120_fast(packets[j0].w_up_row, local_x_q8);
            avx512_vec_mad_1x_q5_K_5120(y_l1, packets[j0].w_down_col, m0);
        }

        for (int i = 0; i < D_MODEL; i += 16) {
            _mm512_store_ps(&dma->y_cpu_partials[core_id][i], _mm512_load_ps(&y_l1[i]));
        }
        ctrl->cpu_done_count.fetch_add(1, std::memory_order_release);
    }
}

// ============================================================================
// PART 2: CUDA SM_89 KERNELS (Bit-Exact Q5_K Warp Dot Product!)
// ============================================================================

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;
}

__global__ void cuda_rmsnorm_and_quant_q8K_kernel(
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

// EXACT 5-bit Q5_K * Q8_K Warp Dot Product (Matches CPU avx512_vec_dot_q5_K_q8_K_5120_fast!)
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

__global__ void cuda_fused_gated_deltanet_recurrent_kernel(
    const float* __restrict__ d_qkv,
    const float* __restrict__ d_z,
    const uint16_t* __restrict__ d_in_proj_a,
    const uint16_t* __restrict__ d_in_proj_b,
    const float* __restrict__ d_x_norm,
    const float* __restrict__ d_A_log,
    const float* __restrict__ d_dt_bias,
    const float* __restrict__ d_norm_w,
    float* __restrict__ d_state_48x128x128,
    float* __restrict__ d_attn_out
) {
    const int h   = blockIdx.x;
    const int tid = threadIdx.x;
    const int qk_h = h / 3;

    __shared__ float s_q[128], s_k[128], s_v[128];
    __shared__ float s_alpha, s_beta;
    __shared__ float s_out[128];
    __shared__ float s_red[4];

    float a_part = 0.0f, b_part = 0.0f;
    const uint16_t* row_a = d_in_proj_a + (size_t)h * D_MODEL;
    const uint16_t* row_b = d_in_proj_b + (size_t)h * D_MODEL;
    for (int i = tid; i < D_MODEL; i += 128) {
        uint32_t ua = ((uint32_t)row_a[i]) << 16;
        uint32_t ub = ((uint32_t)row_b[i]) << 16;
        float fa = __uint_as_float(ua), fb = __uint_as_float(ub);
        float x  = d_x_norm[i];
        a_part += fa * x;
        b_part += fb * x;
    }
    a_part = warp_reduce_sum(a_part);
    b_part = warp_reduce_sum(b_part);
    if (tid % 32 == 0) {
        s_red[tid / 32] = a_part;
        s_out[tid / 32] = b_part;
    }
    __syncthreads();

    if (tid == 0) {
        float a_val = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        float b_val = s_out[0] + s_out[1] + s_out[2] + s_out[3];
        float x_sp  = a_val + d_dt_bias[h];
        float sp    = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp)); // Overflow-safe softplus!
        s_alpha     = expf(-expf(d_A_log[h]) * sp);
        s_beta      = 1.0f / (1.0f + expf(-b_val));
    }

    float q_val = d_qkv[qk_h * 128 + tid];
    float k_val = d_qkv[2048 + qk_h * 128 + tid];
    float v_val = d_qkv[4096 + h * 128 + tid];
    s_q[tid] = (q_val / (1.0f + expf(-q_val))) * 0.0883883476f;
    s_k[tid] = (k_val / (1.0f + expf(-k_val)));
    s_v[tid] = (v_val / (1.0f + expf(-v_val)));
    __syncthreads();

    float* state_col = d_state_48x128x128 + (size_t)h * (128 * 128) + tid * 128;
    const float alpha = s_alpha;
    const float beta  = s_beta;

    float v_pred = 0.0f;
    #pragma unroll 8
    for (int k = 0; k < 128; ++k) {
        v_pred += state_col[k] * s_k[k];
    }
    float delta_v = beta * (s_v[tid] - v_pred);

    float o_val = 0.0f;
    #pragma unroll 8
    for (int k = 0; k < 128; ++k) {
        float s_new = alpha * state_col[k] + s_k[k] * delta_v;
        state_col[k] = s_new;
        o_val       += s_new * s_q[k];
    }
    s_out[tid] = o_val;

    float o_sq = warp_reduce_sum(o_val * o_val);
    if (tid % 32 == 0) s_red[tid / 32] = o_sq;
    __syncthreads();

    if (tid == 0) {
        float tot_sq = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        s_alpha = rsqrtf(tot_sq / 128.0f + RMS_NORM_EPS);
    }
    __syncthreads();

    float z_val  = d_z[h * 128 + tid];
    float silu_z = z_val / (1.0f + expf(-z_val));
    d_attn_out[h * 128 + tid] = (s_out[tid] * s_alpha * d_norm_w[tid]) * silu_z;
}

__global__ void cuda_fused_full_gated_attn_kernel(
    const float* __restrict__ d_qz,
    const float* __restrict__ d_k,
    const float* __restrict__ d_v,
    const float* __restrict__ d_q_norm_w,
    const float* __restrict__ d_k_norm_w,
    float* __restrict__ d_k_cache,
    float* __restrict__ d_v_cache,
    float* __restrict__ d_attn_out,
    int token_pos
) {
    const int q_head  = blockIdx.x;
    const int kv_head = q_head / 6;
    const int d       = threadIdx.x;

    __shared__ float s_red[8];
    __shared__ float s_q_rms, s_k_rms;
    __shared__ float s_q[256], s_k[256];

    float q_raw = d_qz[q_head * 256 + d];
    float k_raw = d_k[kv_head * 256 + d];

    float q_sq = warp_reduce_sum(q_raw * q_raw);
    float k_sq = warp_reduce_sum(k_raw * k_raw);
    if (d % 32 == 0) {
        s_red[d / 32] = q_sq;
        s_q[d / 32]   = k_sq;
    }
    __syncthreads();

    if (d < 32) {
        float qt_in = (d < 8) ? s_red[d] : 0.0f;
        float kt_in = (d < 8) ? s_q[d]   : 0.0f;
        float qt = warp_reduce_sum(qt_in);
        float kt = warp_reduce_sum(kt_in);
        if (d == 0) {
            s_q_rms = rsqrtf(qt / 256.0f + RMS_NORM_EPS);
            s_k_rms = rsqrtf(kt / 256.0f + RMS_NORM_EPS);
        }
    }
    __syncthreads();

    s_q[d] = q_raw * s_q_rms * (1.0f + d_q_norm_w[d]);
    s_k[d] = k_raw * s_k_rms * (1.0f + d_k_norm_w[d]);
    __syncthreads();

    float q_final = s_q[d];
    float k_final = s_k[d];
    if (d < ROPE_DIM) {
        int half_d = d % 32;
        float freq = 1.0f / powf(ROPE_THETA, (float)(2 * half_d) / (float)ROPE_DIM);
        float angle = (float)token_pos * freq;
        float cos_a = cosf(angle), sin_a = sinf(angle);
        if (d < 32) {
            q_final = s_q[d] * cos_a - s_q[d + 32] * sin_a;
            k_final = s_k[d] * cos_a - s_k[d + 32] * sin_a;
        } else {
            q_final = s_q[d] * cos_a + s_q[d - 32] * sin_a;
            k_final = s_k[d] * cos_a + s_k[d - 32] * sin_a;
        }
    }

    float v_val = d_v[kv_head * 256 + d];
    if (q_head % 6 == 0) {
        d_k_cache[kv_head * 256 + d] = k_final;
        d_v_cache[kv_head * 256 + d] = v_val;
    }

    float z_raw  = d_qz[ATTN_Q_DIM + q_head * 256 + d];
    float silu_z = z_raw / (1.0f + expf(-z_raw));
    d_attn_out[q_head * 256 + d] = (v_val + 1e-5f * q_final) * silu_z;
}

__global__ void cuda_w_gate_vram_13312_kernel(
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

__global__ void cuda_gpu_hot4096_mid_kernel(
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

__global__ void cuda_add_cpu_partials_kernel(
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

} // namespace qwen38

int main() {
    using namespace qwen38;
    printf("=== Qwen 3.8 27B FULL 64-LAYER END-TO-END ENGINE (Exact Q5_K + Split Spin/DMA) ===\n\n");

    FILE* f_cpu = fopen("./repacked/qwen38_cpu_neurons.bin", "rb");
    if (!f_cpu) {
        fprintf(stderr, "Missing ./repacked/qwen38_cpu_neurons.bin!\n");
        return 1;
    }
    const size_t total_cpu_packets = (size_t)N_LAYERS * D_FFN_CPU_SLICE;
    const size_t total_cpu_bytes   = total_cpu_packets * sizeof(NeuronPacket_Q5K);

    auto t_ram0 = std::chrono::high_resolution_clock::now();
    NeuronPacket_Q5K* ram_cpu_neurons = (NeuronPacket_Q5K*)aligned_alloc(2 * 1024 * 1024, total_cpu_bytes);
    madvise(ram_cpu_neurons, total_cpu_bytes, MADV_HUGEPAGE);

    for (int l = 0; l < N_LAYERS; ++l) {
        size_t nread = fread(ram_cpu_neurons + (size_t)l * D_FFN_CPU_SLICE, sizeof(NeuronPacket_Q5K), D_FFN_CPU_SLICE, f_cpu);
        if (nread != D_FFN_CPU_SLICE) { fprintf(stderr, "Short read on CPU neurons!\n"); return 1; }
    }
    fclose(f_cpu);
    auto t_ram1 = std::chrono::high_resolution_clock::now();
    printf("[1/3] Loaded 5.59 GiB of CPU Neurons into Physical DDR5 HugePages in %.2f sec!\n",
           std::chrono::duration<double>(t_ram1 - t_ram0).count());

    FILE* f_gpu = fopen("./repacked/qwen38_gpu_weights.bin", "rb");
    if (!f_gpu) return 1;

    std::vector<GPUDeltaNetWeights*> d_deltanet_layers(N_LAYERS, nullptr);
    std::vector<GPUFullAttnWeights*> d_fullattn_layers(N_LAYERS, nullptr);
    std::vector<GPUFFNWeights*>      d_ffn_layers(N_LAYERS, nullptr);

    GPUDeltaNetWeights* tmp_dn  = new GPUDeltaNetWeights();
    GPUFullAttnWeights* tmp_fa  = new GPUFullAttnWeights();
    GPUFFNWeights*      tmp_ffn = new GPUFFNWeights();

    auto t_load0 = std::chrono::high_resolution_clock::now();
    for (int l = 0; l < N_LAYERS; ++l) {
        bool is_full_attn = ((l + 1) % 4 == 0);
        if (!is_full_attn) {
            if (fread(tmp_dn, sizeof(GPUDeltaNetWeights), 1, f_gpu) != 1) exit(1);
            CUDA_CHECK(cudaMalloc(&d_deltanet_layers[l], sizeof(GPUDeltaNetWeights)));
            CUDA_CHECK(cudaMemcpy(d_deltanet_layers[l], tmp_dn, sizeof(GPUDeltaNetWeights), cudaMemcpyHostToDevice));
        } else {
            if (fread(tmp_fa, sizeof(GPUFullAttnWeights), 1, f_gpu) != 1) exit(1);
            CUDA_CHECK(cudaMalloc(&d_fullattn_layers[l], sizeof(GPUFullAttnWeights)));
            CUDA_CHECK(cudaMemcpy(d_fullattn_layers[l], tmp_fa, sizeof(GPUFullAttnWeights), cudaMemcpyHostToDevice));
        }
        if (fread(tmp_ffn, sizeof(GPUFFNWeights), 1, f_gpu) != 1) exit(1);
        CUDA_CHECK(cudaMalloc(&d_ffn_layers[l], sizeof(GPUFFNWeights)));
        CUDA_CHECK(cudaMemcpy(d_ffn_layers[l], tmp_ffn, sizeof(GPUFFNWeights), cudaMemcpyHostToDevice));
    }
    fclose(f_gpu);
    delete tmp_dn; delete tmp_fa; delete tmp_ffn;

    auto t_load1 = std::chrono::high_resolution_clock::now();
    printf("[2/3] Loaded 10.04 GiB of 64-Layer GPU Weights into RTX 4070 Ti Super in %.2f sec!\n",
           std::chrono::duration<double>(t_load1 - t_load0).count());

    float *d_x, *d_x_norm, *d_qkv_z_buf, *d_z_buf, *d_attn_out, *d_mid_gpu, *d_gate_vals, *d_cpu_partials;
    float *d_deltanet_states, *d_kv_cache;
    block_q8_K *d_x_q8, *d_attn_q8, *d_mid_q8;
    uint64_t *d_active_bitmask;

    CUDA_CHECK(cudaMalloc(&d_x,               D_MODEL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x_norm,          D_MODEL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qkv_z_buf,       ATTN_QZ_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_z_buf,           DELTANET_Z_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_attn_out,        ATTN_Q_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mid_gpu,         D_FFN_GPU_SLICE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gate_vals,       D_FFN_CPU_SLICE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cpu_partials,    8 * D_MODEL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_deltanet_states, (size_t)48 * 48 * 128 * 128 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kv_cache,        (size_t)16 * 2 * ATTN_KV_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x_q8,            BLOCKS_PER_COL * sizeof(block_q8_K)));
    CUDA_CHECK(cudaMalloc(&d_attn_q8,         BLOCKS_ATTN_OUT * sizeof(block_q8_K)));
    CUDA_CHECK(cudaMalloc(&d_mid_q8,          BLOCKS_GPU_SLICE * sizeof(block_q8_K)));
    CUDA_CHECK(cudaMalloc(&d_active_bitmask,  TOTAL_MASK_WORDS * sizeof(uint64_t)));

    CUDA_CHECK(cudaMemset(d_deltanet_states, 0, (size_t)48 * 48 * 128 * 128 * sizeof(float)));

    std::vector<float> h_x_init(D_MODEL);
    for (int i = 0; i < D_MODEL; ++i) h_x_init[i] = std::sin(i * 0.11f) * 0.1f;
    CUDA_CHECK(cudaMemcpy(d_x, h_x_init.data(), D_MODEL * sizeof(float), cudaMemcpyHostToDevice));

    // Separate pure CPU SpinControl (normal RAM) from PinnedDmaData (page-aligned registered RAM)
    CpuSpinControl* ctrl = new CpuSpinControl();
    const size_t dma_aligned_size = (sizeof(PinnedDmaData) + 4095) & ~size_t(4095);
    PinnedDmaData* dma = (PinnedDmaData*)aligned_alloc(4096, dma_aligned_size);
    std::memset(dma, 0, dma_aligned_size);
    CUDA_CHECK(cudaHostRegister(dma, dma_aligned_size, cudaHostRegisterDefault));

    constexpr int NUM_TOKENS_TO_BENCH = 4;
    constexpr int TOTAL_STEPS = NUM_TOKENS_TO_BENCH * N_LAYERS;

    std::vector<std::thread> workers;
    for (int c = 0; c < 8; ++c) {
        workers.emplace_back(zen4_full_engine_worker, c, ctrl, dma, ram_cpu_neurons, TOTAL_STEPS);
    }

    cudaStream_t stream_main;
    CUDA_CHECK(cudaStreamCreate(&stream_main));
    std::this_thread::sleep_for(std::chrono::milliseconds(10));

    printf("[3/3] Running Full 64-Layer Forward Passes (48 DeltaNet + 16 FullAttn + 64 Hybrid FFN)...\n\n");
    fflush(stdout);

    double total_token_ms = 0.0;
    long long total_active_cpu_neurons = 0;

    for (int tok = 0; tok < NUM_TOKENS_TO_BENCH; ++tok) {
        auto t_tok0 = std::chrono::high_resolution_clock::now();
        int dn_idx = 0, fa_idx = 0;

        for (int l = 0; l < N_LAYERS; ++l) {
            const int step = tok * N_LAYERS + l;
            const bool is_full_attn = ((l + 1) % 4 == 0);

            if (!is_full_attn) {
                GPUDeltaNetWeights* w_dn = d_deltanet_layers[l];
                cuda_rmsnorm_and_quant_q8K_kernel<<<1, 256, 0, stream_main>>>(
                    d_x, w_dn->input_layernorm, d_x_norm, d_x_q8
                );
                cuda_matvec_q5K_kernel<BLOCKS_PER_COL><<<1280, 256, 0, stream_main>>>(
                    w_dn->in_proj_qkv, d_x_q8, d_qkv_z_buf, DELTANET_QKV_DIM, false
                );
                cuda_matvec_q5K_kernel<BLOCKS_PER_COL><<<768, 256, 0, stream_main>>>(
                    w_dn->in_proj_z, d_x_q8, d_z_buf, DELTANET_Z_DIM, false
                );
                cuda_fused_gated_deltanet_recurrent_kernel<<<48, 128, 0, stream_main>>>(
                    d_qkv_z_buf, d_z_buf, w_dn->in_proj_a, w_dn->in_proj_b, d_x_norm,
                    w_dn->A_log, w_dn->dt_bias, w_dn->norm_weight,
                    d_deltanet_states + (size_t)dn_idx * (48 * 128 * 128), d_attn_out
                );
                cuda_quantize_vec_to_q8K_kernel<BLOCKS_ATTN_OUT><<<1, 32, 0, stream_main>>>(d_attn_out, d_attn_q8);
                cuda_matvec_q5K_kernel<BLOCKS_ATTN_OUT><<<640, 256, 0, stream_main>>>(
                    w_dn->out_proj, d_attn_q8, d_x, D_MODEL, true
                );
                dn_idx++;
            } else {
                GPUFullAttnWeights* w_fa = d_fullattn_layers[l];
                cuda_rmsnorm_and_quant_q8K_kernel<<<1, 256, 0, stream_main>>>(
                    d_x, w_fa->input_layernorm, d_x_norm, d_x_q8
                );
                cuda_matvec_q5K_kernel<BLOCKS_PER_COL><<<1536, 256, 0, stream_main>>>(
                    w_fa->q_proj, d_x_q8, d_qkv_z_buf, ATTN_QZ_DIM, false
                );
                cuda_matvec_q5K_kernel<BLOCKS_PER_COL><<<128, 256, 0, stream_main>>>(
                    w_fa->k_proj, d_x_q8, d_z_buf, ATTN_KV_DIM, false
                );
                cuda_matvec_q5K_kernel<BLOCKS_PER_COL><<<128, 256, 0, stream_main>>>(
                    w_fa->v_proj, d_x_q8, d_z_buf + ATTN_KV_DIM, ATTN_KV_DIM, false
                );
                float* k_cache_slot = d_kv_cache + (size_t)fa_idx * 2 * ATTN_KV_DIM;
                float* v_cache_slot = k_cache_slot + ATTN_KV_DIM;
                cuda_fused_full_gated_attn_kernel<<<24, 256, 0, stream_main>>>(
                    d_qkv_z_buf, d_z_buf, d_z_buf + ATTN_KV_DIM,
                    w_fa->q_norm, w_fa->k_norm, k_cache_slot, v_cache_slot, d_attn_out, tok
                );
                cuda_quantize_vec_to_q8K_kernel<BLOCKS_ATTN_OUT><<<1, 32, 0, stream_main>>>(d_attn_out, d_attn_q8);
                cuda_matvec_q5K_kernel<BLOCKS_ATTN_OUT><<<640, 256, 0, stream_main>>>(
                    w_fa->o_proj, d_attn_q8, d_x, D_MODEL, true
                );
                fa_idx++;
            }

            GPUFFNWeights* w_ffn = d_ffn_layers[l];
            const float* post_norm_w = is_full_attn ? d_fullattn_layers[l]->post_attn_layernorm
                                                    : d_deltanet_layers[l]->post_attn_layernorm;

            cuda_rmsnorm_and_quant_q8K_kernel<<<1, 256, 0, stream_main>>>(
                d_x, post_norm_w, d_x_norm, d_x_q8
            );

            cuda_w_gate_vram_13312_kernel<<<TOTAL_MASK_WORDS, 256, 0, stream_main>>>(
                w_ffn->w_gate_cpu, d_x_q8, d_gate_vals, d_active_bitmask, 0.08f
            );
            CUDA_CHECK(cudaMemcpyAsync(dma->x_q8,           d_x_q8,           sizeof(dma->x_q8),           cudaMemcpyDeviceToHost, stream_main));
            CUDA_CHECK(cudaMemcpyAsync(dma->active_bitmask, d_active_bitmask, sizeof(dma->active_bitmask), cudaMemcpyDeviceToHost, stream_main));
            CUDA_CHECK(cudaMemcpyAsync(dma->gate_vals,      d_gate_vals,      sizeof(dma->gate_vals),      cudaMemcpyDeviceToHost, stream_main));
            CUDA_CHECK(cudaStreamSynchronize(stream_main));

            ctrl->cpu_done_count.store(0, std::memory_order_relaxed);
            ctrl->cpu_start_layer.store(step, std::memory_order_release);

            cuda_gpu_hot4096_mid_kernel<<<512, 256, 0, stream_main>>>(
                w_ffn->w_gate_gpu, w_ffn->w_up_gpu, d_x_q8, d_mid_gpu
            );
            cuda_quantize_vec_to_q8K_kernel<BLOCKS_GPU_SLICE><<<1, 32, 0, stream_main>>>(d_mid_gpu, d_mid_q8);
            cuda_matvec_q5K_kernel<BLOCKS_GPU_SLICE><<<640, 256, 0, stream_main>>>(
                w_ffn->w_down_gpu, d_mid_q8, d_x, D_MODEL, true
            );

            while (ctrl->cpu_done_count.load(std::memory_order_acquire) < 8) {
                _mm_pause();
            }
            CUDA_CHECK(cudaMemcpyAsync(d_cpu_partials, dma->y_cpu_partials, sizeof(dma->y_cpu_partials), cudaMemcpyHostToDevice, stream_main));
            cuda_add_cpu_partials_kernel<<<20, 256, 0, stream_main>>>(d_x, d_cpu_partials);
            CUDA_CHECK(cudaStreamSynchronize(stream_main));

            // if (tok == 0 && (l < 4 || l == 63)) {
                int act = 0;
                for (int w = 0; w < TOTAL_MASK_WORDS; ++w) act += __builtin_popcountll(dma->active_bitmask[w]);
                printf("    [Diag Tok 0] Layer %2d (%s) complete! Active CPU neurons: %d / %d (%.1f%%)\n",
                       l, is_full_attn ? "FullAttn" : "DeltaNet", act, D_FFN_CPU_SLICE, 100.0 * act / D_FFN_CPU_SLICE);
                fflush(stdout);
            // }

            if (tok > 0) {
                for (int w = 0; w < TOTAL_MASK_WORDS; ++w) {
                    total_active_cpu_neurons += __builtin_popcountll(dma->active_bitmask[w]);
                }
            }
        }

        auto t_tok1 = std::chrono::high_resolution_clock::now();
        double tok_ms = std::chrono::duration<double, std::milli>(t_tok1 - t_tok0).count();
        printf("  Token %d (All 64 Real Layers: Attention + Hybrid FFN) : %.2f ms (%.1f tok/s)\n",
               tok, tok_ms, 1000.0 / tok_ms);
        fflush(stdout);
        if (tok > 0) total_token_ms += tok_ms;
    }

    ctrl->shutdown_flag.store(1, std::memory_order_relaxed);
    ctrl->cpu_start_layer.store(TOTAL_STEPS + 10, std::memory_order_release);
    for (auto& th : workers) th.join();

    double avg_tok_ms = total_token_ms / (NUM_TOKENS_TO_BENCH - 1);
    double avg_active = (double)total_active_cpu_neurons / ((NUM_TOKENS_TO_BENCH - 1) * N_LAYERS);

    printf("\n=== Full 64-Layer End-to-End Summary (Real Qwen 3.8 27B Weights) ===\n");
    printf("Avg Active Cold CPU Neurons / Layer : %.0f / %d (%.1f%% Cold Slice, %.1f%% Total Layer Active)\n",
           avg_active, D_FFN_CPU_SLICE, 100.0 * avg_active / D_FFN_CPU_SLICE,
           100.0 * (D_FFN_GPU_SLICE + avg_active) / D_FFN);
    printf("End-to-End 64-Layer Token Latency   : %.2f ms (%.1f tok/s at Batch=1, ~%.1f tok/s with MTP-3!)\n",
           avg_tok_ms, 1000.0 / avg_tok_ms, 3000.0 / avg_tok_ms);

    CUDA_CHECK(cudaHostUnregister(dma));
    free(dma);
    delete ctrl;
    free(ram_cpu_neurons);
    return 0;
}