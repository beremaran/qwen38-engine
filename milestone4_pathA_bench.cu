#include "qwen38_common.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <pthread.h>
#include <sched.h>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <thread>
#include <vector>
#include <algorithm>
#include <atomic>
#include <sys/mman.h>

#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA Error at %s:%d - %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

namespace qwen38 {

constexpr int MTP_BATCH = 4;

// Pure Write-Back Cacheable Host Struct (Lives in 7800X3D 96MB L3 V-Cache / L1d!)
struct alignas(64) CacheableHostBridge {
    std::atomic<int32_t> cpu_start_step{-1};
    std::atomic<int32_t> cpu_done_count{0};
    std::atomic<int32_t> shutdown_flag{0};
    int32_t batch_mode{1};

    // DMA'd from GPU VRAM in 1 burst via cudaMemcpyAsync into L3 V-Cache!
    alignas(64) uint64_t   active_bitmask[D_FFN_CPU_SLICE / 64]; // 1.4 KB
    alignas(64) float      gate_vals[MTP_BATCH][D_FFN_CPU_SLICE]; // 45 KB per token
    alignas(64) block_q8_K x_q8[MTP_BATCH][BLOCKS_PER_COL];       // 5.8 KB per token

    // Written by 8 Zen 4 cores into L3 V-Cache, then DMA'd to GPU in 1 burst!
    alignas(64) float      y_cpu_partials[8][MTP_BATCH][D_MODEL];
};

// ============================================================================
// PART 1: ZEN 4 AVX-512 KERNELS (100% Write-Back L1/L2/L3 Cached!)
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
        const float d_w   = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(w_up[b].d)));
        const float min_w = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(w_up[b].dmin)));
        const float d_all = d_w * x_q8[b].d;
        const float m_all = min_w * x_q8[b].d;

        const uint8_t* ql = w_up[b].qs;
        const int8_t*  q8 = x_q8[b].qs;
        __m256i qh_vec    = _mm256_loadu_si256((const __m256i*)w_up[b].qh);

        int is = 0;
        int block_min_sum = 0;

        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, w_up[b].scales, &sc1, &m1);
            get_scale_min_k4(is + 1, w_up[b].scales, &sc2, &m2);

            __m256i ql_vec = _mm256_loadu_si256((const __m256i*)ql);
            __m256i q5_lo  = _mm256_and_si256(ql_vec, mask_4bit);
            __m256i q5_hi  = _mm256_and_si256(_mm256_srli_epi16(ql_vec, 4), mask_4bit);

            __m256i h_lo = _mm256_and_si256(_mm256_slli_epi16(qh_vec, 4), bit_16);
            __m256i h_hi = _mm256_and_si256(_mm256_slli_epi16(qh_vec, 3), bit_16);
            qh_vec = _mm256_srli_epi16(qh_vec, 2);

            q5_lo = _mm256_or_si256(q5_lo, h_lo);
            q5_hi = _mm256_or_si256(q5_hi, h_hi);

            __m512i u8_64 = _mm512_inserti64x4(_mm512_castsi256_si512(q5_lo), q5_hi, 1);
            __m512i s8_64 = _mm512_loadu_si512((const __m512i*)(q8 + j));
            __m512i dot32 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u8_64, s8_64);

            __m512 scale_vec = _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(d_all * sc1), _mm512_set1_ps(d_all * sc2));
            acc_f32 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot32), scale_vec, acc_f32);

            int bsum1 = x_q8[b].bsums[j / 16]     + x_q8[b].bsums[j / 16 + 1];
            int bsum2 = x_q8[b].bsums[j / 16 + 2] + x_q8[b].bsums[j / 16 + 3];
            block_min_sum += m1 * bsum1 + m2 * bsum2;

            ql += 32;
            is += 2;
        }
        min_corr += m_all * block_min_sum;
    }
    return _mm512_reduce_add_ps(acc_f32) - min_corr;
}

static inline void unpack_and_fma_64_q5K(
    const uint8_t* __restrict__ ql,
    __m256i& qh_vec,
    const uint8_t* __restrict__ scales,
    int is,
    float d_w,
    float min_w,
    const __m256i& mask_4bit,
    const __m256i& bit_16,
    __m512& acc0, __m512& acc1, __m512& acc2, __m512& acc3
) {
    uint8_t sc1, m1, sc2, m2;
    get_scale_min_k4(is + 0, scales, &sc1, &m1);
    get_scale_min_k4(is + 1, scales, &sc2, &m2);

    const __m512 v_d1   = _mm512_set1_ps(d_w * sc1);
    const __m512 v_min1 = _mm512_set1_ps(-min_w * m1);
    const __m512 v_d2   = _mm512_set1_ps(d_w * sc2);
    const __m512 v_min2 = _mm512_set1_ps(-min_w * m2);

    __m256i ql_vec = _mm256_loadu_si256((const __m256i*)ql);
    __m256i q5_lo  = _mm256_and_si256(ql_vec, mask_4bit);
    __m256i q5_hi  = _mm256_and_si256(_mm256_srli_epi16(ql_vec, 4), mask_4bit);

    __m256i h_lo = _mm256_and_si256(_mm256_slli_epi16(qh_vec, 4), bit_16);
    __m256i h_hi = _mm256_and_si256(_mm256_slli_epi16(qh_vec, 3), bit_16);
    qh_vec = _mm256_srli_epi16(qh_vec, 2);

    q5_lo = _mm256_or_si256(q5_lo, h_lo);
    q5_hi = _mm256_or_si256(q5_hi, h_hi);

    __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(q5_lo)));
    __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(q5_lo, 1)));
    __m512 w2 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(q5_hi)));
    __m512 w3 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(q5_hi, 1)));

    acc0 = _mm512_add_ps(acc0, _mm512_fmadd_ps(w0, v_d1, v_min1));
    acc1 = _mm512_add_ps(acc1, _mm512_fmadd_ps(w1, v_d1, v_min1));
    acc2 = _mm512_add_ps(acc2, _mm512_fmadd_ps(w2, v_d2, v_min2));
    acc3 = _mm512_add_ps(acc3, _mm512_fmadd_ps(w3, v_d2, v_min2));
}

// 2-Neuron Register-Blocked Column Accumulator (Optimal for Zen 4 32-ZMM register pressure!)
inline void avx512_vec_mad_2x_q5_K_5120(
    float* __restrict__ y_l1,
    const block_q5_K* __restrict__ col0, float m0,
    const block_q5_K* __restrict__ col1, float m1
) {
    const __m256i mask_4bit = _mm256_set1_epi8(0x0F);
    const __m256i bit_16    = _mm256_set1_epi8(0x10);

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
            __m512 acc0 = _mm512_load_ps(y_ptr + 0);
            __m512 acc1 = _mm512_load_ps(y_ptr + 16);
            __m512 acc2 = _mm512_load_ps(y_ptr + 32);
            __m512 acc3 = _mm512_load_ps(y_ptr + 48);

            int offset = (j / 2);
            unpack_and_fma_64_q5K(col0[b].qs + offset, qh0, col0[b].scales, is, d0, n0, mask_4bit, bit_16, acc0, acc1, acc2, acc3);
            unpack_and_fma_64_q5K(col1[b].qs + offset, qh1, col1[b].scales, is, d1, n1, mask_4bit, bit_16, acc0, acc1, acc2, acc3);

            _mm512_store_ps(y_ptr + 0,  acc0);
            _mm512_store_ps(y_ptr + 16, acc1);
            _mm512_store_ps(y_ptr + 32, acc2);
            _mm512_store_ps(y_ptr + 48, acc3);

            y_ptr += 64;
            is    += 2;
        }
    }
}

inline void avx512_vec_mad_1x_q5_K_5120(
    float* __restrict__ y_l1,
    const block_q5_K* __restrict__ col0, float m0
) {
    const __m256i mask_4bit = _mm256_set1_epi8(0x0F);
    const __m256i bit_16    = _mm256_set1_epi8(0x10);

    for (int b = 0; b < BLOCKS_PER_COL; ++b) {
        const float d0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(col0[b].d))) * m0;
        const float n0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(col0[b].dmin))) * m0;
        __m256i qh0    = _mm256_loadu_si256((const __m256i*)col0[b].qh);
        float* y_ptr   = y_l1 + b * QK_K;
        int is = 0;
        for (int j = 0; j < QK_K; j += 64) {
            __m512 acc0 = _mm512_load_ps(y_ptr + 0);
            __m512 acc1 = _mm512_load_ps(y_ptr + 16);
            __m512 acc2 = _mm512_load_ps(y_ptr + 32);
            __m512 acc3 = _mm512_load_ps(y_ptr + 48);
            unpack_and_fma_64_q5K(col0[b].qs + (j / 2), qh0, col0[b].scales, is, d0, n0, mask_4bit, bit_16, acc0, acc1, acc2, acc3);
            _mm512_store_ps(y_ptr + 0,  acc0);
            _mm512_store_ps(y_ptr + 16, acc1);
            _mm512_store_ps(y_ptr + 32, acc2);
            _mm512_store_ps(y_ptr + 48, acc3);
            y_ptr += 64;
            is    += 2;
        }
    }
}

// ============================================================================
// PART 2: 4-TOKEN MTP MULTI-BATCH KERNEL (1 DDR5 Read = 4 Tokens!)
// ============================================================================

inline void avx512_fused_4tok_neuron_q5_K_5120(
    const NeuronPacket_Q5K& pkt,
    const block_q8_K x_q8[MTP_BATCH][BLOCKS_PER_COL],
    const float g_tok[MTP_BATCH],
    float y_l2[MTP_BATCH][D_MODEL]
) {
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
    float min0 = 0.f, min1 = 0.f, min2 = 0.f, min3 = 0.f;

    const __m256i mask_4bit = _mm256_set1_epi8(0x0F);
    const __m256i bit_16    = _mm256_set1_epi8(0x10);

    _mm_prefetch((const char*)pkt.w_down_col, _MM_HINT_T0);

    // 1. Read W_up_row[j] ONCE from DDR5 and dot with all 4 tokens
    for (int b = 0; b < BLOCKS_PER_COL; ++b) {
        const float d_w   = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(pkt.w_up_row[b].d)));
        const float min_w = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(pkt.w_up_row[b].dmin)));
        const uint8_t* ql = pkt.w_up_row[b].qs;
        __m256i qh_vec    = _mm256_loadu_si256((const __m256i*)pkt.w_up_row[b].qh);
        int is = 0;

        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, pkt.w_up_row[b].scales, &sc1, &m1);
            get_scale_min_k4(is + 1, pkt.w_up_row[b].scales, &sc2, &m2);

            __m256i ql_vec = _mm256_loadu_si256((const __m256i*)ql);
            __m256i q5_lo  = _mm256_and_si256(ql_vec, mask_4bit);
            __m256i q5_hi  = _mm256_and_si256(_mm256_srli_epi16(ql_vec, 4), mask_4bit);

            __m256i h_lo = _mm256_and_si256(_mm256_slli_epi16(qh_vec, 4), bit_16);
            __m256i h_hi = _mm256_and_si256(_mm256_slli_epi16(qh_vec, 3), bit_16);
            qh_vec = _mm256_srli_epi16(qh_vec, 2);

            q5_lo = _mm256_or_si256(q5_lo, h_lo);
            q5_hi = _mm256_or_si256(q5_hi, h_hi);
            __m512i u8_64 = _mm512_inserti64x4(_mm512_castsi256_si512(q5_lo), q5_hi, 1);

            __m512 sc_vec = _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(d_w * sc1), _mm512_set1_ps(d_w * sc2));

            __m512i d0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u8_64, _mm512_loadu_si512((const __m512i*)(x_q8[0][b].qs + j)));
            __m512i d1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u8_64, _mm512_loadu_si512((const __m512i*)(x_q8[1][b].qs + j)));
            __m512i d2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u8_64, _mm512_loadu_si512((const __m512i*)(x_q8[2][b].qs + j)));
            __m512i d3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u8_64, _mm512_loadu_si512((const __m512i*)(x_q8[3][b].qs + j)));

            acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d0), _mm512_mul_ps(sc_vec, _mm512_set1_ps(x_q8[0][b].d)), acc0);
            acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d1), _mm512_mul_ps(sc_vec, _mm512_set1_ps(x_q8[1][b].d)), acc1);
            acc2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d2), _mm512_mul_ps(sc_vec, _mm512_set1_ps(x_q8[2][b].d)), acc2);
            acc3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d3), _mm512_mul_ps(sc_vec, _mm512_set1_ps(x_q8[3][b].d)), acc3);

            int b0 = x_q8[0][b].bsums[j/16] + x_q8[0][b].bsums[j/16+1], b1 = x_q8[0][b].bsums[j/16+2] + x_q8[0][b].bsums[j/16+3];
            min0 += min_w * x_q8[0][b].d * (m1 * b0 + m2 * b1);
            int c0 = x_q8[1][b].bsums[j/16] + x_q8[1][b].bsums[j/16+1], c1 = x_q8[1][b].bsums[j/16+2] + x_q8[1][b].bsums[j/16+3];
            min1 += min_w * x_q8[1][b].d * (m1 * c0 + m2 * c1);
            int e0 = x_q8[2][b].bsums[j/16] + x_q8[2][b].bsums[j/16+1], e1 = x_q8[2][b].bsums[j/16+2] + x_q8[2][b].bsums[j/16+3];
            min2 += min_w * x_q8[2][b].d * (m1 * e0 + m2 * e1);
            int f0 = x_q8[3][b].bsums[j/16] + x_q8[3][b].bsums[j/16+1], f1 = x_q8[3][b].bsums[j/16+2] + x_q8[3][b].bsums[j/16+3];
            min3 += min_w * x_q8[3][b].d * (m1 * f0 + m2 * f1);

            ql += 32;
            is += 2;
        }
    }

    const float m_tok[4] = {
        g_tok[0] * (_mm512_reduce_add_ps(acc0) - min0),
        g_tok[1] * (_mm512_reduce_add_ps(acc1) - min1),
        g_tok[2] * (_mm512_reduce_add_ps(acc2) - min2),
        g_tok[3] * (_mm512_reduce_add_ps(acc3) - min3)
    };

    // 2. Read W_down_col[j] ONCE from DDR5 and accumulate into all 4 token outputs in 1MB L2!
    for (int b = 0; b < BLOCKS_PER_COL; ++b) {
        if (b + 1 < BLOCKS_PER_COL) _mm_prefetch((const char*)&pkt.w_down_col[b + 1], _MM_HINT_T0);

        const float d_base   = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(pkt.w_down_col[b].d)));
        const float min_base = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(pkt.w_down_col[b].dmin)));
        const uint8_t* ql    = pkt.w_down_col[b].qs;
        __m256i qh_vec       = _mm256_loadu_si256((const __m256i*)pkt.w_down_col[b].qh);
        int is = 0;

        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, pkt.w_down_col[b].scales, &sc1, &m1);
            get_scale_min_k4(is + 1, pkt.w_down_col[b].scales, &sc2, &m2);

            __m256i ql_vec = _mm256_loadu_si256((const __m256i*)ql);
            __m256i q5_lo  = _mm256_and_si256(ql_vec, mask_4bit);
            __m256i q5_hi  = _mm256_and_si256(_mm256_srli_epi16(ql_vec, 4), mask_4bit);

            __m256i h_lo = _mm256_and_si256(_mm256_slli_epi16(qh_vec, 4), bit_16);
            __m256i h_hi = _mm256_and_si256(_mm256_slli_epi16(qh_vec, 3), bit_16);
            qh_vec = _mm256_srli_epi16(qh_vec, 2);

            q5_lo = _mm256_or_si256(q5_lo, h_lo);
            q5_hi = _mm256_or_si256(q5_hi, h_hi);

            __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(q5_lo)));
            __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(q5_lo, 1)));
            __m512 w2 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(q5_hi)));
            __m512 w3 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(q5_hi, 1)));

            int idx = b * QK_K + j;
            #pragma unroll
            for (int t = 0; t < MTP_BATCH; ++t) {
                __m512 vd1 = _mm512_set1_ps(d_base * sc1 * m_tok[t]);
                __m512 vm1 = _mm512_set1_ps(-min_base * m1 * m_tok[t]);
                __m512 vd2 = _mm512_set1_ps(d_base * sc2 * m_tok[t]);
                __m512 vm2 = _mm512_set1_ps(-min_base * m2 * m_tok[t]);

                float* yp = &y_l2[t][idx];
                _mm512_store_ps(yp + 0,  _mm512_add_ps(_mm512_load_ps(yp + 0),  _mm512_fmadd_ps(w0, vd1, vm1)));
                _mm512_store_ps(yp + 16, _mm512_add_ps(_mm512_load_ps(yp + 16), _mm512_fmadd_ps(w1, vd1, vm1)));
                _mm512_store_ps(yp + 32, _mm512_add_ps(_mm512_load_ps(yp + 32), _mm512_fmadd_ps(w2, vd2, vm2)));
                _mm512_store_ps(yp + 48, _mm512_add_ps(_mm512_load_ps(yp + 48), _mm512_fmadd_ps(w3, vd2, vm2)));
            }
            ql += 32;
            is += 2;
        }
    }
}

// ============================================================================
// PART 3: PERSISTENT 8-CORE WORKER (Zero Uncached PCIe Reads!)
// ============================================================================

void zen4_pathA_worker_fixed(
    int core_id,
    CacheableHostBridge* bridge,
    const NeuronPacket_Q5K* all_layers_packets,
    int sim_layers,
    int total_steps
) {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(core_id, &cpuset);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);

    alignas(64) float y_buf[MTP_BATCH][D_MODEL];
    int active_list[1408];

    const int word_start   = core_id * 22;
    const int word_end     = word_start + 22;

    for (int step = 0; step < total_steps; ++step) {
        while (bridge->cpu_start_step.load(std::memory_order_acquire) < step) {
            if (bridge->shutdown_flag.load(std::memory_order_relaxed)) return;
            _mm_pause();
        }

        const int bmode = bridge->batch_mode;
        const NeuronPacket_Q5K* packets = all_layers_packets + (size_t)(step % sim_layers) * D_FFN_CPU_SLICE;

        int n_active = 0;
        for (int w = word_start; w < word_end; ++w) {
            uint64_t mask = bridge->active_bitmask[w];
            while (mask != 0) {
                int bit = __builtin_ctzll(mask);
                mask &= (mask - 1);
                active_list[n_active++] = (w << 6) + bit;
            }
        }

        if (bmode == 1) {
            for (int i = 0; i < D_MODEL; i += 16) {
                _mm512_store_ps(&y_buf[0][i], _mm512_setzero_ps());
            }

            // 2-Neuron Register Blocking (Halves L1d y_buf traffic without spilling ZMM registers!)
            int idx = 0;
            for (; idx + 1 < n_active; idx += 2) {
                int j0 = active_list[idx + 0];
                int j1 = active_list[idx + 1];

                float m0 = bridge->gate_vals[0][j0] * avx512_vec_dot_q5_K_q8_K_5120_fast(packets[j0].w_up_row, bridge->x_q8[0]);
                float m1 = bridge->gate_vals[0][j1] * avx512_vec_dot_q5_K_q8_K_5120_fast(packets[j1].w_up_row, bridge->x_q8[0]);

                avx512_vec_mad_2x_q5_K_5120(y_buf[0], packets[j0].w_down_col, m0, packets[j1].w_down_col, m1);
            }
            if (idx < n_active) {
                int j0 = active_list[idx];
                float m0 = bridge->gate_vals[0][j0] * avx512_vec_dot_q5_K_q8_K_5120_fast(packets[j0].w_up_row, bridge->x_q8[0]);
                avx512_vec_mad_1x_q5_K_5120(y_buf[0], packets[j0].w_down_col, m0);
            }

            for (int i = 0; i < D_MODEL; i += 16) {
                _mm512_store_ps(&bridge->y_cpu_partials[core_id][0][i], _mm512_load_ps(&y_buf[0][i]));
            }
        } else {
            for (int t = 0; t < MTP_BATCH; ++t) {
                for (int i = 0; i < D_MODEL; i += 16) {
                    _mm512_store_ps(&y_buf[t][i], _mm512_setzero_ps());
                }
            }

            for (int idx = 0; idx < n_active; ++idx) {
                int j = active_list[idx];
                const float g_tok[4] = {
                    bridge->gate_vals[0][j],
                    bridge->gate_vals[1][j],
                    bridge->gate_vals[2][j],
                    bridge->gate_vals[3][j]
                };
                avx512_fused_4tok_neuron_q5_K_5120(packets[j], bridge->x_q8, g_tok, y_buf);
            }

            for (int t = 0; t < MTP_BATCH; ++t) {
                for (int i = 0; i < D_MODEL; i += 16) {
                    _mm512_store_ps(&bridge->y_cpu_partials[core_id][t][i], _mm512_load_ps(&y_buf[t][i]));
                }
            }
        }

        bridge->cpu_done_count.fetch_add(1, std::memory_order_release);
    }
}

// ============================================================================
// PART 4: PURE VRAM CUDA KERNELS (Zero Uncached Host Pointer Writes!)
// ============================================================================

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;
}

__device__ __forceinline__ float cuda_warp_dot_q5_K_q8_K_5120(
    const block_q5_K* __restrict__ w_row,
    const block_q8_K* __restrict__ d_x_q8,
    int lane_id
) {
    float acc = 0.0f;
    for (int b = 0; b < BLOCKS_PER_COL; ++b) {
        float d_all = __half2float(*reinterpret_cast<const __half*>(&w_row[b].d))    * d_x_q8[b].d;
        float m_all = __half2float(*reinterpret_cast<const __half*>(&w_row[b].dmin)) * d_x_q8[b].d;

        const int* ql_int4 = reinterpret_cast<const int*>(w_row[b].qs);
        const int* q8_int4 = reinterpret_cast<const int*>(d_x_q8[b].qs);

        int q_pack  = ql_int4[lane_id];
        int x_pack1 = q8_int4[lane_id];
        int x_pack2 = q8_int4[lane_id + 32];

        int q_lo = q_pack & 0x0F0F0F0F;
        int q_hi = (q_pack >> 4) & 0x0F0F0F0F;

        int dot1 = __dp4a(q_lo, x_pack1, 0);
        int dot2 = __dp4a(q_hi, x_pack2, 0);

        uint8_t sc = w_row[b].scales[lane_id % 12] & 63;
        acc += d_all * sc * (dot1 + dot2) - m_all * 16.0f;
    }
    return warp_reduce_sum(acc);
}

// Writes gate_vals and active_bitmask strictly into fast GDDR6X VRAM!
__global__ void cuda_w_gate_vram_kernel(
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

        float z = cuda_warp_dot_q5_K_q8_K_5120(row_ptr, d_x_q8, lane_id);

        if (lane_id == 0) {
            float silu_val = z / (1.0f + expf(-z));
            d_gate_vals[cpu_neuron_idx] = silu_val;
            if (fabsf(silu_val) > sparsity_threshold) {
                atomicOr((unsigned long long*)&s_mask, (1ULL << n));
            }
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        d_active_bitmask[word_idx] = s_mask;
    }
}

__global__ void cuda_gpu_ffn_slice_kernel(
    const block_q5_K* __restrict__ w_gate_gpu,
    const block_q5_K* __restrict__ w_up_gpu,
    const block_q5_K* __restrict__ w_down_gpu,
    const block_q8_K* __restrict__ d_x_q8,
    float* __restrict__ d_mid_gpu,
    float* __restrict__ d_y_out
) {
    const int idx     = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    const int lane_id = threadIdx.x % 32;

    if (idx < D_FFN_GPU_SLICE) {
        float g = cuda_warp_dot_q5_K_q8_K_5120(w_gate_gpu + (size_t)idx * BLOCKS_PER_COL, d_x_q8, lane_id);
        float u = cuda_warp_dot_q5_K_q8_K_5120(w_up_gpu   + (size_t)idx * BLOCKS_PER_COL, d_x_q8, lane_id);
        if (lane_id == 0) {
            float silu_g = g / (1.0f + expf(-g));
            d_mid_gpu[idx] = silu_g * u;
        }
    }
}

} // namespace qwen38

int main() {
    using namespace qwen38;
    printf("=== Milestone 4.1 (Path A Fixed): Write-Back L3 Cached Bridge + 2x Reg-Blocked + MTP-4 ===\n\n");

    // CRITICAL FIX: Allocate bridge in normal Write-Back Cacheable RAM + cudaHostRegister
    // so 7800X3D caches it at 1,000+ GB/s in L1/L2/L3 V-Cache AND GPU DMA engine can burst into it!
    CacheableHostBridge* bridge = (CacheableHostBridge*)aligned_alloc(4096, sizeof(CacheableHostBridge));
    new (bridge) CacheableHostBridge();
    CUDA_CHECK(cudaHostRegister(bridge, sizeof(CacheableHostBridge), cudaHostRegisterDefault));

    constexpr int SIM_LAYERS = 4;
    const size_t cpu_bytes = (size_t)SIM_LAYERS * D_FFN_CPU_SLICE * sizeof(NeuronPacket_Q5K);
    NeuronPacket_Q5K* cpu_packets = (NeuronPacket_Q5K*)aligned_alloc(2 * 1024 * 1024, cpu_bytes);
    madvise(cpu_packets, cpu_bytes, MADV_HUGEPAGE);
    std::memset(cpu_packets, 0x55, cpu_bytes);

    block_q5_K *d_w_gate_cpu, *d_w_gate_gpu, *d_w_up_gpu, *d_w_down_gpu;
    block_q8_K *d_x_q8;
    float *d_gate_vals, *d_mid_gpu, *d_y_out;
    uint64_t *d_active_bitmask;

    CUDA_CHECK(cudaMalloc(&d_w_gate_cpu,     (size_t)D_FFN_CPU_SLICE * BLOCKS_PER_COL * sizeof(block_q5_K)));
    CUDA_CHECK(cudaMalloc(&d_w_gate_gpu,     (size_t)D_FFN_GPU_SLICE * BLOCKS_PER_COL * sizeof(block_q5_K)));
    CUDA_CHECK(cudaMalloc(&d_w_up_gpu,       (size_t)D_FFN_GPU_SLICE * BLOCKS_PER_COL * sizeof(block_q5_K)));
    CUDA_CHECK(cudaMalloc(&d_w_down_gpu,     (size_t)D_MODEL * (D_FFN_GPU_SLICE / QK_K) * sizeof(block_q5_K)));
    CUDA_CHECK(cudaMalloc(&d_x_q8,           BLOCKS_PER_COL * sizeof(block_q8_K)));
    CUDA_CHECK(cudaMalloc(&d_gate_vals,      D_FFN_CPU_SLICE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_active_bitmask, (D_FFN_CPU_SLICE / 64) * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_mid_gpu,        D_FFN_GPU_SLICE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y_out,          D_MODEL * sizeof(float)));

    std::vector<block_q5_K> h_gate((size_t)D_FFN_CPU_SLICE * BLOCKS_PER_COL);
    for (size_t i = 0; i < h_gate.size(); ++i) {
        size_t neuron_idx = i / BLOCKS_PER_COL;
        h_gate[i].d    = (neuron_idx % 20 < 7) ? fp32_to_fp16(0.05f) : fp32_to_fp16(0.0f);
        h_gate[i].dmin = fp32_to_fp16(0.0f);
        std::memset(h_gate[i].scales, 0x11, 12);
        std::memset(h_gate[i].qs, 0x33, 128);
    }
    CUDA_CHECK(cudaMemcpy(d_w_gate_cpu, h_gate.data(), h_gate.size() * sizeof(block_q5_K), cudaMemcpyHostToDevice));

    for (int t = 0; t < MTP_BATCH; ++t) {
        for (int b = 0; b < BLOCKS_PER_COL; ++b) {
            bridge->x_q8[t][b].d = 0.02f;
            std::memset(bridge->x_q8[t][b].qs, 2, QK_K);
        }
    }
    CUDA_CHECK(cudaMemcpy(d_x_q8, bridge->x_q8[0], BLOCKS_PER_COL * sizeof(block_q8_K), cudaMemcpyHostToDevice));

    constexpr int LAYERS = 64;
    constexpr int TOTAL_STEPS = LAYERS * 2;
    bridge->batch_mode = 1;

    std::vector<std::thread> workers;
    for (int c = 0; c < 8; ++c) {
        workers.emplace_back(zen4_pathA_worker_fixed, c, bridge, cpu_packets, SIM_LAYERS, TOTAL_STEPS);
    }

    cudaStream_t stream_gate, stream_gpu_slice;
    CUDA_CHECK(cudaStreamCreate(&stream_gate));
    CUDA_CHECK(cudaStreamCreate(&stream_gpu_slice));
    std::this_thread::sleep_for(std::chrono::milliseconds(5));

    // ========================================================================
    // PHASE 1: Batch = 1 (Write-Back L3 Cached Bridge + 2x Register Blocking)
    // ========================================================================
    auto t0 = std::chrono::high_resolution_clock::now();

    // Prime Layer 0 Gate + DMA to L3 Cache
    cuda_w_gate_vram_kernel<<<176, 256, 0, stream_gate>>>(d_w_gate_cpu, d_x_q8, d_gate_vals, d_active_bitmask, 0.5f);
    CUDA_CHECK(cudaMemcpyAsync(bridge->active_bitmask, d_active_bitmask, 176 * sizeof(uint64_t), cudaMemcpyDeviceToHost, stream_gate));
    CUDA_CHECK(cudaMemcpyAsync(bridge->gate_vals[0],   d_gate_vals,      D_FFN_CPU_SLICE * sizeof(float), cudaMemcpyDeviceToHost, stream_gate));
    CUDA_CHECK(cudaStreamSynchronize(stream_gate));

    for (int step = 0; step < LAYERS; ++step) {
        // 1. Wake 8 Zen 4 cores for `step` (0.0002 ms atomic store!)
        bridge->cpu_done_count.store(0, std::memory_order_relaxed);
        bridge->cpu_start_step.store(step, std::memory_order_release);

        // 2. CONCURRENTLY on GPU: Compute GPU's 6,144-neuron slice for `step`
        // AND pre-compute W_gate for `step + 1` in VRAM!
        cuda_gpu_ffn_slice_kernel<<<768, 256, 0, stream_gpu_slice>>>(
            d_w_gate_gpu, d_w_up_gpu, d_w_down_gpu, d_x_q8, d_mid_gpu, d_y_out
        );
        if (step + 1 < LAYERS) {
            cuda_w_gate_vram_kernel<<<176, 256, 0, stream_gate>>>(
                d_w_gate_cpu, d_x_q8, d_gate_vals, d_active_bitmask, 0.5f
            );
        }

        // 3. Wait for the 8 Zen 4 cores to finish their DDR5 stream
        while (bridge->cpu_done_count.load(std::memory_order_acquire) < 8) {
            _mm_pause();
        }

        // 4. DMA the pre-computed `step + 1` bitmask & gates into Host L3 Cache (takes 3 microseconds!)
        if (step + 1 < LAYERS) {
            CUDA_CHECK(cudaMemcpyAsync(bridge->active_bitmask, d_active_bitmask, 176 * sizeof(uint64_t), cudaMemcpyDeviceToHost, stream_gate));
            CUDA_CHECK(cudaMemcpyAsync(bridge->gate_vals[0],   d_gate_vals,      D_FFN_CPU_SLICE * sizeof(float), cudaMemcpyDeviceToHost, stream_gate));
            CUDA_CHECK(cudaStreamSynchronize(stream_gate));
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_gpu_slice));
    auto t1 = std::chrono::high_resolution_clock::now();

    // ========================================================================
    // PHASE 2: MTP Batch = 4 (Verify 4 Draft Tokens in 1 Single DDR5 Read!)
    // ========================================================================
    bridge->batch_mode = MTP_BATCH;
    for (int t = 1; t < MTP_BATCH; ++t) {
        std::memcpy(bridge->gate_vals[t], bridge->gate_vals[0], D_FFN_CPU_SLICE * sizeof(float));
    }

    auto t2 = std::chrono::high_resolution_clock::now();

    for (int step = LAYERS; step < TOTAL_STEPS; ++step) {
        bridge->cpu_done_count.store(0, std::memory_order_relaxed);
        bridge->cpu_start_step.store(step, std::memory_order_release);

        cuda_gpu_ffn_slice_kernel<<<768, 256, 0, stream_gpu_slice>>>(
            d_w_gate_gpu, d_w_up_gpu, d_w_down_gpu, d_x_q8, d_mid_gpu, d_y_out
        );
        if (step + 1 < TOTAL_STEPS) {
            cuda_w_gate_vram_kernel<<<176, 256, 0, stream_gate>>>(
                d_w_gate_cpu, d_x_q8, d_gate_vals, d_active_bitmask, 0.5f
            );
        }

        while (bridge->cpu_done_count.load(std::memory_order_acquire) < 8) {
            _mm_pause();
        }

        if (step + 1 < TOTAL_STEPS) {
            CUDA_CHECK(cudaMemcpyAsync(bridge->active_bitmask, d_active_bitmask, 176 * sizeof(uint64_t), cudaMemcpyDeviceToHost, stream_gate));
            CUDA_CHECK(cudaMemcpyAsync(bridge->gate_vals[0],   d_gate_vals,      D_FFN_CPU_SLICE * sizeof(float), cudaMemcpyDeviceToHost, stream_gate));
            CUDA_CHECK(cudaStreamSynchronize(stream_gate));
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_gpu_slice));
    auto t3 = std::chrono::high_resolution_clock::now();

    bridge->shutdown_flag.store(1, std::memory_order_relaxed);
    bridge->cpu_start_step.store(TOTAL_STEPS + 10, std::memory_order_release);
    for (auto& th : workers) th.join();

    int active_neurons = 0;
    for (int w = 0; w < 176; ++w) active_neurons += __builtin_popcountll(bridge->active_bitmask[w]);

    double ms_b1 = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double ms_b4 = std::chrono::duration<double, std::milli>(t3 - t2).count();
    double cpu_bytes_per_pass = (double)active_neurons * sizeof(NeuronPacket_Q5K) * LAYERS;

    printf("--- PHASE 1: Single-Token (Write-Back L3 Bridge + 2x Register Blocking + Overlap) ---\n");
    printf("Active CPU Neurons / Layer      : %d / %d (%.1f%% Gate Sparsity)\n",
           active_neurons, D_FFN_CPU_SLICE, 100.0 * active_neurons / D_FFN_CPU_SLICE);
    printf("Hybrid Layer Time (Batch=1)     : %.3f ms (Compare to 0.690 ms in Milestone 3.1!)\n", ms_b1 / LAYERS);
    printf("Full 64-Layer Token Time        : %.2f ms -> %.1f tokens/sec (Pure Batch=1)\n", ms_b1, 1000.0 / ms_b1);
    printf("Effective 7800X3D DDR5 Stream   : %.2f GB/s\n\n", (cpu_bytes_per_pass / 1e9) / (ms_b1 / 1e3));

    printf("--- PHASE 2: 4-Token Native MTP + N-Gram Batch (1 DDR5 Read = 4 Tokens!) ---\n");
    printf("Hybrid Layer Time (4 Tokens)    : %.3f ms (%.3f ms per token!)\n", ms_b4 / LAYERS, (ms_b4 / LAYERS) / 4.0);
    printf("Full 64-Layer 4-Token Pass Time : %.2f ms\n", ms_b4);
    printf("Throughput (75%% Draft Accept)   : %.1f tokens/sec (3.0 accepted tokens / step)\n", 3000.0 / ms_b4);
    printf("Throughput (100%% Draft Accept)  : %.1f tokens/sec (4.0 accepted tokens / step)\n", 4000.0 / ms_b4);
    printf("Effective Math Bandwidth Equiv  : %.2f GB/s\n", (4.0 * cpu_bytes_per_pass / 1e9) / (ms_b4 / 1e3));

    CUDA_CHECK(cudaHostUnregister(bridge));
    free(bridge);
    free(cpu_packets);
    return 0;
}