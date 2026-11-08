#include "qwen38_common.hpp"
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <vector>
#include <algorithm>
#include <omp.h>

namespace qwen38 {

// 1. Quantize FP32 activation vector x[5120] -> 20 blocks of block_q8_K (stays in L1d cache!)
void quantize_row_q8_K_5120(const float* __restrict__ x, block_q8_K* __restrict__ y) {
    for (int b = 0; b < BLOCKS_PER_COL; ++b) {
        const float* xb = x + b * QK_K;
        float max_abs = 0.f;
        for (int i = 0; i < QK_K; ++i) max_abs = std::max(max_abs, std::abs(xb[i]));

        if (max_abs == 0.f) {
            y[b].d = 0.f;
            std::memset(y[b].qs, 0, sizeof(y[b].qs));
            std::memset(y[b].bsums, 0, sizeof(y[b].bsums));
            continue;
        }
        const float iscale = 127.f / max_abs;
        y[b].d = max_abs / 127.f;

        for (int j = 0; j < 16; ++j) {
            int sum = 0;
            for (int i = 0; i < 16; ++i) {
                int v = (int)std::round(xb[16 * j + i] * iscale);
                v = std::clamp(v, -127, 127);
                y[b].qs[16 * j + i] = (int8_t)v;
                sum += v;
            }
            y[b].bsums[j] = (int16_t)sum;
        }
    }
}

// 2. Zen 4 AVX-512 VNNI Dot Product: u_j = dot(W_up_row[j], x_q8) across 5,120 elements (20 blocks)
inline float avx512_vec_dot_q5_K_q8_K_5120(
    const block_q5_K* __restrict__ w_up,
    const block_q8_K* __restrict__ x_q8
) {
    __m512 acc_f32 = _mm512_setzero_ps();
    const __m256i mask_4bit = _mm256_set1_epi8(0x0F);
    const __m256i bit_16    = _mm256_set1_epi8(0x10);

    for (int b = 0; b < BLOCKS_PER_COL; ++b) {
        const float d_w   = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(w_up[b].d)));
        const float min_w = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(w_up[b].dmin)));
        const float d_all = d_w * x_q8[b].d;
        const float m_all = min_w * x_q8[b].d;

        const uint8_t* ql = w_up[b].qs;
        const uint8_t* qh = w_up[b].qh;
        const int8_t*  q8 = x_q8[b].qs;

        __m256i qh_vec = _mm256_loadu_si256((const __m256i*)qh);
        int is = 0;

        float block_sum = 0.f;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, w_up[b].scales, &sc1, &m1);
            get_scale_min_k4(is + 1, w_up[b].scales, &sc2, &m2);

            // Unpack 64 5-bit unsigned weights into two 32-byte __m256i registers
            __m256i ql_vec = _mm256_loadu_si256((const __m256i*)ql);
            __m256i q5_lo  = _mm256_and_si256(ql_vec, mask_4bit);
            __m256i q5_hi  = _mm256_and_si256(_mm256_srli_epi16(ql_vec, 4), mask_4bit);

            // Extract 5th bit from qh_vec
            __m256i h_lo = _mm256_and_si256(_mm256_slli_epi16(qh_vec, 4), bit_16);
            __m256i h_hi = _mm256_and_si256(_mm256_slli_epi16(qh_vec, 3), bit_16);
            qh_vec = _mm256_srli_epi16(qh_vec, 2);

            q5_lo = _mm256_or_si256(q5_lo, h_lo);
            q5_hi = _mm256_or_si256(q5_hi, h_hi);

            // Combine into 512-bit register and run hardware AVX512_VNNI dpbusd!
            __m512i u8_64 = _mm512_inserti64x4(_mm512_castsi256_si512(q5_lo), q5_hi, 1);
            __m512i s8_64 = _mm512_loadu_si512((const __m512i*)(q8 + j));
            __m512i dot32 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u8_64, s8_64);

            int sum1 = _mm512_reduce_add_epi32(_mm512_maskz_mov_epi32(0x00FF, dot32));
            int sum2 = _mm512_reduce_add_epi32(_mm512_maskz_mov_epi32(0xFF00, dot32));

            int bsum1 = x_q8[b].bsums[j / 16]     + x_q8[b].bsums[j / 16 + 1];
            int bsum2 = x_q8[b].bsums[j / 16 + 2] + x_q8[b].bsums[j / 16 + 3];

            block_sum += d_all * (sc1 * sum1 + sc2 * sum2) - m_all * (m1 * bsum1 + m2 * bsum2);
            ql += 32;
            is += 2;
        }
        acc_f32 = _mm512_add_ps(acc_f32, _mm512_set1_ps(block_sum / 16.0f));
    }
    return _mm512_reduce_add_ps(acc_f32);
}

// 3. Zen 4 AVX-512 Column-Major Accumulator: y[0..5119] += m_j * W_down_col[j] (in 32KB L1d!)
inline void avx512_vec_mad_q5_K_5120(
    float* __restrict__ y_l1,
    const block_q5_K* __restrict__ col,
    const float m_j
) {
    const __m256i mask_4bit = _mm256_set1_epi8(0x0F);
    const __m256i bit_16    = _mm256_set1_epi8(0x10);

    for (int b = 0; b < BLOCKS_PER_COL; ++b) {
        if (b + 1 < BLOCKS_PER_COL) {
            _mm_prefetch((const char*)&col[b + 1], _MM_HINT_T0);
        }

        const float d_w   = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(col[b].d)))    * m_j;
        const float min_w = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(col[b].dmin))) * m_j;

        const uint8_t* ql = col[b].qs;
        __m256i qh_vec    = _mm256_loadu_si256((const __m256i*)col[b].qh);
        float* y_ptr      = y_l1 + b * QK_K;
        int is = 0;

        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, col[b].scales, &sc1, &m1);
            get_scale_min_k4(is + 1, col[b].scales, &sc2, &m2);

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

            _mm512_store_ps(y_ptr + 0,  _mm512_add_ps(_mm512_load_ps(y_ptr + 0),  _mm512_fmadd_ps(w0, v_d1, v_min1)));
            _mm512_store_ps(y_ptr + 16, _mm512_add_ps(_mm512_load_ps(y_ptr + 16), _mm512_fmadd_ps(w1, v_d1, v_min1)));
            _mm512_store_ps(y_ptr + 32, _mm512_add_ps(_mm512_load_ps(y_ptr + 32), _mm512_fmadd_ps(w2, v_d2, v_min2)));
            _mm512_store_ps(y_ptr + 48, _mm512_add_ps(_mm512_load_ps(y_ptr + 48), _mm512_fmadd_ps(w3, v_d2, v_min2)));

            ql    += 32;
            y_ptr += 64;
            is    += 2;
        }
    }
}

// 4. Full 8-Core Fused Layer Execution (11,264 CPU Neurons)
void execute_cpu_ffn_slice(
    const NeuronPacket_Q5K* __restrict__ packets,
    const uint64_t* __restrict__ active_bitmask,
    const float* __restrict__ gate_vals,
    const block_q8_K* __restrict__ x_q8,
    float* __restrict__ y_partials_8x5120
) {
    #pragma omp parallel num_threads(8)
    {
        const int core_id = omp_get_thread_num();
        float* y_l1 = y_partials_8x5120 + core_id * D_MODEL;

        for (int i = 0; i < D_MODEL; i += 16) {
            _mm512_store_ps(&y_l1[i], _mm512_setzero_ps());
        }

        const int word_start = core_id * 22;
        const int word_end   = word_start + 22;

        for (int w = word_start; w < word_end; ++w) {
            uint64_t mask = active_bitmask[w];
            while (mask != 0) {
                int bit = __builtin_ctzll(mask);
                mask &= (mask - 1);
                int j = (w << 6) + bit;

                _mm_prefetch((const char*)packets[j].w_down_col, _MM_HINT_T0);

                float u_j = avx512_vec_dot_q5_K_q8_K_5120(packets[j].w_up_row, x_q8);
                float m_j = gate_vals[j] * u_j;

                avx512_vec_mad_q5_K_5120(y_l1, packets[j].w_down_col, m_j);
            }
        }
    }
}

} // namespace qwen38

int main() {
    using namespace qwen38;
    printf("=== Qwen 3.8 27B Bespoke Zen 4 AVX-512 Fused Sparse FFN Benchmark ===\n");

    constexpr int SIM_LAYERS = 4;
    const size_t total_packets = (size_t)SIM_LAYERS * D_FFN_CPU_SLICE;
    const size_t total_bytes   = total_packets * sizeof(NeuronPacket_Q5K);

    NeuronPacket_Q5K* packets = (NeuronPacket_Q5K*)aligned_alloc(64, total_bytes);
    std::memset(packets, 0x55, total_bytes);

    alignas(64) float x_fp32[D_MODEL];
    alignas(64) block_q8_K x_q8[BLOCKS_PER_COL];
    alignas(64) float gate_vals[D_FFN_CPU_SLICE];
    alignas(64) uint64_t active_bitmask[176];
    alignas(64) float y_partials[8 * D_MODEL];

    for (int i = 0; i < D_MODEL; ++i) x_fp32[i] = 0.01f * (i % 17);
    quantize_row_q8_K_5120(x_fp32, x_q8);

    int active_count = 0;
    for (int w = 0; w < 176; ++w) {
        uint64_t m = 0;
        for (int b = 0; b < 64; ++b) {
            if (((w * 64 + b) % 20) < 7) {
                m |= (1ULL << b);
                active_count++;
            }
            gate_vals[w * 64 + b] = 0.5f;
        }
        active_bitmask[w] = m;
    }

    execute_cpu_ffn_slice(packets, active_bitmask, gate_vals, x_q8, y_partials);

    constexpr int ITERS = 64;
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int layer = 0; layer < ITERS; ++layer) {
        const NeuronPacket_Q5K* layer_pkts = packets + (size_t)(layer % SIM_LAYERS) * D_FFN_CPU_SLICE;
        execute_cpu_ffn_slice(layer_pkts, active_bitmask, gate_vals, x_q8, y_partials);
    }
    auto t1 = std::chrono::high_resolution_clock::now();

    double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double ms_per_layer = total_ms / ITERS;
    double bytes_read_per_layer = (double)active_count * sizeof(NeuronPacket_Q5K);
    double achieved_bw_gbs = (bytes_read_per_layer * ITERS / 1e9) / (total_ms / 1e3);

    printf("Active CPU Neurons / Layer : %d / %d (35.0%% Gate Sparsity)\n", active_count, D_FFN_CPU_SLICE);
    printf("DDR5 Read / Layer          : %.2f MB (Down from 79.30 MB dense!)\n", bytes_read_per_layer / (1024.0 * 1024.0));
    printf("Time per Layer (7800X3D)   : %.3f ms\n", ms_per_layer);
    printf("Total 64-Layer Token Time  : %.2f ms (%.1f tok/s at Batch=1, ~%.1f tok/s with 3-tok MTP!)\n",
           total_ms, 1000.0 / total_ms, 3000.0 / total_ms);
    printf("Sustained DDR5 Bandwidth   : %.2f GB/s\n", achieved_bw_gbs);

    free(packets);
    return 0;
}