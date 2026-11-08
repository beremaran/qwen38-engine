#include "../../qwen38_common.hpp"
#include "../../include/zen4_kernels.hpp"

// The cold FFN slice's actual numeric work: for each active neuron, dot the
// quantized activation against its gate-up row, scale by the gate value, and
// accumulate its down-projection column into y_l1_out. Pure compute, no
// threading or synchronization; src/cpu/zen4_threadpool.cpp owns that.

namespace qwen38 {

void zen4_compute_cpu_ffn_slice(
    const NeuronPacket_Q5K* __restrict__ packets,
    const block_q8_K* __restrict__ x_q8,
    const float* __restrict__ gate_vals,
    const int* __restrict__ active_list,
    int n_active,
    float* __restrict__ y_l1_out
) {
    for (int i = 0; i < D_MODEL; i += 16) {
        _mm512_store_ps(&y_l1_out[i], _mm512_setzero_ps());
    }

    int idx = 0;
    for (; idx + 1 < n_active; idx += 2) {
        int j0 = active_list[idx + 0];
        int j1 = active_list[idx + 1];
        float m0 = gate_vals[j0] * avx512_vec_dot_q5_K_q8_K_5120_fast(packets[j0].w_up_row, x_q8);
        float m1 = gate_vals[j1] * avx512_vec_dot_q5_K_q8_K_5120_fast(packets[j1].w_up_row, x_q8);
        avx512_vec_mad_2x_q5_K_5120(y_l1_out, packets[j0].w_down_col, m0, packets[j1].w_down_col, m1);
    }
    if (idx < n_active) {
        int j0 = active_list[idx];
        float m0 = gate_vals[j0] * avx512_vec_dot_q5_K_q8_K_5120_fast(packets[j0].w_up_row, x_q8);
        avx512_vec_mad_1x_q5_K_5120(y_l1_out, packets[j0].w_down_col, m0);
    }
}

// One DDR5 read of a neuron's up/down rows, dotted against all N_SPEC_DRAFT
// candidates' Q8_K activations before moving to the next neuron: the actual
// mechanism behind "1 DDR5 read = N tokens". Ported from the proven
// (synthetic-data) milestone4_pathA_bench.cu benchmark kernel
// avx512_fused_4tok_neuron_q5_K_5120, generalized from its hardcoded
// MTP_BATCH=4 to this project's N_SPEC_DRAFT=3.
static inline void avx512_fused_nspec_neuron_q5_K_5120(
    const NeuronPacket_Q5K& pkt,
    const block_q8_K x_q8[N_SPEC_DRAFT][BLOCKS_PER_COL],
    const float g_tok[N_SPEC_DRAFT],
    float y_l2[N_SPEC_DRAFT][D_MODEL]
) {
    __m512 acc[N_SPEC_DRAFT];
    float  min_corr[N_SPEC_DRAFT] = {0.0f};
    for (int t = 0; t < N_SPEC_DRAFT; ++t) acc[t] = _mm512_setzero_ps();

    const __m256i mask_4bit = _mm256_set1_epi8(0x0F);
    const __m256i bit_16    = _mm256_set1_epi8(0x10);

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
            __m256i q5_lo  = _mm256_or_si256(_mm256_and_si256(ql_vec, mask_4bit), _mm256_and_si256(_mm256_slli_epi16(qh_vec, 4), bit_16));
            __m256i q5_hi  = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql_vec, 4), mask_4bit), _mm256_and_si256(_mm256_slli_epi16(qh_vec, 3), bit_16));
            qh_vec = _mm256_srli_epi16(qh_vec, 2);
            __m512i u8_64 = _mm512_inserti64x4(_mm512_castsi256_si512(q5_lo), q5_hi, 1);

            __m512 sc_vec = _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(d_w * sc1), _mm512_set1_ps(d_w * sc2));

            for (int t = 0; t < N_SPEC_DRAFT; ++t) {
                __m512i dt = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u8_64, _mm512_loadu_si512((const __m512i*)(x_q8[t][b].qs + j)));
                acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dt), _mm512_mul_ps(sc_vec, _mm512_set1_ps(x_q8[t][b].d)), acc[t]);
                int bs0 = x_q8[t][b].bsums[j / 16] + x_q8[t][b].bsums[j / 16 + 1];
                int bs1 = x_q8[t][b].bsums[j / 16 + 2] + x_q8[t][b].bsums[j / 16 + 3];
                min_corr[t] += min_w * x_q8[t][b].d * (m1 * bs0 + m2 * bs1);
            }
            ql += 32;
            is += 2;
        }
    }

    float m_tok[N_SPEC_DRAFT];
    for (int t = 0; t < N_SPEC_DRAFT; ++t) {
        m_tok[t] = g_tok[t] * (_mm512_reduce_add_ps(acc[t]) - min_corr[t]);
    }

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
            __m256i q5_lo  = _mm256_or_si256(_mm256_and_si256(ql_vec, mask_4bit), _mm256_and_si256(_mm256_slli_epi16(qh_vec, 4), bit_16));
            __m256i q5_hi  = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql_vec, 4), mask_4bit), _mm256_and_si256(_mm256_slli_epi16(qh_vec, 3), bit_16));
            qh_vec = _mm256_srli_epi16(qh_vec, 2);

            __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(q5_lo)));
            __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(q5_lo, 1)));
            __m512 w2 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(q5_hi)));
            __m512 w3 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(q5_hi, 1)));

            int idx = b * QK_K + j;
            for (int t = 0; t < N_SPEC_DRAFT; ++t) {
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

void zen4_compute_cpu_ffn_slice_batch(
    const NeuronPacket_Q5K* __restrict__ packets,
    const block_q8_K x_q8[N_SPEC_DRAFT][BLOCKS_PER_COL],
    const float gate_vals[N_SPEC_DRAFT][D_FFN_CPU_SLICE],
    const int* __restrict__ active_list,
    int n_active,
    float y_l1_out[N_SPEC_DRAFT][D_MODEL]
) {
    for (int t = 0; t < N_SPEC_DRAFT; ++t) {
        for (int i = 0; i < D_MODEL; i += 16) {
            _mm512_store_ps(&y_l1_out[t][i], _mm512_setzero_ps());
        }
    }
    for (int idx = 0; idx < n_active; ++idx) {
        int j = active_list[idx];
        float g_tok[N_SPEC_DRAFT];
        for (int t = 0; t < N_SPEC_DRAFT; ++t) g_tok[t] = gate_vals[t][j];
        avx512_fused_nspec_neuron_q5_K_5120(packets[j], x_q8, g_tok, y_l1_out);
    }
}

} // namespace qwen38
