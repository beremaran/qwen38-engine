#pragma once
#include "qwen38_common.hpp"

// Zen 4 AVX-512 Q4_K x Q8_K kernels, shared by the CPU engine worker
// (src/cpu/zen4_fused_ffn.cpp) and the offline repack verification tools
// (tools/repack_and_verify_layer0.cpp). Header-only so both link without
// needing a shared static library for a handful of hot inline functions.

namespace qwen38 {

// Unpacks one 64-weight chunk to unsigned bytes: lo gets weights 0..31, hi gets 32..63.
// ql is the chunk's 32 qs bytes. When qh is non-null (Q5_K), bits (2*c) and (2*c+1) add 16.
inline void unpack_64(const __m256i ql, __m256i& lo, __m256i& hi, const uint8_t* qh = nullptr, int chunk = 0) {
  const __m256i mask_4bit = _mm256_set1_epi8(0x0F);
  lo = _mm256_and_si256(ql, mask_4bit);
  hi = _mm256_and_si256(_mm256_srli_epi16(ql, 4), mask_4bit);
  if (qh) {
    const __m256i vqh = _mm256_loadu_si256((const __m256i*)qh);
    const __m256i m_lo = _mm256_set1_epi8(static_cast<char>(1u << (2 * chunk)));
    const __m256i m_hi = _mm256_set1_epi8(static_cast<char>(1u << (2 * chunk + 1)));
    const __m256i v16 = _mm256_set1_epi8(16);
    lo = _mm256_or_si256(lo, _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(vqh, m_lo), m_lo), v16));
    hi = _mm256_or_si256(hi, _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(vqh, m_hi), m_hi), v16));
  }
}

inline float avx512_vec_dot_qw_q8_K_5120(const block_qw* __restrict__ w_up, const block_q8_K* __restrict__ x_q8) {
  __m512 acc_f32 = _mm512_setzero_ps();
  float min_corr = 0.0f;

  for (int b = 0; b < BLOCKS_PER_COL; ++b) {
    const float d_all = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(w_up[b].d))) * x_q8[b].d;
    const float m_all = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(w_up[b].dmin))) * x_q8[b].d;
    const uint8_t* ql = w_up[b].qs;
    const int8_t* q8 = x_q8[b].qs;
    int is = 0, block_min_sum = 0;

    for (int j = 0; j < QK_K; j += 64) {
      uint8_t sc1, m1, sc2, m2;
      get_scale_min_k4(is + 0, w_up[b].scales, &sc1, &m1);
      get_scale_min_k4(is + 1, w_up[b].scales, &sc2, &m2);

      __m256i q_lo, q_hi;
#if defined(QWEN38_QUANT_Q5_K)
      unpack_64(_mm256_loadu_si256((const __m256i*)ql), q_lo, q_hi, w_up[b].qh, j / 64);
#else
      unpack_64(_mm256_loadu_si256((const __m256i*)ql), q_lo, q_hi);
#endif

      __m512i u8_64 = _mm512_inserti64x4(_mm512_castsi256_si512(q_lo), q_hi, 1);
      __m512i dot32 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u8_64, _mm512_loadu_si512((const __m512i*)(q8 + j)));

      __m512 scale_vec = _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(d_all * sc1), _mm512_set1_ps(d_all * sc2));
      acc_f32 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot32), scale_vec, acc_f32);

      block_min_sum +=
          m1 * (x_q8[b].bsums[j / 16] + x_q8[b].bsums[j / 16 + 1]) + m2 * (x_q8[b].bsums[j / 16 + 2] + x_q8[b].bsums[j / 16 + 3]);
      ql += 32;
      is += 2;
    }
    min_corr += m_all * block_min_sum;
  }
  return _mm512_reduce_add_ps(acc_f32) - min_corr;
}

inline void unpack_and_fma_64_qw(const uint8_t* __restrict__ ql, const uint8_t* __restrict__ scales, int is, float d_w, float min_w,
                                 __m512& acc0, __m512& acc1, __m512& acc2, __m512& acc3, const uint8_t* qh = nullptr, int chunk = 0) {
  uint8_t sc1, m1, sc2, m2;
  get_scale_min_k4(is + 0, scales, &sc1, &m1);
  get_scale_min_k4(is + 1, scales, &sc2, &m2);
  const __m512 v_d1 = _mm512_set1_ps(d_w * sc1), v_min1 = _mm512_set1_ps(-min_w * m1);
  const __m512 v_d2 = _mm512_set1_ps(d_w * sc2), v_min2 = _mm512_set1_ps(-min_w * m2);

  __m256i q_lo, q_hi;
  unpack_64(_mm256_loadu_si256((const __m256i*)ql), q_lo, q_hi, qh, chunk);

  __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(q_lo)));
  __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(q_lo, 1)));
  __m512 w2 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(q_hi)));
  __m512 w3 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(q_hi, 1)));

  acc0 = _mm512_add_ps(acc0, _mm512_fmadd_ps(w0, v_d1, v_min1));
  acc1 = _mm512_add_ps(acc1, _mm512_fmadd_ps(w1, v_d1, v_min1));
  acc2 = _mm512_add_ps(acc2, _mm512_fmadd_ps(w2, v_d2, v_min2));
  acc3 = _mm512_add_ps(acc3, _mm512_fmadd_ps(w3, v_d2, v_min2));
}

inline void avx512_vec_mad_2x_qw_5120(float* __restrict__ y_l1, const block_qw* __restrict__ col0, float m0,
                                      const block_qw* __restrict__ col1, float m1) {
  for (int b = 0; b < BLOCKS_PER_COL; ++b) {
    if (b + 1 < BLOCKS_PER_COL) {
      _mm_prefetch((const char*)&col0[b + 1], _MM_HINT_T0);
      _mm_prefetch((const char*)&col1[b + 1], _MM_HINT_T0);
    }
    const float d0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(col0[b].d))) * m0;
    const float n0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(col0[b].dmin))) * m0;
    const float d1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(col1[b].d))) * m1;
    const float n1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(col1[b].dmin))) * m1;
    float* y_ptr = y_l1 + b * QK_K;
    int is = 0;
    for (int j = 0; j < QK_K; j += 64) {
      __m512 acc0 = _mm512_load_ps(y_ptr + 0), acc1 = _mm512_load_ps(y_ptr + 16);
      __m512 acc2 = _mm512_load_ps(y_ptr + 32), acc3 = _mm512_load_ps(y_ptr + 48);
      int offset = (j / 2);
#if defined(QWEN38_QUANT_Q5_K)
      unpack_and_fma_64_qw(col0[b].qs + offset, col0[b].scales, is, d0, n0, acc0, acc1, acc2, acc3, col0[b].qh, j / 64);
      unpack_and_fma_64_qw(col1[b].qs + offset, col1[b].scales, is, d1, n1, acc0, acc1, acc2, acc3, col1[b].qh, j / 64);
#else
      unpack_and_fma_64_qw(col0[b].qs + offset, col0[b].scales, is, d0, n0, acc0, acc1, acc2, acc3);
      unpack_and_fma_64_qw(col1[b].qs + offset, col1[b].scales, is, d1, n1, acc0, acc1, acc2, acc3);
#endif
      _mm512_store_ps(y_ptr + 0, acc0);
      _mm512_store_ps(y_ptr + 16, acc1);
      _mm512_store_ps(y_ptr + 32, acc2);
      _mm512_store_ps(y_ptr + 48, acc3);
      y_ptr += 64;
      is += 2;
    }
  }
}

inline void avx512_vec_mad_1x_qw_5120(float* __restrict__ y_l1, const block_qw* __restrict__ col0, float m0) {
  for (int b = 0; b < BLOCKS_PER_COL; ++b) {
    const float d0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(col0[b].d))) * m0;
    const float n0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(col0[b].dmin))) * m0;
    float* y_ptr = y_l1 + b * QK_K;
    int is = 0;
    for (int j = 0; j < QK_K; j += 64) {
      __m512 acc0 = _mm512_load_ps(y_ptr + 0), acc1 = _mm512_load_ps(y_ptr + 16);
      __m512 acc2 = _mm512_load_ps(y_ptr + 32), acc3 = _mm512_load_ps(y_ptr + 48);
#if defined(QWEN38_QUANT_Q5_K)
      unpack_and_fma_64_qw(col0[b].qs + (j / 2), col0[b].scales, is, d0, n0, acc0, acc1, acc2, acc3, col0[b].qh, j / 64);
#else
      unpack_and_fma_64_qw(col0[b].qs + (j / 2), col0[b].scales, is, d0, n0, acc0, acc1, acc2, acc3);
#endif
      _mm512_store_ps(y_ptr + 0, acc0);
      _mm512_store_ps(y_ptr + 16, acc1);
      _mm512_store_ps(y_ptr + 32, acc2);
      _mm512_store_ps(y_ptr + 48, acc3);
      y_ptr += 64;
      is += 2;
    }
  }
}

}  // namespace qwen38
