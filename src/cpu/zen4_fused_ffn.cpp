#include "../../include/qwen38_common.hpp"
#include "../../include/zen4_kernels.hpp"

namespace qwen38 {

// Per-layer view of the three Q8_K input vectors, prepared once and shared by
// every neuron: the block scale, and the input sums that each 32-wide Q5_K
// sub-block's min term multiplies.
struct ColdFfnInput {
  const block_q8_K (*x)[BLOCKS_PER_COL];
  float xd[N_SPEC_DRAFT][BLOCKS_PER_COL];
  __m256 xsum32[N_SPEC_DRAFT][BLOCKS_PER_COL];
};

static void prepare_input(const block_q8_K x_q8[N_SPEC_DRAFT][BLOCKS_PER_COL], ColdFfnInput& in) {
  in.x = x_q8;
  for (int t = 0; t < N_SPEC_DRAFT; ++t) {
    for (int b = 0; b < BLOCKS_PER_COL; ++b) {
      const block_q8_K& blk = x_q8[t][b];
      alignas(32) float s[8];
      for (int g = 0; g < 8; ++g) s[g] = blk.d * float(blk.bsums[2 * g] + blk.bsums[2 * g + 1]);
      in.xd[t][b] = blk.d;
      in.xsum32[t][b] = _mm256_load_ps(s);
    }
  }
}

// Neurons ahead whose up row the up pass prefetches. The rows are 3520 bytes with a
// 3520-byte gap (the down column), which the hardware prefetcher does not follow well.
constexpr int kUpPrefetchAhead = 2;

// Writes up[t] = w_up . x[t] for every token, and prefetches `ahead`'s up row (may be null).
static inline void avx512_up_q5_K_5120(const NeuronPacket_Q5K& pkt, const NeuronPacket_Q5K* ahead, const ColdFfnInput& in,
                                       float up[N_SPEC_DRAFT]) {
  __m512 acc[N_SPEC_DRAFT];
  __m256 min_acc[N_SPEC_DRAFT];
  for (int t = 0; t < N_SPEC_DRAFT; ++t) {
    acc[t] = _mm512_setzero_ps();
    min_acc[t] = _mm256_setzero_ps();
  }

  const __m256i mask_4bit = _mm256_set1_epi8(0x0F);
  const __m256i bit_16 = _mm256_set1_epi8(0x10);

  for (int b = 0; b < BLOCKS_PER_COL; ++b) {
    const block_q5_K& blk = pkt.w_up_row[b];
    if (ahead) {
      const char* next = (const char*)&ahead->w_up_row[b];
      _mm_prefetch(next, _MM_HINT_T0);
      _mm_prefetch(next + 64, _MM_HINT_T0);
      _mm_prefetch(next + 128, _MM_HINT_T0);
      _mm_prefetch(next + sizeof(block_q5_K) - 1, _MM_HINT_T0);
    }
    const float d_w = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(blk.d)));
    const float min_w = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(blk.dmin)));
    const uint8_t* ql = blk.qs;
    __m256i qh_vec = _mm256_loadu_si256((const __m256i*)blk.qh);
    alignas(8) uint8_t mins[8];
    __m512 blk_acc[N_SPEC_DRAFT];
    for (int t = 0; t < N_SPEC_DRAFT; ++t) blk_acc[t] = _mm512_setzero_ps();

    for (int c = 0; c < QK_K / 64; ++c) {
      uint8_t sc1, sc2;
      get_scale_min_k4(2 * c + 0, blk.scales, &sc1, &mins[2 * c + 0]);
      get_scale_min_k4(2 * c + 1, blk.scales, &sc2, &mins[2 * c + 1]);

      __m256i ql_vec = _mm256_loadu_si256((const __m256i*)ql);
      __m256i q5_lo = _mm256_or_si256(_mm256_and_si256(ql_vec, mask_4bit), _mm256_and_si256(_mm256_slli_epi16(qh_vec, 4), bit_16));
      __m256i q5_hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql_vec, 4), mask_4bit),
                                      _mm256_and_si256(_mm256_slli_epi16(qh_vec, 3), bit_16));
      qh_vec = _mm256_srli_epi16(qh_vec, 2);
      const __m512i u8_64 = _mm512_inserti64x4(_mm512_castsi256_si512(q5_lo), q5_hi, 1);
      const __m512 sc_vec = _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(float(sc1)), _mm512_set1_ps(float(sc2)));

      for (int t = 0; t < N_SPEC_DRAFT; ++t) {
        const __m512i dt = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u8_64, _mm512_loadu_si512((const __m512i*)(in.x[t][b].qs + 64 * c)));
        blk_acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dt), sc_vec, blk_acc[t]);
      }
      ql += 32;
    }

    const __m256 min_vec =
        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)mins))), _mm256_set1_ps(min_w));
    for (int t = 0; t < N_SPEC_DRAFT; ++t) {
      acc[t] = _mm512_fmadd_ps(blk_acc[t], _mm512_set1_ps(d_w * in.xd[t][b]), acc[t]);
      min_acc[t] = _mm256_fmadd_ps(min_vec, in.xsum32[t][b], min_acc[t]);
    }
  }

  for (int t = 0; t < N_SPEC_DRAFT; ++t) {
    const __m128 mh = _mm_add_ps(_mm256_castps256_ps128(min_acc[t]), _mm256_extractf128_ps(min_acc[t], 1));
    const float min_corr = _mm_cvtss_f32(_mm_hadd_ps(_mm_hadd_ps(mh, mh), _mm_hadd_ps(mh, mh)));
    up[t] = _mm512_reduce_add_ps(acc[t]) - min_corr;
  }
}

// Neurons per down-projection tile. Each 64-wide output chunk sums the whole
// tile in registers, so y is read and written once per tile, not once per neuron.
constexpr int kDownTile = 16;

static inline void avx512_down_tile_q5_K_5120(const NeuronPacket_Q5K* __restrict__ packets, const int* live, const float (*m)[N_SPEC_DRAFT],
                                              int n_live, float y[N_SPEC_DRAFT][D_MODEL]) {
  const __m256i mask_4bit = _mm256_set1_epi8(0x0F);
  const __m256i bit_16 = _mm256_set1_epi8(0x10);
  // coef[k][t][s] = d * scale_s * m[k][t]: the weight of sub-block s of neuron k for token t.
  alignas(32) float coef[kDownTile][N_SPEC_DRAFT][8];

  for (int b = 0; b < BLOCKS_PER_COL; ++b) {
    __m256 min_sum[N_SPEC_DRAFT];
    for (int t = 0; t < N_SPEC_DRAFT; ++t) min_sum[t] = _mm256_setzero_ps();
    for (int k = 0; k < n_live; ++k) {
      const block_q5_K& blk = packets[live[k]].w_down_col[b];
      if (b + 2 < BLOCKS_PER_COL) {
        const char* next = (const char*)&packets[live[k]].w_down_col[b + 2];
        _mm_prefetch(next, _MM_HINT_T0);
        _mm_prefetch(next + 64, _MM_HINT_T0);
        _mm_prefetch(next + 128, _MM_HINT_T0);
      }
      alignas(8) uint8_t sc[8], mn[8];
      for (int s = 0; s < 8; ++s) get_scale_min_k4(s, blk.scales, &sc[s], &mn[s]);
      const __m256 sc8 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)sc))),
                                       _mm256_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(blk.d)))));
      const __m256 mn8 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)mn))),
                                       _mm256_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(blk.dmin)))));
      for (int t = 0; t < N_SPEC_DRAFT; ++t) {
        const __m256 mt = _mm256_set1_ps(m[k][t]);
        _mm256_store_ps(coef[k][t], _mm256_mul_ps(sc8, mt));
        min_sum[t] = _mm256_fmadd_ps(mn8, mt, min_sum[t]);
      }
    }
    alignas(32) float min_s[N_SPEC_DRAFT][8];
    for (int t = 0; t < N_SPEC_DRAFT; ++t) _mm256_store_ps(min_s[t], min_sum[t]);

    for (int c = 0; c < QK_K / 64; ++c) {
      __m512 acc[N_SPEC_DRAFT][4];
      for (int t = 0; t < N_SPEC_DRAFT; ++t)
        for (int v = 0; v < 4; ++v) acc[t][v] = _mm512_setzero_ps();
      for (int k = 0; k < n_live; ++k) {
        const block_q5_K& blk = packets[live[k]].w_down_col[b];
        const __m256i ql_vec = _mm256_loadu_si256((const __m256i*)(blk.qs + 32 * c));
        const __m256i qh_vec = _mm256_srli_epi16(_mm256_loadu_si256((const __m256i*)blk.qh), 2 * c);
        const __m256i q5_lo = _mm256_or_si256(_mm256_and_si256(ql_vec, mask_4bit), _mm256_and_si256(_mm256_slli_epi16(qh_vec, 4), bit_16));
        const __m256i q5_hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql_vec, 4), mask_4bit),
                                              _mm256_and_si256(_mm256_slli_epi16(qh_vec, 3), bit_16));
        const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(q5_lo)));
        const __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(q5_lo, 1)));
        const __m512 w2 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(q5_hi)));
        const __m512 w3 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(q5_hi, 1)));
        for (int t = 0; t < N_SPEC_DRAFT; ++t) {
          if (m[k][t] == 0.0f) continue;
          const __m512 v1 = _mm512_set1_ps(coef[k][t][2 * c + 0]);
          const __m512 v2 = _mm512_set1_ps(coef[k][t][2 * c + 1]);
          acc[t][0] = _mm512_fmadd_ps(w0, v1, acc[t][0]);
          acc[t][1] = _mm512_fmadd_ps(w1, v1, acc[t][1]);
          acc[t][2] = _mm512_fmadd_ps(w2, v2, acc[t][2]);
          acc[t][3] = _mm512_fmadd_ps(w3, v2, acc[t][3]);
        }
      }
      const int idx = b * QK_K + c * 64;
      for (int t = 0; t < N_SPEC_DRAFT; ++t) {
        float* yp = &y[t][idx];
        const __m512 c1 = _mm512_set1_ps(min_s[t][2 * c + 0]), c2 = _mm512_set1_ps(min_s[t][2 * c + 1]);
        _mm512_store_ps(yp + 0, _mm512_add_ps(_mm512_load_ps(yp + 0), _mm512_sub_ps(acc[t][0], c1)));
        _mm512_store_ps(yp + 16, _mm512_add_ps(_mm512_load_ps(yp + 16), _mm512_sub_ps(acc[t][1], c1)));
        _mm512_store_ps(yp + 32, _mm512_add_ps(_mm512_load_ps(yp + 32), _mm512_sub_ps(acc[t][2], c2)));
        _mm512_store_ps(yp + 48, _mm512_add_ps(_mm512_load_ps(yp + 48), _mm512_sub_ps(acc[t][3], c2)));
      }
    }
  }
}

static const NeuronPacket_Q5K* up_ahead(const NeuronPacket_Q5K* packets, int j, int count) {
  return j + kUpPrefetchAhead < count ? &packets[j + kUpPrefetchAhead] : nullptr;
}

void zen4_cold_ffn_up(const NeuronPacket_Q5K* __restrict__ packets, int count, const block_q8_K x_q8[N_SPEC_DRAFT][BLOCKS_PER_COL],
                      float (*up)[N_SPEC_DRAFT]) {
  ColdFfnInput in;
  prepare_input(x_q8, in);
  for (int j = 0; j < count; ++j) avx512_up_q5_K_5120(packets[j], up_ahead(packets, j, count), in, up[j]);
}

void zen4_cold_ffn_down(const NeuronPacket_Q5K* __restrict__ packets, int count, const block_q8_K x_q8[N_SPEC_DRAFT][BLOCKS_PER_COL],
                        float (*up)[N_SPEC_DRAFT], int n_up, const float* const gate[N_SPEC_DRAFT], float y[N_SPEC_DRAFT][D_MODEL]) {
  for (int t = 0; t < N_SPEC_DRAFT; ++t) {
    for (int i = 0; i < D_MODEL; i += 16) _mm512_store_ps(&y[t][i], _mm512_setzero_ps());
  }
  ColdFfnInput in;
  if (n_up < count) prepare_input(x_q8, in);
  int live[kDownTile];
  float m[kDownTile][N_SPEC_DRAFT];
  int n_live = 0;
  for (int j = 0; j < count; ++j) {
    if (j >= n_up) avx512_up_q5_K_5120(packets[j], up_ahead(packets, j, count), in, up[j]);
    // Products under 1e-4 are dropped; a neuron with none left needs no down column.
    bool any = false;
    for (int t = 0; t < N_SPEC_DRAFT; ++t) {
      const float v = gate[t][j] * up[j][t];
      m[n_live][t] = std::fabs(v) >= 1e-4f ? v : 0.0f;
      any |= m[n_live][t] != 0.0f;
    }
    if (any) live[n_live++] = j;
    // Tiles are fixed runs of neurons, not runs of live ones, so a token's sum is grouped
    // the same way whatever its batch companions need (a product of 0 adds exactly nothing).
    if ((j + 1) % kDownTile == 0 || j + 1 == count) {
      if (n_live > 0) avx512_down_tile_q5_K_5120(packets, live, m, n_live, y);
      n_live = 0;
    }
  }
}

}  // namespace qwen38