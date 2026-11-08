#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <limits>

#include "src/kv/kv_format.hpp"

// Attention over the cold part of the KV cache, which lives only in host RAM.
// Each of the 8 pinned workers scans one contiguous slice of positions for every
// query and emits one partial. The GPU merge kernel combines the partials, so no
// CPU-side reduction exists. K and V are read once and shared by all queries of the
// speculative batch, because the scan is bound by DDR5 bandwidth.

namespace qwen38 {

namespace {

constexpr int kChunk = 32;
constexpr int kGroup = ATTN_Q_HEADS / ATTN_KV_HEADS;  // 6 query heads per KV head
constexpr int kMaxQueries = N_SPEC_DRAFT * kGroup;
constexpr int kVecs = ATTN_HEAD_DIM / 16;
constexpr float kNegInf = -std::numeric_limits<float>::infinity();

inline float half_to_float(uint16_t h) {
  return _cvtsh_ss(h);
}

// exp(x) for x <= 0, relative error about 1e-7. Clamped so deep negatives give ~0.
inline __m512 exp_nonpositive(__m512 x) {
  x = _mm512_max_ps(x, _mm512_set1_ps(-87.0f));
  const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.4426950408889634f)), _MM_FROUND_TO_NEAREST_INT);
  __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375f), x);
  r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.12194440e-4f), r);
  __m512 p = _mm512_set1_ps(1.9875691500e-4f);
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
  p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.0f)));
  return _mm512_scalef_ps(p, n);
}

// Dequantizes one head (256 values) of a K or V half into 16 scaled vectors.
inline void load_head(const int8_t* q, const uint16_t* scales, __m512 out[kVecs]) {
  for (int b = 0; b < ATTN_HEAD_DIM / KV_QBLOCK; ++b) {
    const __m512 s = _mm512_set1_ps(half_to_float(scales[b]));
    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + b * KV_QBLOCK));
    out[2 * b] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(raw))), s);
    out[2 * b + 1] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(raw, 1))), s);
  }
}

}  // namespace

void cpu_attention_cold(const CpuAttnJob& job, int core_id) {
  const int per = (job.cold_len + KV_CPU_PARTS - 1) / KV_CPU_PARTS;
  const int lo = std::min(job.cold_len, core_id * per);
  const int hi = std::min(job.cold_len, lo + per);
  const int nq = job.ntok * kGroup;

  alignas(64) float qv[kMaxQueries][ATTN_HEAD_DIM];
  alignas(64) float acc[kMaxQueries][ATTN_HEAD_DIM];
  alignas(64) float score[kMaxQueries][kChunk];
  float m[kMaxQueries], l[kMaxQueries];

  for (int g = 0; g < ATTN_KV_HEADS; ++g) {
    for (int t = 0; t < job.ntok; ++t) {
      for (int j = 0; j < kGroup; ++j) {
        const float* src = job.q + (size_t)t * ATTN_QZ_DIM + (size_t)(g * kGroup + j) * 512;
        for (int d = 0; d < ATTN_HEAD_DIM; ++d) qv[t * kGroup + j][d] = src[d] * 0.0625f;  // head_dim^-1/2
      }
    }
    for (int qi = 0; qi < nq; ++qi) {
      m[qi] = kNegInf;
      l[qi] = 0.0f;
      std::fill(acc[qi], acc[qi] + ATTN_HEAD_DIM, 0.0f);
    }

    for (int start = lo; start < hi; start += kChunk) {
      const int n = std::min(kChunk, hi - start);
      for (int p = 0; p < n; ++p) {
        const KvPos& pos = job.store[start + p];
        __m512 k[kVecs];
        load_head(pos.k_q + g * ATTN_HEAD_DIM, pos.k_s + g * (ATTN_HEAD_DIM / KV_QBLOCK), k);
        for (int qi = 0; qi < nq; ++qi) {
          __m512 s = _mm512_mul_ps(k[0], _mm512_load_ps(qv[qi]));
          for (int v = 1; v < kVecs; ++v) s = _mm512_fmadd_ps(k[v], _mm512_load_ps(qv[qi] + 16 * v), s);
          score[qi][p] = _mm512_reduce_add_ps(s);
        }
      }
      for (int qi = 0; qi < nq; ++qi) {
        float cmax = kNegInf;
        for (int p = 0; p < n; ++p) cmax = std::max(cmax, score[qi][p]);
        const float m_new = std::max(m[qi], cmax);
        const float resc = std::exp(m[qi] - m_new);
        l[qi] *= resc;
        const __m512 rv = _mm512_set1_ps(resc);
        for (int v = 0; v < kVecs; ++v) _mm512_store_ps(acc[qi] + 16 * v, _mm512_mul_ps(_mm512_load_ps(acc[qi] + 16 * v), rv));
        for (int p = n; p < kChunk; ++p) score[qi][p] = kNegInf;
        const __m512 mv = _mm512_set1_ps(m_new);
        for (int h = 0; h < kChunk; h += 16) {
          const __m512 pr = exp_nonpositive(_mm512_sub_ps(_mm512_load_ps(score[qi] + h), mv));
          _mm512_store_ps(score[qi] + h, pr);
          l[qi] += _mm512_reduce_add_ps(pr);
        }
        m[qi] = m_new;
      }
      for (int p = 0; p < n; ++p) {
        const KvPos& pos = job.store[start + p];
        __m512 vv[kVecs];
        load_head(pos.v_q + g * ATTN_HEAD_DIM, pos.v_s + g * (ATTN_HEAD_DIM / KV_QBLOCK), vv);
        for (int qi = 0; qi < nq; ++qi) {
          const __m512 pr = _mm512_set1_ps(score[qi][p]);
          for (int v = 0; v < kVecs; ++v) {
            _mm512_store_ps(acc[qi] + 16 * v, _mm512_fmadd_ps(pr, vv[v], _mm512_load_ps(acc[qi] + 16 * v)));
          }
        }
      }
    }

    for (int t = 0; t < job.ntok; ++t) {
      for (int j = 0; j < kGroup; ++j) {
        const int qi = t * kGroup + j;
        float* dst = job.out + (((size_t)t * KV_CPU_PARTS + core_id) * ATTN_Q_HEADS + (g * kGroup + j)) * ATTN_PART_STRIDE;
        std::copy(acc[qi], acc[qi] + ATTN_HEAD_DIM, dst);
        dst[ATTN_PART_M] = m[qi];
        dst[ATTN_PART_L] = l[qi];
      }
    }
  }
}

}  // namespace qwen38
