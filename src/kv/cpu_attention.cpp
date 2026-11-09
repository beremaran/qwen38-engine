#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "src/kv/kv_format.hpp"

// Attention over the cold part of the KV cache, which lives only in host RAM.
// Each of the 8 pinned workers scans one contiguous slice of positions for every
// query and emits one partial. The GPU merge kernel combines the partials, so no
// CPU-side reduction exists.
//
// The scan walks the slice once, in blocks of kBlock positions. For each block and
// KV head it dequantizes K and V into L1, then runs two register-tiled loops:
// scores (2 queries x 8 positions per tile) and P*V (6 queries x 64 dims per tile).
// Q, K, V and the probabilities are rounded to bf16 for vdpbf16ps; sums stay fp32.
// The online-softmax rescale is folded into the P*V tile load.

namespace qwen38 {

namespace {

constexpr int kBlock = 16;
constexpr int kGroup = ATTN_Q_HEADS / ATTN_KV_HEADS;  // 6 query heads per KV head
constexpr int kMaxQueries = N_SPEC_DRAFT * kGroup;
constexpr int kVecs = ATTN_HEAD_DIM / 16;
constexpr int kPvDims = 4;  // vectors of 16 dims per P*V tile
constexpr float kNegInf = -std::numeric_limits<float>::infinity();
static_assert(kMaxQueries % kGroup == 0 && kVecs % kPvDims == 0 && kBlock == KV_PAGE);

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

// Dequantizes 32 values (one quant block) into two fp32 vectors.
inline void dequant32(const int8_t* q, uint16_t scale, __m512& lo, __m512& hi) {
  const __m512 s = _mm512_set1_ps(_cvtsh_ss(scale));
  const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q));
  lo = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(raw))), s);
  hi = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(raw, 1))), s);
}

// One head of K as 256 bf16 in natural order.
inline void dequant_k(const int8_t* q, const uint16_t* scales, __m512bh* out) {
  for (int b = 0; b < ATTN_HEAD_DIM / KV_QBLOCK; ++b) {
    __m512 lo, hi;
    dequant32(q + b * KV_QBLOCK, scales[b], lo, hi);
    _mm512_store_si512(out + b, (__m512i)_mm512_cvtne2ps_pbh(hi, lo));
  }
}

// One head of V for two positions, as 256 bf16 pairs (dim d: position a, then position b).
inline void dequant_v_pair(const int8_t* qa, const uint16_t* sa, const int8_t* qb, const uint16_t* sb, __m512bh* out) {
  const __m512i interleave = _mm512_set_epi16(31, 15, 30, 14, 29, 13, 28, 12, 27, 11, 26, 10, 25, 9, 24, 8, 23, 7, 22, 6, 21, 5, 20, 4, 19,
                                              3, 18, 2, 17, 1, 16, 0);
  for (int b = 0; b < ATTN_HEAD_DIM / KV_QBLOCK; ++b) {
    __m512 alo, ahi, blo, bhi;
    dequant32(qa + b * KV_QBLOCK, sa[b], alo, ahi);
    dequant32(qb + b * KV_QBLOCK, sb[b], blo, bhi);
    _mm512_store_si512(out + 2 * b, _mm512_permutexvar_epi16(interleave, (__m512i)_mm512_cvtne2ps_pbh(blo, alo)));
    _mm512_store_si512(out + 2 * b + 1, _mm512_permutexvar_epi16(interleave, (__m512i)_mm512_cvtne2ps_pbh(bhi, ahi)));
  }
}

// r[i] = sum of the 16 lanes of v[i].
inline __m512 transpose_sum16(const __m512 v[16]) {
  __m512 x[8], y[4];
  for (int i = 0; i < 8; ++i) x[i] = _mm512_add_ps(_mm512_unpacklo_ps(v[2 * i], v[2 * i + 1]), _mm512_unpackhi_ps(v[2 * i], v[2 * i + 1]));
  for (int j = 0; j < 4; ++j) {
    const __m512d a = _mm512_castps_pd(x[2 * j]), b = _mm512_castps_pd(x[2 * j + 1]);
    y[j] = _mm512_add_ps(_mm512_castpd_ps(_mm512_unpacklo_pd(a, b)), _mm512_castpd_ps(_mm512_unpackhi_pd(a, b)));
  }
  const __m512 ab =
      _mm512_add_ps(_mm512_shuffle_f32x4(y[0], y[1], _MM_SHUFFLE(1, 0, 1, 0)), _mm512_shuffle_f32x4(y[0], y[1], _MM_SHUFFLE(3, 2, 3, 2)));
  const __m512 cd =
      _mm512_add_ps(_mm512_shuffle_f32x4(y[2], y[3], _MM_SHUFFLE(1, 0, 1, 0)), _mm512_shuffle_f32x4(y[2], y[3], _MM_SHUFFLE(3, 2, 3, 2)));
  return _mm512_add_ps(_mm512_shuffle_f32x4(ab, cd, _MM_SHUFFLE(2, 0, 2, 0)), _mm512_shuffle_f32x4(ab, cd, _MM_SHUFFLE(3, 1, 3, 1)));
}

constexpr int kBhVecs = ATTN_HEAD_DIM / 32;  // __m512bh per head

struct alignas(64) Scratch {
  __m512bh q[ATTN_KV_HEADS][kMaxQueries][kBhVecs];  // pre-scaled by head_dim^-1/2
  float acc[ATTN_KV_HEADS][kMaxQueries][ATTN_HEAD_DIM];
  float m[ATTN_KV_HEADS][kMaxQueries];
  float l[ATTN_KV_HEADS][kMaxQueries];
  __m512bh k[kBlock][kBhVecs];
  __m512bh v[kBlock / 2][2 * kBhVecs];   // position pairs, see dequant_v_pair
  float p[kMaxQueries][kBlock];          // scores
  uint32_t pp[kMaxQueries][kBlock / 2];  // probabilities as bf16 pairs
  float resc[kMaxQueries];
};

// One block of n <= kBlock positions for KV head g and queries [qb, qb + nq). Rows of k past n are zero.
inline void attend_block(Scratch& s, int g, int qb, int nq, int n) {
  // Scores: tiles of 2 queries x 8 positions, 16 accumulators, one transpose-sum each.
  for (int qi = qb; qi < qb + nq; qi += 2) {
    for (int p0 = 0; p0 < kBlock; p0 += 8) {
      __m512 a[16];
      for (int i = 0; i < 16; ++i) a[i] = _mm512_setzero_ps();
      for (int d = 0; d < kBhVecs; ++d) {
        const __m512bh q0 = s.q[g][qi][d];
        const __m512bh q1 = s.q[g][qi + 1][d];
        for (int p = 0; p < 8; ++p) {
          const __m512bh kv = s.k[p0 + p][d];
          a[p] = _mm512_dpbf16_ps(a[p], q0, kv);
          a[8 + p] = _mm512_dpbf16_ps(a[8 + p], q1, kv);
        }
      }
      const __m512 r = transpose_sum16(a);
      _mm256_store_ps(&s.p[qi][p0], _mm512_castps512_ps256(r));
      _mm256_store_ps(&s.p[qi + 1][p0], _mm512_extractf32x8_ps(r, 1));
    }
  }

  // Online softmax over the block. The sum uses the bf16-rounded probabilities that P*V uses.
  const __mmask16 valid = (__mmask16)((1u << n) - 1);
  for (int qi = qb; qi < qb + nq; ++qi) {
    const __m512 sc = _mm512_load_ps(s.p[qi]);
    const float m_old = s.m[g][qi];
    const float m_new = std::max(m_old, _mm512_mask_reduce_max_ps(valid, sc));
    const float resc = m_old == m_new ? 1.0f : std::exp(m_old - m_new);
    const __m512 pr = _mm512_maskz_mov_ps(valid, exp_nonpositive(_mm512_sub_ps(sc, _mm512_set1_ps(m_new))));
    const __m256bh pb = _mm512_cvtneps_pbh(pr);
    _mm256_store_si256(reinterpret_cast<__m256i*>(s.pp[qi]), (__m256i)pb);
    s.l[g][qi] = s.l[g][qi] * resc + _mm512_reduce_add_ps(_mm512_cvtpbh_ps(pb));
    s.m[g][qi] = m_new;
    s.resc[qi] = resc;
  }

  // P*V: tiles of 6 queries x 64 dims, 24 accumulators, rescale folded into the load.
  const int pairs = (n + 1) / 2;
  for (int q0 = qb; q0 < qb + nq; q0 += kGroup) {
    for (int d0 = 0; d0 < kVecs; d0 += kPvDims) {
      __m512 a[kGroup][kPvDims];
      for (int j = 0; j < kGroup; ++j) {
        const __m512 r = _mm512_set1_ps(s.resc[q0 + j]);
        for (int v = 0; v < kPvDims; ++v) a[j][v] = _mm512_mul_ps(_mm512_load_ps(&s.acc[g][q0 + j][16 * (d0 + v)]), r);
      }
      for (int pi = 0; pi < pairs; ++pi) {
        __m512bh vv[kPvDims];
        for (int v = 0; v < kPvDims; ++v) vv[v] = s.v[pi][d0 + v];
        for (int j = 0; j < kGroup; ++j) {
          const __m512bh pr = (__m512bh)_mm512_set1_epi32((int)s.pp[q0 + j][pi]);
          for (int v = 0; v < kPvDims; ++v) a[j][v] = _mm512_dpbf16_ps(a[j][v], pr, vv[v]);
        }
      }
      for (int j = 0; j < kGroup; ++j)
        for (int v = 0; v < kPvDims; ++v) _mm512_store_ps(&s.acc[g][q0 + j][16 * (d0 + v)], a[j][v]);
    }
  }
}

// Dequantizes positions [start, start + n) of KV head g into s.k and s.v.
inline void load_block(Scratch& s, const KvPos* store, int start, int n, int g) {
  const int ko = g * ATTN_HEAD_DIM, so = g * (ATTN_HEAD_DIM / KV_QBLOCK);
  for (int p = 0; p < kBlock; ++p) {
    if (p < n) {
      const KvPos& pos = store[start + p];
      dequant_k(pos.k_q + ko, pos.k_s + so, s.k[p]);
    } else {
      for (int d = 0; d < kBhVecs; ++d) s.k[p][d] = (__m512bh)_mm512_setzero_si512();
    }
  }
  for (int p = 0; p < n; p += 2) {
    const KvPos& a = store[start + p];
    const KvPos& b = store[start + std::min(p + 1, n - 1)];  // odd tail: probability of the pad is 0
    dequant_v_pair(a.v_q + ko, a.v_s + so, b.v_q + ko, b.v_s + so, s.v[p / 2]);
  }
}

void prepare_queries(Scratch& s, const CpuAttnJob& job) {
  const int nq = job.ntok * kGroup;
  const __m512 scale = _mm512_set1_ps(0.0625f);  // head_dim^-1/2
  for (int g = 0; g < ATTN_KV_HEADS; ++g) {
    for (int t = 0; t < job.ntok; ++t) {
      for (int j = 0; j < kGroup; ++j) {
        const float* src = job.q + (size_t)t * ATTN_QZ_DIM + (size_t)(g * kGroup + j) * 512;
        for (int d = 0; d < kBhVecs; ++d)
          s.q[g][t * kGroup + j][d] = _mm512_cvtne2ps_pbh(_mm512_mul_ps(_mm512_loadu_ps(src + 32 * d + 16), scale),
                                                          _mm512_mul_ps(_mm512_loadu_ps(src + 32 * d), scale));
      }
    }
    for (int qi = 0; qi < nq; ++qi) {
      s.m[g][qi] = kNegInf;
      s.l[g][qi] = 0.0f;
      std::fill(s.acc[g][qi], s.acc[g][qi] + ATTN_HEAD_DIM, 0.0f);
    }
  }
}

void write_partials(const Scratch& s, const CpuAttnJob& job, int core_id) {
  for (int g = 0; g < ATTN_KV_HEADS; ++g) {
    for (int t = 0; t < job.ntok; ++t) {
      for (int j = 0; j < kGroup; ++j) {
        const int qi = t * kGroup + j;
        float* dst = job.out + (((size_t)t * KV_CPU_PARTS + core_id) * ATTN_Q_HEADS + (g * kGroup + j)) * ATTN_PART_STRIDE;
        std::copy(s.acc[g][qi], s.acc[g][qi] + ATTN_HEAD_DIM, dst);
        dst[ATTN_PART_M] = s.m[g][qi];
        dst[ATTN_PART_L] = s.l[g][qi];
      }
    }
  }
}

// [lo, hi) of n items for one worker.
inline void my_share(int n, int core_id, int& lo, int& hi) {
  const int per = (n + KV_CPU_PARTS - 1) / KV_CPU_PARTS;
  lo = std::min(n, core_id * per);
  hi = std::min(n, lo + per);
}

void run_dense(const CpuAttnJob& job, int core_id) {
  int lo, hi;
  my_share(job.cold_len, core_id, lo, hi);
  thread_local Scratch s;
  prepare_queries(s, job);
  for (int start = lo; start < hi; start += kBlock) {
    const int n = std::min(kBlock, hi - start);
    for (int g = 0; g < ATTN_KV_HEADS; ++g) {
      load_block(s, job.store, start, n, g);
      attend_block(s, g, 0, job.ntok * kGroup, n);
    }
  }
  write_partials(s, job, core_id);
}

// Page summaries for pages [page_lo, page_hi). Every page in the range is full.
void run_summarize(const CpuAttnJob& job, int core_id) {
  int lo, hi;
  my_share(job.page_hi - job.page_lo, core_id, lo, hi);
  for (int pg = job.page_lo + lo; pg < job.page_lo + hi; ++pg) {
    KvPageSummary& out = job.pages[pg];
    for (int b = 0; b < ATTN_KV_DIM / KV_QBLOCK; ++b) {
      __m512 mn_lo = _mm512_set1_ps(INFINITY), mn_hi = mn_lo, mx_lo = _mm512_set1_ps(-INFINITY), mx_hi = mx_lo;
      for (int p = 0; p < KV_PAGE; ++p) {
        const KvPos& pos = job.store[pg * KV_PAGE + p];
        __m512 a, c;
        dequant32(pos.k_q + b * KV_QBLOCK, pos.k_s[b], a, c);
        mn_lo = _mm512_min_ps(mn_lo, a);
        mn_hi = _mm512_min_ps(mn_hi, c);
        mx_lo = _mm512_max_ps(mx_lo, a);
        mx_hi = _mm512_max_ps(mx_hi, c);
      }
      constexpr int kDown = _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC, kUp = _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC;
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(out.kmin + b * KV_QBLOCK), _mm512_cvtps_ph(mn_lo, kDown));
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(out.kmin + b * KV_QBLOCK + 16), _mm512_cvtps_ph(mn_hi, kDown));
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(out.kmax + b * KV_QBLOCK), _mm512_cvtps_ph(mx_lo, kUp));
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(out.kmax + b * KV_QBLOCK + 16), _mm512_cvtps_ph(mx_hi, kUp));
    }
  }
}

// Score bound of pages [page_lo, page_hi) for each (token, KV head): the max over the
// head's 6 query heads of sum_d max(q_d * kmin_d, q_d * kmax_d).
void run_bound(const CpuAttnJob& job, int core_id) {
  int lo, hi;
  my_share(job.page_hi - job.page_lo, core_id, lo, hi);
  for (int pg = job.page_lo + lo; pg < job.page_lo + hi; ++pg) {
    const KvPageSummary& sum = job.pages[pg];
    for (int g = 0; g < ATTN_KV_HEADS; ++g) {
      __m512 mn[kVecs], mx[kVecs];
      for (int v = 0; v < kVecs; ++v) {
        const int o = g * ATTN_HEAD_DIM + 16 * v;
        mn[v] = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sum.kmin + o)));
        mx[v] = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sum.kmax + o)));
      }
      for (int t = 0; t < job.ntok; ++t) {
        float best = kNegInf;
        for (int j = 0; j < kGroup; ++j) {
          const float* q = job.q + (size_t)t * ATTN_QZ_DIM + (size_t)(g * kGroup + j) * 512;
          __m512 a = _mm512_setzero_ps();
          for (int v = 0; v < kVecs; ++v) {
            const __m512 qv = _mm512_loadu_ps(q + 16 * v);
            const __mmask16 pos = _mm512_cmp_ps_mask(qv, _mm512_setzero_ps(), _CMP_GT_OQ);
            a = _mm512_fmadd_ps(qv, _mm512_mask_blend_ps(pos, mn[v], mx[v]), a);
          }
          best = std::max(best, _mm512_reduce_add_ps(a));
        }
        job.bounds[(size_t)(t * ATTN_KV_HEADS + g) * job.page_stride + pg] = best;
      }
    }
  }
}

// Per (token, KV head): page 0 (the attention sink), the budget_pages - 1 pages of
// [page_lo, page_hi) with the highest bound, in position order, then the partial
// page at the end of the cold range if there is one.
void run_select(const CpuAttnJob& job, int core_id) {
  thread_local std::vector<int> idx;
  const int full_pages = job.cold_len / KV_PAGE;
  for (int it = core_id; it < job.ntok * ATTN_KV_HEADS; it += KV_CPU_PARTS) {
    const float* b = job.bounds + (size_t)it * job.page_stride;
    idx.resize(job.page_hi - job.page_lo);
    for (int i = 0; i < (int)idx.size(); ++i) idx[i] = job.page_lo + i;
    const int keep = std::min((int)idx.size(), job.budget_pages - 1);
    std::nth_element(idx.begin(), idx.begin() + keep, idx.end(), [b](int x, int y) { return b[x] > b[y]; });
    std::sort(idx.begin(), idx.begin() + keep);
    int* sel = job.sel + (size_t)it * job.page_stride;
    int n = 0;
    sel[n++] = 0;
    for (int i = 0; i < keep; ++i) sel[n++] = idx[i];
    if (job.cold_len % KV_PAGE) sel[n++] = full_pages;
    job.sel_count[it] = n;
  }
}

// Attention over the selected pages. Each worker takes one slice of every item's page list.
void run_sparse(const CpuAttnJob& job, int core_id) {
  thread_local Scratch s;
  prepare_queries(s, job);
  for (int it = 0; it < job.ntok * ATTN_KV_HEADS; ++it) {
    const int t = it / ATTN_KV_HEADS, g = it % ATTN_KV_HEADS;
    const int* sel = job.sel + (size_t)it * job.page_stride;
    int lo, hi;
    my_share(job.sel_count[it], core_id, lo, hi);
    for (int i = lo; i < hi; ++i) {
      const int start = sel[i] * KV_PAGE;
      const int n = std::min(KV_PAGE, job.cold_len - start);
      load_block(s, job.store, start, n, g);
      attend_block(s, g, t * kGroup, kGroup, n);
    }
  }
  write_partials(s, job, core_id);
}

}  // namespace

void cpu_attention_cold(const CpuAttnJob& job, int core_id) {
  switch (job.phase) {
    case ColdPhase::Dense:
      return run_dense(job, core_id);
    case ColdPhase::Summarize:
      return run_summarize(job, core_id);
    case ColdPhase::Bound:
      return run_bound(job, core_id);
    case ColdPhase::Select:
      return run_select(job, core_id);
    case ColdPhase::Sparse:
      return run_sparse(job, core_id);
  }
}

}  // namespace qwen38
