// CPU-only checks of the sparse cold attention phases (Summarize, Bound, Select, Sparse)
// against brute force and against the dense phase, on synthetic KV built to hit the edges:
// a K outlier channel, constant pages, all-negative and zero queries, a partial last page,
// an odd last page, and a needle page that must win the selection.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "include/qwen38_common.hpp"
#include "src/kv/kv_format.hpp"
#include "tests/check.hpp"

using namespace qwen38;

namespace {

constexpr int kGroup = ATTN_Q_HEADS / ATTN_KV_HEADS;

uint16_t to_half(float f) {
  return _cvtss_sh(f, 0);
}
float from_half(uint16_t h) {
  return _cvtsh_ss(h);
}

void quantize(const float* x, int8_t* q, uint16_t* s) {
  for (int b = 0; b < ATTN_KV_DIM / KV_QBLOCK; ++b) {
    float amax = 0;
    for (int i = 0; i < KV_QBLOCK; ++i) amax = std::max(amax, std::fabs(x[b * KV_QBLOCK + i]));
    const float d = amax / 127.0f;
    s[b] = to_half(d);
    const float inv = d > 0 ? 1.0f / from_half(s[b]) : 0.0f;
    for (int i = 0; i < KV_QBLOCK; ++i) q[b * KV_QBLOCK + i] = (int8_t)std::lround(std::clamp(x[b * KV_QBLOCK + i] * inv, -127.0f, 127.0f));
  }
}

float k_value(const KvPos& p, int i) {
  return p.k_q[i] * from_half(p.k_s[i / KV_QBLOCK]);
}

struct Fixture {
  std::vector<KvPos> store;
  std::vector<float> q;  // ntok * ATTN_QZ_DIM
  int ntok, cold_len;
};

// Random KV with edge pages: page 1 constant, page 2 a 50x outlier in channel 7 of every head.
Fixture make(int cold_len, int ntok, uint32_t seed, int needle_page = -1) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  Fixture f{std::vector<KvPos>(cold_len), std::vector<float>((size_t)ntok * ATTN_QZ_DIM), ntok, cold_len};
  for (float& x : f.q) x = nd(rng);
  for (int i = 0; i < 256; ++i) f.q[i] = -std::fabs(f.q[i]);                                        // head 0 of token 0: every q_d negative
  if (ntok > 1) std::fill(f.q.begin() + ATTN_QZ_DIM + 512, f.q.begin() + ATTN_QZ_DIM + 768, 0.0f);  // a zero query head
  std::vector<float> k(ATTN_KV_DIM), v(ATTN_KV_DIM);
  for (int p = 0; p < cold_len; ++p) {
    const int page = p / KV_PAGE;
    for (int i = 0; i < ATTN_KV_DIM; ++i) {
      k[i] = page == 1 ? 0.5f : nd(rng);
      v[i] = nd(rng);
    }
    if (page == 2)
      for (int g = 0; g < ATTN_KV_HEADS; ++g) k[g * ATTN_HEAD_DIM + 7] = 50.0f;
    if (page == needle_page)  // K = 3 * q of query head 0 of each group, token 0: the top score by far
      for (int g = 0; g < ATTN_KV_HEADS; ++g)
        for (int d = 0; d < ATTN_HEAD_DIM; ++d) k[g * ATTN_HEAD_DIM + d] = 3.0f * f.q[(size_t)(g * kGroup) * 512 + d];
    quantize(k.data(), f.store[p].k_q, f.store[p].k_s);
    quantize(v.data(), f.store[p].v_q, f.store[p].v_s);
  }
  return f;
}

struct Buffers {
  std::vector<KvPageSummary> pages;
  std::vector<float> bounds;
  std::vector<int> sel, sel_count;
  std::vector<float> out;
  int stride;
  explicit Buffers(int cold_len)
      : pages((cold_len + KV_PAGE - 1) / KV_PAGE),
        bounds((size_t)N_SPEC_DRAFT * ATTN_KV_HEADS * pages.size(), NAN),
        sel(bounds.size(), -1),
        sel_count(N_SPEC_DRAFT * ATTN_KV_HEADS, -1),
        out((size_t)N_SPEC_DRAFT * KV_CPU_PARTS * ATTN_Q_HEADS * ATTN_PART_STRIDE),
        stride((int)pages.size()) {}
};

CpuAttnJob job_for(const Fixture& f, Buffers& b, ColdPhase phase, int budget_pages) {
  CpuAttnJob j;
  j.phase = phase;
  j.store = f.store.data();
  j.q = f.q.data();
  j.out = b.out.data();
  j.ntok = f.ntok;
  j.cold_len = f.cold_len;
  j.pages = b.pages.data();
  j.page_stride = b.stride;
  j.budget_pages = budget_pages;
  j.bounds = b.bounds.data();
  j.sel = b.sel.data();
  j.sel_count = b.sel_count.data();
  j.page_lo = 1;
  j.page_hi = f.cold_len / KV_PAGE;
  return j;
}

void run(CpuAttnJob j) {
  for (int c = 0; c < KV_CPU_PARTS; ++c) cpu_attention_cold(j, c);
}

// Runs Summarize (all full pages) then Bound and Select.
void select(const Fixture& f, Buffers& b, int budget_pages) {
  CpuAttnJob j = job_for(f, b, ColdPhase::Summarize, budget_pages);
  j.page_lo = 0;
  run(j);
  for (ColdPhase p : {ColdPhase::Bound, ColdPhase::Select}) run(job_for(f, b, p, budget_pages));
}

// Merges the 8 partials of (token t, query head h) into the normalized attention output.
std::vector<double> merged(const Buffers& b, int t, int h) {
  double m = -INFINITY;
  for (int c = 0; c < KV_CPU_PARTS; ++c)
    m = std::max(m, (double)b.out[(((size_t)t * KV_CPU_PARTS + c) * ATTN_Q_HEADS + h) * ATTN_PART_STRIDE + ATTN_PART_M]);
  std::vector<double> acc(ATTN_HEAD_DIM, 0.0);
  double l = 0;
  for (int c = 0; c < KV_CPU_PARTS; ++c) {
    const float* p = &b.out[(((size_t)t * KV_CPU_PARTS + c) * ATTN_Q_HEADS + h) * ATTN_PART_STRIDE];
    if (p[ATTN_PART_M] == -INFINITY) continue;
    const double w = std::exp(p[ATTN_PART_M] - m);
    l += p[ATTN_PART_L] * w;
    for (int d = 0; d < ATTN_HEAD_DIM; ++d) acc[d] += p[d] * w;
  }
  for (double& x : acc) x /= l;
  return acc;
}

double max_diff(const Buffers& a, const Buffers& b, int ntok) {
  double worst = 0;
  for (int t = 0; t < ntok; ++t)
    for (int h = 0; h < ATTN_Q_HEADS; ++h) {
      const auto x = merged(a, t, h), y = merged(b, t, h);
      for (int d = 0; d < ATTN_HEAD_DIM; ++d) worst = std::max(worst, std::fabs(x[d] - y[d]));
    }
  return worst;
}

// Every score in a page must be at most the page's bound for that (token, KV head).
void bound_is_upper_bound(int ntok) {
  const Fixture f = make(16 * 40 + 5, ntok, 11 + ntok);
  Buffers b(f.cold_len);
  select(f, b, 4);
  for (int t = 0; t < ntok; ++t)
    for (int g = 0; g < ATTN_KV_HEADS; ++g)
      for (int pg = 1; pg < f.cold_len / KV_PAGE; ++pg) {
        double worst = -INFINITY, scale = 0;
        for (int j = 0; j < kGroup; ++j) {
          const float* q = &f.q[(size_t)t * ATTN_QZ_DIM + (size_t)(g * kGroup + j) * 512];
          for (int p = pg * KV_PAGE; p < (pg + 1) * KV_PAGE; ++p) {
            double s = 0, a = 0;
            for (int d = 0; d < ATTN_HEAD_DIM; ++d) {
              s += (double)q[d] * k_value(f.store[p], g * ATTN_HEAD_DIM + d);
              a += std::fabs((double)q[d] * k_value(f.store[p], g * ATTN_HEAD_DIM + d));
            }
            worst = std::max(worst, s);
            scale = std::max(scale, a);
          }
        }
        const float bound = b.bounds[(size_t)(t * ATTN_KV_HEADS + g) * b.stride + pg];
        CHECK_MSG(bound >= worst - 1e-5 * scale,
                  "ntok " << ntok << " t " << t << " g " << g << " page " << pg << ": bound " << bound << " < true max score " << worst);
      }
}

// The selection is page 0, the top (budget - 1) bounds in position order, then the partial page.
void selection_matches_brute_force(int cold_len, int budget_pages) {
  const Fixture f = make(cold_len, N_SPEC_DRAFT, 7 + cold_len);
  Buffers b(f.cold_len);
  select(f, b, budget_pages);
  const int full = cold_len / KV_PAGE;
  for (int it = 0; it < N_SPEC_DRAFT * ATTN_KV_HEADS; ++it) {
    const float* bd = &b.bounds[(size_t)it * b.stride];
    std::vector<int> want(full - 1);
    for (int i = 0; i < full - 1; ++i) want[i] = i + 1;
    std::stable_sort(want.begin(), want.end(), [bd](int x, int y) { return bd[x] > bd[y]; });
    const int keep = std::min(full - 1, budget_pages - 1);
    const int* sel = &b.sel[(size_t)it * b.stride];
    const int n = b.sel_count[it];
    CHECK_MSG(n == 1 + keep + (cold_len % KV_PAGE ? 1 : 0), "item " << it << ": " << n << " pages selected");
    CHECK(sel[0] == 0);
    if (cold_len % KV_PAGE) CHECK(sel[n - 1] == full);
    float min_kept = INFINITY;
    for (int i = 1; i <= keep; ++i) {
      CHECK(sel[i] >= 1 && sel[i] < full);
      if (i > 1) CHECK_MSG(sel[i] > sel[i - 1], "item " << it << ": selection not in position order");
      min_kept = std::min(min_kept, bd[sel[i]]);
    }
    if (keep < full - 1) CHECK_MSG(min_kept >= bd[want[keep]], "item " << it << ": a page with a higher bound was dropped");
  }
}

// With a budget that keeps every page, Sparse must equal Dense up to bf16 rounding: the two
// split the positions differently, so P is rounded against a different running max.
void full_budget_equals_dense(int cold_len, int ntok) {
  const Fixture f = make(cold_len, ntok, 3 + cold_len + ntok);
  Buffers sparse(f.cold_len), dense(f.cold_len);
  const int all = cold_len / KV_PAGE + 1;
  select(f, sparse, all);
  run(job_for(f, sparse, ColdPhase::Sparse, all));
  run(job_for(f, dense, ColdPhase::Dense, all));
  const double d = max_diff(sparse, dense, ntok);
  CHECK_MSG(d < 5e-3, "cold " << cold_len << " ntok " << ntok << ": sparse with every page differs from dense by " << d);
}

// A needle page whose keys match token 0's queries must be selected with the smallest budget,
// and attending page 0 + needle + tail must nearly equal dense for that token.
void needle_is_found() {
  const int needle = 37, cold_len = 16 * 64 + 9;
  const Fixture f = make(cold_len, 1, 99, needle);
  Buffers sparse(cold_len), dense(cold_len);
  select(f, sparse, 2);
  for (int g = 0; g < ATTN_KV_HEADS; ++g) {
    const int* sel = &sparse.sel[(size_t)g * sparse.stride];
    CHECK_MSG(sparse.sel_count[g] == 3 && sel[1] == needle, "head " << g << ": needle page not selected, got " << sel[1]);
  }
  run(job_for(f, sparse, ColdPhase::Sparse, 2));
  run(job_for(f, dense, ColdPhase::Dense, 2));
  double worst = 0;
  for (int g = 0; g < ATTN_KV_HEADS; ++g) {  // query head 0 of each group is the one the needle matches
    const auto x = merged(sparse, 0, g * kGroup), y = merged(dense, 0, g * kGroup);
    for (int d = 0; d < ATTN_HEAD_DIM; ++d) worst = std::max(worst, std::fabs(x[d] - y[d]));
  }
  CHECK_MSG(worst < 1e-3, "needle head output differs from dense by " << worst);
}

// Summaries must cover exactly the page: rewriting a page's K and summarizing it again changes
// its bound, and the other pages' summaries stay as they were.
void resummarize_after_rewrite() {
  Fixture f = make(16 * 8, 1, 5);
  Buffers b(f.cold_len);
  select(f, b, 2);
  const std::vector<KvPageSummary> before = b.pages;
  std::vector<float> k(ATTN_KV_DIM, -9.0f);
  for (int p = 3 * KV_PAGE; p < 4 * KV_PAGE; ++p) quantize(k.data(), f.store[p].k_q, f.store[p].k_s);
  CpuAttnJob j = job_for(f, b, ColdPhase::Summarize, 2);
  j.page_lo = 3;
  run(j);
  CHECK(from_half(b.pages[3].kmax[0]) <= -8.9f && from_half(b.pages[3].kmin[0]) >= -9.1f);
  for (int pg = 0; pg < 8; ++pg)
    if (pg != 3) CHECK(std::memcmp(&b.pages[pg], &before[pg], sizeof(KvPageSummary)) == 0);
}

}  // namespace

int main() {
  bound_is_upper_bound(1);
  bound_is_upper_bound(N_SPEC_DRAFT);
  selection_matches_brute_force(16 * 50, 8);       // no partial page
  selection_matches_brute_force(16 * 50 + 1, 8);   // a 1-position partial page
  selection_matches_brute_force(16 * 50 + 15, 2);  // budget is only the sink plus one page
  selection_matches_brute_force(16 * 3 + 4, 64);   // budget larger than the candidates
  full_budget_equals_dense(16 * 30, 1);
  full_budget_equals_dense(16 * 30 + 7, N_SPEC_DRAFT);  // odd partial page: V pad path
  full_budget_equals_dense(16 * 2 + 1, 3);
  needle_is_found();
  resummarize_after_rewrite();
  return qwen38_test::finish();
}
