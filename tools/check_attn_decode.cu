// Standalone numeric check for the full-attention path (no weights needed).
// Feeds deterministic inputs through cuda_attn_process_q_k_kernel and KvCache::attend
// and compares against a plain fp32 CPU implementation of the HF Qwen3Next math:
// QK norms (1+w), partial RoPE pairing, GQA mapping, causal softmax, sigmoid gate.
// Also checks the tiering: the same quantized data attended through a VRAM window
// that is smaller than the context (CPU cold range plus GPU hot range, merged) must
// match a window that holds everything, within the bf16 rounding of the CPU tier.

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "../include/qwen38_attn_kernels.cuh"
#include "../src/kv/kv_cache.hpp"

using namespace qwen38;  // needed by the file-scope CPU helpers below

#define CUDA_CHECK(call)                                                                                  \
  do {                                                                                                    \
    cudaError_t err = call;                                                                               \
    if (err != cudaSuccess) {                                                                             \
      fprintf(stderr, "\n[FATAL CUDA ERROR] %s:%d -> %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
      exit(1);                                                                                            \
    }                                                                                                     \
  } while (0)

static float rnd(int i) {
  return std::sin((float)(i + 1) * 12.9898f) * 43758.5453f - (int)(std::sin((float)(i + 1) * 12.9898f) * 43758.5453f) - 0.5f;
}

template <int N>
static void rotary(int pos, const float* in, float* out) {
  // norm = identity here; caller passes (normed) values. Pure HF rotate-half
  // on the first ROPE_DIM dims: pair (i, i+32) with freq theta^(-2i/64).
  float work[N];
  for (int d = 0; d < N; ++d) work[d] = in[d];
  for (int d = 0; d < ROPE_DIM; ++d) {
    int half_d = d % 32;
    float freq = 1.0f / std::pow(ROPE_THETA, (float)(2 * half_d) / (float)ROPE_DIM);
    float angle = (float)pos * freq;
    float c = std::cos(angle), s = std::sin(angle);
    if (d < 32)
      out[d] = work[d] * c - work[d + 32] * s;
    else
      out[d] = work[d] * c + work[d - 32] * s;
  }
  for (int d = ROPE_DIM; d < N; ++d) out[d] = work[d];
}

template <int N>
static void qk_norm_rope(int pos, const float* raw, const float* norm_w, float* out) {
  float sq = 0.0f;
  for (int d = 0; d < N; ++d) sq += raw[d] * raw[d];
  float rms = 1.0f / std::sqrt(sq / (float)N + RMS_NORM_EPS);
  float normed[N];
  for (int d = 0; d < N; ++d) normed[d] = raw[d] * rms * (1.0f + norm_w[d]);
  rotary<N>(pos, normed, out);
}

int main() {
  using namespace qwen38;
  constexpr int NPOS = 300;
  printf("=== KV cache + attention numeric check (positions = %d) ===\n", NPOS);

  std::vector<float> h_qn(ATTN_HEAD_DIM), h_kn(ATTN_HEAD_DIM);
  std::vector<std::vector<float>> h_kraw(NPOS, std::vector<float>(ATTN_KV_DIM));
  std::vector<std::vector<float>> h_vraw(NPOS, std::vector<float>(ATTN_KV_DIM));
  std::vector<std::vector<float>> h_qz(NPOS, std::vector<float>(ATTN_QZ_DIM));
  for (int d = 0; d < ATTN_HEAD_DIM; ++d) {
    h_qn[d] = rnd(d + 777) * 0.4f;
    h_kn[d] = rnd(d + 555) * 0.4f;
  }
  for (int t = 0; t < NPOS; ++t) {
    for (int i = 0; i < ATTN_QZ_DIM; ++i) h_qz[t][i] = rnd(i + 31 * t + 5) * 3.0f;  // sharp softmax
    for (int i = 0; i < ATTN_KV_DIM; ++i) {
      h_kraw[t][i] = rnd(i + 10000 * t + 1) * 4.0f;
      h_vraw[t][i] = rnd(i + 10000 * t + 2) * 2.0f;
    }
  }

  std::vector<std::vector<float>> ref_k(NPOS, std::vector<float>(ATTN_KV_DIM));
  for (int t = 0; t < NPOS; ++t)
    for (int kvh = 0; kvh < ATTN_KV_HEADS; ++kvh)
      qk_norm_rope<ATTN_HEAD_DIM>(t, &h_kraw[t][kvh * ATTN_HEAD_DIM], h_kn.data(), &ref_k[t][kvh * ATTN_HEAD_DIM]);

  auto reference = [&](int pos, std::vector<float>& out) {
    out.assign(ATTN_Q_DIM, 0.0f);
    for (int h = 0; h < ATTN_Q_HEADS; ++h) {
      const int kvh = h / (ATTN_Q_HEADS / ATTN_KV_HEADS);
      float q_final[ATTN_HEAD_DIM];
      qk_norm_rope<ATTN_HEAD_DIM>(pos, &h_qz[pos][h * 512], h_qn.data(), q_final);
      std::vector<double> s(pos + 1);
      double m = -1e30;
      for (int t = 0; t <= pos; ++t) {
        double dot = 0.0;
        for (int d = 0; d < ATTN_HEAD_DIM; ++d) dot += q_final[d] * ref_k[t][kvh * ATTN_HEAD_DIM + d];
        s[t] = dot * 0.0625;
        m = std::max(m, s[t]);
      }
      double L = 0.0;
      for (int t = 0; t <= pos; ++t) L += std::exp(s[t] - m);
      for (int d = 0; d < ATTN_HEAD_DIM; ++d) {
        double acc = 0.0;
        for (int t = 0; t <= pos; ++t) acc += std::exp(s[t] - m) / L * h_vraw[t][kvh * ATTN_HEAD_DIM + d];
        const double gate = 1.0 / (1.0 + std::exp(-(double)h_qz[pos][h * 512 + ATTN_HEAD_DIM + d]));
        out[h * ATTN_HEAD_DIM + d] = (float)(acc * gate);
      }
    }
  };

  float *d_qn, *d_kn, *d_kraw, *d_vraw;
  CUDA_CHECK(cudaMalloc(&d_qn, ATTN_HEAD_DIM * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_kn, ATTN_HEAD_DIM * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_kraw, ATTN_KV_DIM * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_vraw, ATTN_KV_DIM * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_qn, h_qn.data(), ATTN_HEAD_DIM * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_kn, h_kn.data(), ATTN_HEAD_DIM * sizeof(float), cudaMemcpyHostToDevice));
  float* d_qz[N_SPEC_DRAFT];
  float* d_out[N_SPEC_DRAFT];
  for (int t = 0; t < N_SPEC_DRAFT; ++t) {
    CUDA_CHECK(cudaMalloc(&d_qz[t], ATTN_QZ_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out[t], ATTN_Q_DIM * sizeof(float)));
  }

  // Runs `ntok` positions starting at `first` through a cache with the given window.
  // Positions < first are written first (their q is discarded, like prefill).
  int cpu_jobs = 0;
  auto run = [&](int window, int first, int ntok, std::vector<std::vector<float>>& out) {
    KvCache kv({NPOS, window}, [&](const CpuAttnJob& job) {
      ++cpu_jobs;
      for (int c = 0; c < KV_CPU_PARTS; ++c) cpu_attention_cold(job, c);
    });
    for (int t = 0; t < first + ntok; ++t) {
      const bool is_query = t >= first;
      float* qz = is_query ? d_qz[t - first] : d_qz[0];
      CUDA_CHECK(cudaMemcpy(qz, h_qz[t].data(), ATTN_QZ_DIM * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_kraw, h_kraw[t].data(), ATTN_KV_DIM * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_vraw, h_vraw[t].data(), ATTN_KV_DIM * sizeof(float), cudaMemcpyHostToDevice));
      cuda_attn_process_q_k_kernel<<<24, 256>>>(qz, d_kraw, d_vraw, d_qn, d_kn, kv.ring_layer(0), kv.ring_size(), t, 0, 0, true);
      if (!is_query) {
        float* q1[1] = {qz};
        float* o1[1] = {d_out[0]};
        const int p1[1] = {t};
        kv.attend(0, 0, 1, p1, q1, o1);  // fills the host store like a real prefill step
      }
    }
    int pos[N_SPEC_DRAFT];
    for (int t = 0; t < ntok; ++t) pos[t] = first + t;
    kv.attend(0, 0, ntok, pos, d_qz, d_out);
    CUDA_CHECK(cudaDeviceSynchronize());
    out.assign(ntok, std::vector<float>(ATTN_Q_DIM));
    for (int t = 0; t < ntok; ++t) CUDA_CHECK(cudaMemcpy(out[t].data(), d_out[t], ATTN_Q_DIM * sizeof(float), cudaMemcpyDeviceToHost));
  };

  struct Case {
    int window, first, ntok;
  };
  // window 400 holds all 300 positions; the others force a cold range of various
  // sizes, including exactly 0 and exactly 1 position, and a batch straddling the edge.
  // 2 * N is the smallest window KvCache accepts.
  constexpr int N = N_SPEC_DRAFT, F = NPOS - 1 - N;
  const Case cases[] = {
      {400, F, N}, {400, 0, 1},      {400, 1, N - 1},   {F + 1, F, N},     {F, F, N},          {F - 1, F, N},   {F - 2, F, N},
      {64, F, N},  {64, 150, N - 1}, {64, NPOS - 1, 1}, {2 * N + 3, F, N}, {2 * N + 3, 10, N}, {2 * N, 120, 1},
  };
  bool ok = true;
  std::vector<std::vector<float>> got, base;
  for (const Case& c : cases) {
    run(c.window, c.first, c.ntok, got);
    run(400, c.first, c.ntok, base);
    double worst_ref = 0.0, worst_tier = 0.0;
    for (int t = 0; t < c.ntok; ++t) {
      std::vector<float> ref;
      reference(c.first + t, ref);
      for (int i = 0; i < ATTN_Q_DIM; ++i) {
        worst_ref = std::max(worst_ref, (double)std::fabs(got[t][i] - ref[i]));
        worst_tier = std::max(worst_tier, (double)std::fabs(got[t][i] - base[t][i]));
      }
    }
    const bool pass = worst_ref < 2e-2 && worst_tier < 5e-3;  // the CPU tier rounds Q, K, V and P to bf16
    ok &= pass;
    printf("window %3d first %3d ntok %d: max |vs fp32 ref| %.2e, max |vs full window| %.2e  %s\n", c.window, c.first, c.ntok, worst_ref,
           worst_tier, pass ? "ok" : "FAIL");
  }
  // Sparse cold attention: rewriting the positions (a cache MISS that prefills again) must drop the
  // page summaries of the old data, so the result equals a fresh cache that only saw the new data.
  {
    std::vector<std::vector<float>> k2(NPOS, std::vector<float>(ATTN_KV_DIM)), v2 = k2;
    for (int t = 0; t < NPOS; ++t)
      for (int i = 0; i < ATTN_KV_DIM; ++i) {
        k2[t][i] = rnd(i + 10000 * t + 3) * 4.0f;
        v2[t][i] = rnd(i + 10000 * t + 4) * 2.0f;
      }
    constexpr int kWindow = 2 * N, kBudget = 3 * KV_PAGE;
    auto write = [&](KvCache& kv, const std::vector<std::vector<float>>& K, const std::vector<std::vector<float>>& V, int upto) {
      for (int t = 0; t < upto; ++t) {
        CUDA_CHECK(cudaMemcpy(d_qz[0], h_qz[t].data(), ATTN_QZ_DIM * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kraw, K[t].data(), ATTN_KV_DIM * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vraw, V[t].data(), ATTN_KV_DIM * sizeof(float), cudaMemcpyHostToDevice));
        cuda_attn_process_q_k_kernel<<<24, 256>>>(d_qz[0], d_kraw, d_vraw, d_qn, d_kn, kv.ring_layer(0), kv.ring_size(), t, 0, 0, true);
        float* q1[1] = {d_qz[0]};
        float* o1[1] = {d_out[0]};
        const int p1[1] = {t};
        kv.attend(0, 0, 1, p1, q1, o1);
      }
    };
    auto query = [&](KvCache& kv, std::vector<std::vector<float>>& out) {
      int pos[N_SPEC_DRAFT];
      for (int t = 0; t < N; ++t) {
        pos[t] = F + t;
        CUDA_CHECK(cudaMemcpy(d_qz[t], h_qz[F + t].data(), ATTN_QZ_DIM * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kraw, k2[F + t].data(), ATTN_KV_DIM * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vraw, v2[F + t].data(), ATTN_KV_DIM * sizeof(float), cudaMemcpyHostToDevice));
        cuda_attn_process_q_k_kernel<<<24, 256>>>(d_qz[t], d_kraw, d_vraw, d_qn, d_kn, kv.ring_layer(0), kv.ring_size(), F + t, 0, 0, true);
      }
      kv.attend(0, 0, N, pos, d_qz, d_out);
      CUDA_CHECK(cudaDeviceSynchronize());
      out.assign(N, std::vector<float>(ATTN_Q_DIM));
      for (int t = 0; t < N; ++t) CUDA_CHECK(cudaMemcpy(out[t].data(), d_out[t], ATTN_Q_DIM * sizeof(float), cudaMemcpyDeviceToHost));
    };
    auto runner = [&](const CpuAttnJob& job) {
      for (int c = 0; c < KV_CPU_PARTS; ++c) cpu_attention_cold(job, c);
    };
    std::vector<std::vector<float>> rewritten, fresh;
    {
      KvCache kv({NPOS, kWindow, kBudget}, runner);
      write(kv, h_kraw, h_vraw, F);
      write(kv, k2, v2, F);
      query(kv, rewritten);
    }
    {
      KvCache kv({NPOS, kWindow, kBudget}, runner);
      write(kv, k2, v2, F);
      query(kv, fresh);
    }
    bool same = true;
    for (int t = 0; t < N; ++t) same &= std::memcmp(rewritten[t].data(), fresh[t].data(), ATTN_Q_DIM * sizeof(float)) == 0;
    ok &= same;
    printf("sparse budget %d, window %d: rewrite then attend equals a fresh cache: %s\n", kBudget, kWindow, same ? "ok" : "FAIL");
  }
  printf("cpu cold jobs run: %d\n", cpu_jobs);
  printf("%s (fp32 ref tolerance 2e-2 for int8 KV; tier equality 5e-3 for the bf16 CPU tier)\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
