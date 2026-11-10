// Cold attention cost versus depth, on fake KV data. Times the CPU scan (cpu_attention_cold on 8 pinned
// threads, against raw read speed) and PrefillAttention::run with a 512-token batch. Needs no model files.
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#include "../include/qwen38_attn_kernels.cuh"
#include "../src/prefill/prefill_attention.hpp"

using namespace qwen38;

#define CK(call)                                                                     \
  do {                                                                               \
    cudaError_t e = (call);                                                          \
    if (e != cudaSuccess) {                                                          \
      fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
      exit(1);                                                                       \
    }                                                                                \
  } while (0)

static double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <class F>
static void run8(F f) {
  std::vector<std::thread> th;
  for (int c = 0; c < 8; ++c) {
    th.emplace_back([=] {
      cpu_set_t s;
      CPU_ZERO(&s);
      CPU_SET(c, &s);
      pthread_setaffinity_np(pthread_self(), sizeof(s), &s);
      f(c);
    });
  }
  for (auto& t : th) t.join();
}

int main(int argc, char** argv) {
  const int max_pos = 262144;
  KvCache kv({max_pos, 8192}, [](const CpuAttnJob&) {});
  KvPos* host = const_cast<KvPos*>(kv.host_layer(0));
  std::vector<KvPos> pattern(4096);
  uint32_t x = 12345;
  for (auto& p : pattern) {
    for (int i = 0; i < 1024; ++i) {
      x = x * 1664525u + 1013904223u;
      p.k_q[i] = (int8_t)(x >> 24);
      x = x * 1664525u + 1013904223u;
      p.v_q[i] = (int8_t)(x >> 24);
    }
    for (int i = 0; i < 32; ++i) {
      p.k_s[i] = 0x2500;
      p.v_s[i] = 0x2500;
    }
  }
  for (int i = 0; i < max_pos; i += 4096) std::memcpy(host + i, pattern.data(), 4096 * sizeof(KvPos));

  std::vector<float> q(N_SPEC_DRAFT * ATTN_QZ_DIM);
  for (size_t i = 0; i < q.size(); ++i) {
    x = x * 1664525u + 1013904223u;
    q[i] = ((x >> 8) & 0xFFFF) / 32768.0f - 1.0f;
  }
  std::vector<float> out((size_t)N_SPEC_DRAFT * 8 * ATTN_Q_HEADS * ATTN_PART_STRIDE, 0.f);

  printf("== CPU cold attention, 8 pinned threads, one layer ==\n");
  printf("%8s %5s %9s %9s %9s %9s\n", "cold", "ntok", "attn ms", "GB/s", "read ms", "read GB/s");
  for (int cold : {16384, 65536, 131072, 262144 - 8}) {
    for (int ntok : {1, N_SPEC_DRAFT}) {
      CpuAttnJob job;
      job.store = host;
      job.q = q.data();
      job.out = out.data();
      job.ntok = ntok;
      job.cold_len = cold;
      double best = 1e30;
      for (int r = 0; r < 5; ++r) {
        double t0 = now_ms();
        run8([&](int c) { cpu_attention_cold(job, c); });
        best = std::min(best, now_ms() - t0);
      }
      volatile float sink = 0;
      double bestr = 1e30;
      const size_t bytes = (size_t)cold * sizeof(KvPos);
      for (int r = 0; r < 5; ++r) {
        double t0 = now_ms();
        run8([&](int c) {
          const size_t per = bytes / 8;
          const char* p = reinterpret_cast<const char*>(host) + c * per;
          __m512i acc = _mm512_setzero_si512();
          for (size_t o = 0; o + 64 <= per; o += 64) acc = _mm512_add_epi32(acc, _mm512_load_si512(p + o));
          if (_mm512_reduce_add_epi32(acc) == 0x7fffffff) sink = 1;
        });
        bestr = std::min(bestr, now_ms() - t0);
      }
      printf("%8d %5d %9.2f %9.1f %9.2f %9.1f\n", cold, ntok, best, bytes / best / 1e6, bestr, bytes / bestr / 1e6);
    }
  }

  printf("== GPU prefill attention, n=512 tokens, one layer ==\n");
  const int n = 512;
  float* d_acc;  // the output accumulator the attention borrows
  CK(cudaMalloc(&d_acc, (size_t)n * ATTN_Q_HEADS * ATTN_HEAD_DIM * sizeof(float)));
  void* d_kvh;  // fp16 K/V scratch, as prefill gives it (2048 x 17408 bytes)
  CK(cudaMalloc(&d_kvh, (size_t)2048 * 17408));
  PrefillAttention pa(n, 4096, d_acc, d_kvh, (size_t)2048 * 17408);
  std::vector<KvPos> ringfill(kv.ring_size());
  for (int i = 0; i < kv.ring_size(); ++i) ringfill[i] = pattern[i % 4096];
  CK(cudaMemcpy(kv.ring_layer(0), ringfill.data(), ringfill.size() * sizeof(KvPos), cudaMemcpyHostToDevice));
  float* d_qz;
  __half* d_out;
  CK(cudaMalloc(&d_qz, (size_t)n * ATTN_QZ_DIM * 4));
  CK(cudaMalloc(&d_out, (size_t)n * ATTN_Q_DIM * 2));
  std::vector<float> hq((size_t)n * ATTN_QZ_DIM);
  for (auto& v : hq) {
    x = x * 1664525u + 1013904223u;
    v = ((x >> 8) & 0xFFFF) / 32768.0f - 1.0f;
  }
  CK(cudaMemcpy(d_qz, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
  cudaStream_t s;
  CK(cudaStreamCreate(&s));
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));
  void* pin;
  CK(cudaHostAlloc(&pin, (size_t)max_pos * sizeof(KvPos), cudaHostAllocDefault));
  void* dev;
  CK(cudaMalloc(&dev, (size_t)max_pos * sizeof(KvPos) / 8));
  printf("%8s %10s %12s %10s %12s\n", "p0", "run ms", "ms/token/16L", "copy ms", "copy GB/s");
  for (int p0 : {0, 8192, 32768, 65536, 131072, 262144 - n}) {
    for (int w = 0; w < 2; ++w) pa.run(s, kv, 0, d_qz, n, p0, d_out);
    CK(cudaStreamSynchronize(s));
    float best = 1e30f;
    for (int r = 0; r < 4; ++r) {
      CK(cudaEventRecord(e0, s));
      pa.run(s, kv, 0, d_qz, n, p0, d_out);
      CK(cudaEventRecord(e1, s));
      CK(cudaEventSynchronize(e1));
      float ms;
      CK(cudaEventElapsedTime(&ms, e0, e1));
      best = std::min(best, ms);
    }
    const size_t cb = (size_t)std::max(0, p0 + n - kv.ring_size()) * sizeof(KvPos);
    double copy_ms = 0;
    if (cb) {
      const size_t chunk = (size_t)4096 * sizeof(KvPos);
      CK(cudaEventRecord(e0, s));
      for (size_t o = 0; o < cb; o += chunk)
        CK(cudaMemcpyAsync(dev, host + o / sizeof(KvPos), std::min(chunk, cb - o), cudaMemcpyHostToDevice, s));
      CK(cudaEventRecord(e1, s));
      CK(cudaEventSynchronize(e1));
      float ms;
      CK(cudaEventElapsedTime(&ms, e0, e1));
      copy_ms = ms;
    }
    printf("%8d %10.2f %12.3f %10.2f %12.1f\n", p0, best, best * 16 / n, copy_ms, copy_ms > 0 ? cb / copy_ms / 1e6 : 0.0);
  }
  return 0;
}
