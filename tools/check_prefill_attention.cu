// Numeric check for batched prefill attention (src/prefill) against single-token
// KvCache::attend, which tools/check_attn_decode verifies against an fp32 CPU reference.
// A reference cache with a window that holds every position gives the expected outputs;
// the cache under test has a small window, so earlier positions are streamed from
// the host store in several chunks and merged with the ring part. Needs no model files.
#include <cmath>
#include <cstdio>
#include <vector>

#include "../include/qwen38_attn_kernels.cuh"
#include "../src/prefill/prefill_attention.hpp"

using namespace qwen38;

#define CUDA_CHECK(call)                                                                                  \
  do {                                                                                                    \
    cudaError_t err = call;                                                                               \
    if (err != cudaSuccess) {                                                                             \
      fprintf(stderr, "\n[FATAL CUDA ERROR] %s:%d -> %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
      exit(1);                                                                                            \
    }                                                                                                     \
  } while (0)

static float rnd(uint32_t i) {
  uint32_t h = i * 2654435761u;
  h ^= h >> 15;
  h *= 2246822519u;
  h ^= h >> 13;
  return (float)(h & 0xFFFFFF) / (float)0x7FFFFF - 1.0f;
}

constexpr int NPOS = 700;

int main() {
  std::vector<float> qn(ATTN_HEAD_DIM), kn(ATTN_HEAD_DIM);
  for (int d = 0; d < ATTN_HEAD_DIM; ++d) {
    qn[d] = rnd(d + 11) * 0.4f;
    kn[d] = rnd(d + 22) * 0.4f;
  }
  std::vector<float> qz((size_t)NPOS * ATTN_QZ_DIM), kraw((size_t)NPOS * ATTN_KV_DIM), vraw((size_t)NPOS * ATTN_KV_DIM);
  for (size_t i = 0; i < qz.size(); ++i) qz[i] = rnd(i + 5) * 3.0f;
  for (size_t i = 0; i < kraw.size(); ++i) {
    kraw[i] = rnd(i + 777777) * 4.0f;
    vraw[i] = rnd(i + 999999) * 2.0f;
  }
  float *d_qn, *d_kn, *d_qz, *d_kraw, *d_vraw, *d_ref_out;
  CUDA_CHECK(cudaMalloc(&d_qn, ATTN_HEAD_DIM * 4));
  CUDA_CHECK(cudaMalloc(&d_kn, ATTN_HEAD_DIM * 4));
  CUDA_CHECK(cudaMalloc(&d_qz, qz.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_kraw, kraw.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_vraw, vraw.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_ref_out, ATTN_Q_DIM * 4));
  CUDA_CHECK(cudaMemcpy(d_qn, qn.data(), ATTN_HEAD_DIM * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_kn, kn.data(), ATTN_HEAD_DIM * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_qz, qz.data(), qz.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_kraw, kraw.data(), kraw.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_vraw, vraw.data(), vraw.size() * 4, cudaMemcpyHostToDevice));

  // Reference: a cache whose ring holds everything, filled and queried one token at a time.
  KvCache ref({NPOS, NPOS}, [](const CpuAttnJob&) {});
  // Process all queries (norm+RoPE in place) and fill K/V for every position.
  cuda_attn_process_q_k_kernel<<<dim3(24, NPOS), 256>>>(d_qz, d_kraw, d_vraw, d_qn, d_kn, ref.ring_layer(0), ref.ring_size(), 0,
                                                        ATTN_QZ_DIM, ATTN_KV_DIM, true);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<float> ref_out_all((size_t)NPOS * ATTN_Q_DIM);
  for (int p = 0; p < NPOS; ++p) {
    float* q1[1] = {d_qz + (size_t)p * ATTN_QZ_DIM};
    float* o1[1] = {d_ref_out};
    ref.attend(0, 0, 1, &p, q1, o1);
    CUDA_CHECK(cudaMemcpy(&ref_out_all[(size_t)p * ATTN_Q_DIM], d_ref_out, ATTN_Q_DIM * 4, cudaMemcpyDeviceToHost));
  }

  // Under test: processed queries are identical (same kernel); K/V go to a small-window cache chunk by chunk.
  struct Case {
    int window, batch, chunk;
  };
  const Case cases[] = {{1024, 700, 4096}, {64, 40, 32}, {64, 61, 64}, {100, 100, 48}, {300, 128, 4096}, {37, 37, 16}};
  bool ok = true;
  for (const Case& c : cases) {
    KvCache kv({NPOS, c.window}, [](const CpuAttnJob&) {});
    float* d_acc;  // the output accumulator the attention borrows
    CUDA_CHECK(cudaMalloc(&d_acc, (size_t)c.batch * ATTN_Q_HEADS * ATTN_HEAD_DIM * sizeof(float)));
    void* d_kvh;  // fp16 K/V scratch, small so that ranges split
    CUDA_CHECK(cudaMalloc(&d_kvh, (size_t)1000 * 4096));
    PrefillAttention pa(c.batch, c.chunk, d_acc, d_kvh, (size_t)1000 * 4096);
    __half* d_out;
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)c.batch * ATTN_Q_DIM * 2));
    double worst = 0, ref_rms = 0;
    for (int p0 = 0; p0 < NPOS; p0 += c.batch) {
      const int n = std::min(c.batch, NPOS - p0);
      // K/V of this batch into the ring (queries were already processed above).
      cuda_attn_process_q_k_kernel<<<dim3(24, n), 256>>>(nullptr, d_kraw + (size_t)p0 * ATTN_KV_DIM, d_vraw + (size_t)p0 * ATTN_KV_DIM,
                                                         d_qn, d_kn, kv.ring_layer(0), kv.ring_size(), p0, 0, ATTN_KV_DIM, false);
      kv.write_through(0, 0, p0, n);
      pa.run(0, kv, 0, d_qz + (size_t)p0 * ATTN_QZ_DIM, n, p0, d_out);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<__half> got((size_t)n * ATTN_Q_DIM);
      CUDA_CHECK(cudaMemcpy(got.data(), d_out, got.size() * 2, cudaMemcpyDeviceToHost));
      for (int t = 0; t < n; ++t)
        for (int i = 0; i < ATTN_Q_DIM; ++i) {
          const double want = ref_out_all[(size_t)(p0 + t) * ATTN_Q_DIM + i];
          worst = std::max(worst, std::fabs((double)__half2float(got[(size_t)t * ATTN_Q_DIM + i]) - want));
          ref_rms += want * want;
        }
    }
    ref_rms = std::sqrt(ref_rms / ((double)NPOS * ATTN_Q_DIM));
    const bool pass = worst < 4e-3 + 4e-3 * ref_rms;
    ok &= pass;
    printf("window %4d batch %3d chunk %4d: max |prefill - decode| %.2e (ref rms %.2e)  %s\n", c.window, c.batch, c.chunk, worst, ref_rms,
           pass ? "ok" : "FAIL");
    cudaFree(d_out);
  }
  printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
