// Numeric check for the prefill GEMM (src/prefill/gemm_qw.cuh) against a CPU
// matmul over dequantized weights, for Q4_K and Q5_K whatever the build quant. Sizes are deliberately not multiples of the
// 64-row / 128-token tiles so the edge handling runs. Needs no model files.
#include <cmath>
#include <cstdio>
#include <vector>

#include "../src/prefill/gemm_qw.cuh"
#include "repack_common.hpp"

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

static uint16_t to_bf16(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  return (uint16_t)((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}

template <class B>
struct Mat {
  std::vector<B> q;
  std::vector<float> dq;  // [rows][cols]
  int rows, cols;
};

template <class B>
static Mat<B> make_mat(int rows, int cols, uint32_t seed) {
  Mat<B> m;
  m.rows = rows;
  m.cols = cols;
  std::vector<uint16_t> bf((size_t)rows * cols);
  for (size_t i = 0; i < bf.size(); ++i) bf[i] = to_bf16(rnd(seed * 7919u + (uint32_t)i) * 0.3f + 0.05f * rnd(i / 256));
  m.q.resize((size_t)rows * (cols / QK_K));
  quantize_matrix_bf16_to_qw(bf.data(), rows, cols, m.q.data());
  m.dq.resize((size_t)rows * cols);
  for (size_t b = 0; b < m.q.size(); ++b) dequantize_block(&m.q[b], &m.dq[b * QK_K]);
  return m;
}

template <typename T>
static T* to_device(const std::vector<T>& v) {
  T* d;
  CUDA_CHECK(cudaMalloc(&d, v.size() * sizeof(T)));
  CUDA_CHECK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return d;
}

static const char* g_quant = "";

static bool compare(const char* name, const std::vector<float>& got, const std::vector<double>& ref) {
  // fp16 inputs and (for silu*mul) fp16 output: allow 2e-3 of the rms plus 1e-3 relative per element.
  double worst = 0, rms = 0;
  for (size_t i = 0; i < ref.size(); ++i) rms += ref[i] * ref[i];
  rms = std::sqrt(rms / ref.size());
  bool ok = rms > 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double err = std::fabs(got[i] - ref[i]);
    worst = std::max(worst, err);
    if (err > 2e-3 * rms + 1e-3 * std::fabs(ref[i])) ok = false;
  }
  printf("%s %-34s max abs err %.3e, ref rms %.3e  %s\n", g_quant, name, worst, rms, ok ? "ok" : "FAIL");
  return ok;
}

template <class B>
static bool run_checks(const char* quant) {
  g_quant = quant;
  using QM = QwMatrixOf<B>;
  constexpr int T = 150, K = 512, N = 200;
  std::vector<float> x((size_t)T * K);
  std::vector<__half> xh(x.size());
  for (size_t i = 0; i < x.size(); ++i) {
    xh[i] = __float2half(rnd(i + 99) * 2.0f);
    x[i] = __half2float(xh[i]);
  }
  __half* d_x = to_device(xh);
  bool ok = true;

  // Standard layout, store and add.
  Mat<B> w = make_mat<B>(N, K, 1);
  B* d_w = to_device(w.q);
  std::vector<double> ref((size_t)T * N);
  for (int t = 0; t < T; ++t)
    for (int n = 0; n < N; ++n) {
      double a = 0;
      for (int k = 0; k < K; ++k) a += (double)x[(size_t)t * K + k] * w.dq[(size_t)n * K + k];
      ref[(size_t)t * N + n] = a;
    }
  float* d_out;
  CUDA_CHECK(cudaMalloc(&d_out, (size_t)T * N * sizeof(float)));
  std::vector<float> got((size_t)T * N);
  QM mw{d_w, K / QK_K};
  launch_gemm_qw<GemmEpilogue::StoreF32, false>(0, d_x, K, K, T, mw, mw, N, d_out, N);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost));
  ok &= compare("standard store", got, ref);

  launch_gemm_qw<GemmEpilogue::AddF32, false>(0, d_x, K, K, T, mw, mw, N, d_out, N);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost));
  std::vector<double> ref2(ref.size());
  for (size_t i = 0; i < ref.size(); ++i) ref2[i] = 2 * ref[i];
  ok &= compare("standard add (2x)", got, ref2);

  // Dual silu*mul from packet-style rows: two matrices interleaved, 2*K/256 blocks per row pair.
  Mat<B> wa = make_mat<B>(N, K, 2), wb = make_mat<B>(N, K, 3);
  const int bpr = K / QK_K;
  std::vector<B> inter((size_t)N * 2 * bpr);
  for (int n = 0; n < N; ++n)
    for (int b = 0; b < bpr; ++b) {
      inter[((size_t)n * 2) * bpr + b] = wa.q[(size_t)n * bpr + b];
      inter[((size_t)n * 2 + 1) * bpr + b] = wb.q[(size_t)n * bpr + b];
    }
  B* d_inter = to_device(inter);
  __half* d_mid;
  CUDA_CHECK(cudaMalloc(&d_mid, (size_t)T * N * sizeof(__half)));
  QM ma{d_inter, 2 * bpr}, mb{d_inter + bpr, 2 * bpr};
  launch_gemm_qw<GemmEpilogue::SiluMulF16, false>(0, d_x, K, K, T, ma, mb, N, d_mid, N);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<__half> midh((size_t)T * N);
  CUDA_CHECK(cudaMemcpy(midh.data(), d_mid, midh.size() * 2, cudaMemcpyDeviceToHost));
  std::vector<double> ref3(ref.size());
  for (int t = 0; t < T; ++t)
    for (int n = 0; n < N; ++n) {
      double g = 0, u = 0;
      for (int k = 0; k < K; ++k) {
        g += (double)x[(size_t)t * K + k] * wa.dq[(size_t)n * K + k];
        u += (double)x[(size_t)t * K + k] * wb.dq[(size_t)n * K + k];
      }
      ref3[(size_t)t * N + n] = g / (1.0 + std::exp(-g)) * u;
    }
  for (size_t i = 0; i < got.size(); ++i) got[i] = __half2float(midh[i]);
  ok &= compare("dual silu*mul, strided rows", got, ref3);

  // Transposed layout: Wt is [K rows][N cols] quantized along N. N must be a multiple of 256.
  constexpr int NT = 512;
  Mat<B> wt = make_mat<B>(K, NT, 4);
  B* d_wt = to_device(wt.q);
  std::vector<double> ref4((size_t)T * NT);
  for (int t = 0; t < T; ++t)
    for (int n = 0; n < NT; ++n) {
      double a = 0;
      for (int k = 0; k < K; ++k) a += (double)x[(size_t)t * K + k] * wt.dq[(size_t)k * NT + n];
      ref4[(size_t)t * NT + n] = a;
    }
  float* d_out2;
  CUDA_CHECK(cudaMalloc(&d_out2, (size_t)T * NT * sizeof(float)));
  std::vector<float> got2((size_t)T * NT);
  QM mt{d_wt, NT / QK_K};
  launch_gemm_qw<GemmEpilogue::StoreF32, true>(0, d_x, K, K, T, mt, mt, NT, d_out2, NT);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(got2.data(), d_out2, got2.size() * 4, cudaMemcpyDeviceToHost));
  ok &= compare("transposed store", got2, ref4);

  // One token, and a token count that leaves the last tile nearly empty.
  launch_gemm_qw<GemmEpilogue::StoreF32, false>(0, d_x, K, K, 1, mw, mw, N, d_out, N);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(got.data(), d_out, N * 4, cudaMemcpyDeviceToHost));
  got.resize(N);
  ref.resize(N);
  ok &= compare("single token", got, ref);

  // Throughput at the DeltaNet in_proj_qkv shape (informational, not a pass criterion).
  {
    constexpr int BT = 512, BK = 5120, BN = 10240;
    std::vector<B> big((size_t)BN * (BK / QK_K));
    for (size_t i = 0; i < big.size(); ++i) big[i] = w.q[i % w.q.size()];
    B* d_big = to_device(big);
    std::vector<__half> xb((size_t)BT * BK, __float2half(0.5f));
    __half* d_xb = to_device(xb);
    float* d_ob;
    CUDA_CHECK(cudaMalloc(&d_ob, (size_t)BT * BN * 4));
    QM mbig{d_big, BK / QK_K};
    launch_gemm_qw<GemmEpilogue::StoreF32, false>(0, d_xb, BK, BK, BT, mbig, mbig, BN, d_ob, BN);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < 5; ++i) launch_gemm_qw<GemmEpilogue::StoreF32, false>(0, d_xb, BK, BK, BT, mbig, mbig, BN, d_ob, BN);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms;
    cudaEventElapsedTime(&ms, e0, e1);
    printf("%s throughput %dx%dx%d: %.2f ms per GEMM, %.1f TFLOPs\n", quant, BT, BN, BK, ms / 5,
           2.0 * BT * BN * BK / (ms / 5 * 1e-3) / 1e12);
  }

  return ok;
}

int main() {
  const bool ok = run_checks<block_q4_K>("Q4_K") & run_checks<block_q5_K>("Q5_K");
  printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
