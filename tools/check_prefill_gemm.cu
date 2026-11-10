// Numeric check for the prefill GEMM (src/prefill/gemm_q8.cuh: int8 activations, Q4_K/Q5_K weights)
// against a CPU matmul over dequantized weights, for Q4_K and Q5_K whatever the build quant. Sizes are deliberately not multiples of the
// 128-token and 128-row (64 for gate+up) tiles so the edge handling runs. Needs no model files.
#include <cmath>
#include <cstdio>
#include <vector>

#include "../src/prefill/gemm_q8.cuh"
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

// Passes when every element is within tol_rms of the reference rms plus tol_rel of its own size.
static bool compare(const char* name, const std::vector<float>& got, const std::vector<double>& ref, double tol_rms, double tol_rel) {
  double worst = 0, rms = 0;
  for (size_t i = 0; i < ref.size(); ++i) rms += ref[i] * ref[i];
  rms = std::sqrt(rms / ref.size());
  bool ok = rms > 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double err = std::fabs(got[i] - ref[i]);
    worst = std::max(worst, err);
    if (err > tol_rms * rms + tol_rel * std::fabs(ref[i])) ok = false;
  }
  printf("%s %-34s max abs err %.3e, ref rms %.3e  %s\n", g_quant, name, worst, rms, ok ? "ok" : "FAIL");
  return ok;
}

// Int8 path: x is quantized on the GPU (as prefill does), and the reference uses the dequantized
// int8 values, so only fp32 rounding separates the two.
template <class B>
static bool run_q8_checks(const char* quant) {
  g_quant = quant;
  using QM = QwMatrixOf<B>;
  bool ok = true;
  for (const int K : {256, 512}) {
    constexpr int T = 150, N = 200;  // partial token tile (128) and row tiles (128, or 64 for silu*mul)
    std::vector<__half> xh((size_t)T * K);
    for (size_t i = 0; i < xh.size(); ++i) {
      const int t = (int)(i / K), k = (int)(i % K);
      float v = rnd(i + 7) * 2.0f;
      if (k == 37) v *= 40.0f;  // one outlier column: sets the scale of its superblock
      if (t == 5) v = 0.0f;     // an all-zero token: scale 0
      xh[i] = __float2half(v);
    }
    __half* d_xh = to_device(xh);
    XQ xq{};
    xq.ld = K;
    CUDA_CHECK(cudaMalloc(&xq.q, (size_t)T * K));
    CUDA_CHECK(cudaMalloc(&xq.d, (size_t)T * (K / QK_K) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&xq.f, (size_t)T * (K / 16) * sizeof(__half)));
    launch_quantize_f16(0, d_xh, K, K, T, xq);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<int8_t> hq((size_t)T * K);
    std::vector<float> hd((size_t)T * (K / QK_K));
    std::vector<__half> hf((size_t)T * (K / 16));
    CUDA_CHECK(cudaMemcpy(hq.data(), xq.q, hq.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hd.data(), xq.d, hd.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hf.data(), xq.f, hf.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<double> x((size_t)T * K);
    double quant_err = 0;
    for (int t = 0; t < T; ++t)
      for (int k = 0; k < K; ++k) {
        const size_t i = (size_t)t * K + k;
        x[i] = (double)hq[i] * hd[(size_t)t * (K / QK_K) + k / QK_K];
        quant_err = std::max(quant_err, std::fabs(x[i] - (double)__half2float(xh[i])));
      }
    // The quantizer itself: |q| <= 127, error at most half a step, and hi + lo = d * sum(q) per sub-block.
    bool qok = true;
    for (int t = 0; t < T; ++t)
      for (int sb = 0; sb < K / 32; ++sb) {
        int sum = 0;
        for (int k = 0; k < 32; ++k) sum += hq[(size_t)t * K + sb * 32 + k];
        const double want = (double)hd[(size_t)t * (K / QK_K) + sb / 8] * sum;
        const size_t fi = (size_t)t * (K / 16) + (sb / 8) * 16 + sb % 8;
        const double got_f = (double)__half2float(hf[fi]) + (double)__half2float(hf[fi + 8]);
        if (std::fabs(got_f - want) > 1e-6 * std::fabs(want) + 1e-9) qok = false;
      }
    for (int t = 0; t < T; ++t)
      for (int b = 0; b < K / QK_K; ++b) {
        const float d = hd[(size_t)t * (K / QK_K) + b];
        for (int k = 0; k < QK_K; ++k) {
          const size_t i = (size_t)t * K + b * QK_K + k;
          if (std::abs(hq[i]) > 127 || std::fabs(x[i] - __half2float(xh[i])) > 0.5001 * d + 1e-12) qok = false;
        }
      }
    if (hd[(size_t)5 * (K / QK_K)] != 0.0f) qok = false;
    printf("%s q8 K=%-4d quantizer (max err %.3e)            %s\n", quant, K, quant_err, qok ? "ok" : "FAIL");
    ok &= qok;

    Mat<B> w = make_mat<B>(N, K, 11);
    B* d_w = to_device(w.q);
    QM mw{d_w, K / QK_K};
    std::vector<double> ref((size_t)T * N);
    for (int t = 0; t < T; ++t)
      for (int n = 0; n < N; ++n) {
        double a = 0;
        for (int k = 0; k < K; ++k) a += x[(size_t)t * K + k] * w.dq[(size_t)n * K + k];
        ref[(size_t)t * N + n] = a;
      }
    float* d_out;
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)T * N * sizeof(float)));
    std::vector<float> got((size_t)T * N);
    char name[64];
    launch_gemm_q8<GemmEpilogue::StoreF32>(0, xq, K, T, mw, mw, N, d_out, N);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost));
    snprintf(name, sizeof name, "q8 K=%d standard store", K);
    ok &= compare(name, got, ref, 2e-5, 1e-5);

    launch_gemm_q8<GemmEpilogue::AddF32>(0, xq, K, T, mw, mw, N, d_out, N);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost));
    std::vector<double> ref2(ref.size());
    for (size_t i = 0; i < ref.size(); ++i) ref2[i] = 2 * ref[i];
    snprintf(name, sizeof name, "q8 K=%d standard add (2x)", K);
    ok &= compare(name, got, ref2, 2e-5, 1e-5);

    // Two matrices in one launch: rows >= 72 (not a tile edge) come from the second one.
    {
      constexpr int kSplit = 72;
      Mat<B> w2 = make_mat<B>(N - kSplit, K, 15);
      B* d_w2 = to_device(w2.q);
      std::vector<double> refs((size_t)T * N);
      for (int t = 0; t < T; ++t)
        for (int n = 0; n < N; ++n) {
          double a = 0;
          for (int k = 0; k < K; ++k)
            a += x[(size_t)t * K + k] * (n < kSplit ? w.dq[(size_t)n * K + k] : w2.dq[(size_t)(n - kSplit) * K + k]);
          refs[(size_t)t * N + n] = a;
        }
      launch_gemm_q8<GemmEpilogue::StoreF32>(0, xq, K, T, mw, QM{d_w2, K / QK_K}, N, d_out, N, kSplit);
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost));
      snprintf(name, sizeof name, "q8 K=%d two matrices, split 72", K);
      ok &= compare(name, got, refs, 2e-5, 1e-5);
      // Split along K: superblock 0 from w, the rest from a second matrix (N rows, K - 256 columns).
      if (K > QK_K) {
        Mat<B> wk = make_mat<B>(N, K - QK_K, 16);
        B* d_wk = to_device(wk.q);
        for (int t = 0; t < T; ++t)
          for (int n = 0; n < N; ++n) {
            double a = 0;
            for (int k = 0; k < K; ++k)
              a += x[(size_t)t * K + k] * (k < QK_K ? w.dq[(size_t)n * K + k] : wk.dq[(size_t)n * (K - QK_K) + k - QK_K]);
            refs[(size_t)t * N + n] = a;
          }
        launch_gemm_q8<GemmEpilogue::StoreF32>(0, xq, K, T, mw, QM{d_wk, (K - QK_K) / QK_K}, N, d_out, N, -1, 1);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost));
        snprintf(name, sizeof name, "q8 K=%d two matrices along K", K);
        ok &= compare(name, got, refs, 2e-5, 1e-5);
        cudaFree(d_wk);
      }
      cudaFree(d_w2);
    }

    // Dual silu*mul from interleaved rows (the cold FFN packets' up rows have a stride).
    Mat<B> wa = make_mat<B>(N, K, 12), wb = make_mat<B>(N, K, 13);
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
    launch_gemm_q8<GemmEpilogue::SiluMulF16>(0, xq, K, T, QM{d_inter, 2 * bpr}, QM{d_inter + bpr, 2 * bpr}, N, d_mid, N);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__half> midh((size_t)T * N);
    CUDA_CHECK(cudaMemcpy(midh.data(), d_mid, midh.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<double> ref3(ref.size());
    for (int t = 0; t < T; ++t)
      for (int n = 0; n < N; ++n) {
        double g = 0, u = 0;
        for (int k = 0; k < K; ++k) {
          g += x[(size_t)t * K + k] * wa.dq[(size_t)n * K + k];
          u += x[(size_t)t * K + k] * wb.dq[(size_t)n * K + k];
        }
        ref3[(size_t)t * N + n] = g / (1.0 + std::exp(-g)) * u;
      }
    for (size_t i = 0; i < got.size(); ++i) got[i] = __half2float(midh[i]);
    snprintf(name, sizeof name, "q8 K=%d dual silu*mul (fp16 out)", K);
    ok &= compare(name, got, ref3, 2e-4, 1e-3);
    // One token.
    launch_gemm_q8<GemmEpilogue::StoreF32>(0, xq, K, 1, mw, mw, N, d_out, N);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> got1(N);
    CUDA_CHECK(cudaMemcpy(got1.data(), d_out, N * 4, cudaMemcpyDeviceToHost));
    snprintf(name, sizeof name, "q8 K=%d single token", K);
    ok &= compare(name, got1, std::vector<double>(ref.begin(), ref.begin() + N), 2e-5, 1e-5);
    for (void* p : {(void*)d_xh, (void*)xq.q, (void*)xq.d, (void*)xq.f, (void*)d_w, (void*)d_out, (void*)d_inter, (void*)d_mid})
      cudaFree(p);
  }

  // Throughput at the DeltaNet in_proj_qkv shape (informational, not a pass criterion).
  {
    constexpr int BT = 2048, BK = 5120, BN = 10240;
    Mat<B> w = make_mat<B>(256, BK, 14);
    std::vector<B> big((size_t)BN * (BK / QK_K));
    for (size_t i = 0; i < big.size(); ++i) big[i] = w.q[i % w.q.size()];
    B* d_big = to_device(big);
    std::vector<__half> xb((size_t)BT * BK);
    for (size_t i = 0; i < xb.size(); ++i) xb[i] = __float2half(rnd(i));
    __half* d_xb = to_device(xb);
    XQ xq{};
    xq.ld = BK;
    CUDA_CHECK(cudaMalloc(&xq.q, (size_t)BT * BK));
    CUDA_CHECK(cudaMalloc(&xq.d, (size_t)BT * (BK / QK_K) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&xq.f, (size_t)BT * (BK / 16) * sizeof(__half)));
    launch_quantize_f16(0, d_xb, BK, BK, BT, xq);
    float* d_ob;
    CUDA_CHECK(cudaMalloc(&d_ob, (size_t)BT * BN * 4));
    QM mbig{d_big, BK / QK_K};
    launch_gemm_q8<GemmEpilogue::StoreF32>(0, xq, BK, BT, mbig, mbig, BN, d_ob, BN);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < 5; ++i) launch_gemm_q8<GemmEpilogue::StoreF32>(0, xq, BK, BT, mbig, mbig, BN, d_ob, BN);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms;
    cudaEventElapsedTime(&ms, e0, e1);
    CUDA_CHECK(cudaGetLastError());
    printf("%s q8 throughput %dx%dx%d: %.2f ms per GEMM, %.1f TOPs\n", quant, BT, BN, BK, ms / 5,
           2.0 * BT * BN * BK / (ms / 5 * 1e-3) / 1e12);
    // The FFN gate + up shape: two weights, half as many outputs per block.
    __half* d_mid;
    CUDA_CHECK(cudaMalloc(&d_mid, (size_t)BT * (BN / 2) * sizeof(__half)));
    const QM half_a{d_big, BK / QK_K}, half_b{d_big + (size_t)(BN / 2) * (BK / QK_K), BK / QK_K};
    launch_gemm_q8<GemmEpilogue::SiluMulF16>(0, xq, BK, BT, half_a, half_b, BN / 2, d_mid, BN / 2);
    cudaEventRecord(e0);
    for (int i = 0; i < 5; ++i) launch_gemm_q8<GemmEpilogue::SiluMulF16>(0, xq, BK, BT, half_a, half_b, BN / 2, d_mid, BN / 2);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    cudaEventElapsedTime(&ms, e0, e1);
    printf("%s q8 gate+up throughput %dx2x%dx%d: %.2f ms, %.1f TOPs\n", quant, BT, BN / 2, BK, ms / 5,
           2.0 * BT * BN * BK / (ms / 5 * 1e-3) / 1e12);
    cudaFree(d_mid);
    for (void* p : {(void*)d_big, (void*)d_xb, (void*)xq.q, (void*)xq.d, (void*)xq.f, (void*)d_ob}) cudaFree(p);
  }
  return ok;
}

int main() {
  const bool ok = run_q8_checks<block_q4_K>("Q4_K") & run_q8_checks<block_q5_K>("Q5_K");
  printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
