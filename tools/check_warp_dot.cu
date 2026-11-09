// Numeric check for the Q5_K x Q8_K warp dot (cuda_warp_dot_q5_K, include/qwen38_arch.cuh)
// through the 1-token and N_SPEC_DRAFT-token matvec kernels, against a CPU dot over dequantized
// weights. Every block uses random raw bytes, so all 5th-bit patterns, all 6-bit
// scale/min codes and both scale-packing halves occur. Activations include
// +-127 extremes and an all-zero vector. Needs no model files.
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "../include/qwen38_arch.cuh"
#include "repack_common.hpp"

using namespace qwen38;

namespace {

int failures = 0;

#define CUDA_OK(call)                                                                 \
  do {                                                                                \
    cudaError_t e_ = (call);                                                          \
    if (e_ != cudaSuccess) {                                                          \
      std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
      return 1;                                                                       \
    }                                                                                 \
  } while (0)

void make_x(std::mt19937& rng, std::vector<block_q8_K>& x, int kind) {
  for (auto& b : x) {
    b.d = kind == 2 ? 0.0f : 0.013f;
    for (int i = 0; i < QK_K; ++i) {
      int q = kind == 1 ? ((rng() & 1) ? 127 : -127) : int(rng() % 255) - 127;
      b.qs[i] = int8_t(kind == 2 ? 0 : q);
    }
    for (int g = 0; g < QK_K / 16; ++g) {
      int s = 0;
      for (int i = 0; i < 16; ++i) s += b.qs[g * 16 + i];
      b.bsums[g] = int16_t(s);
    }
  }
}

template <int NB>
int check(std::mt19937& rng, int rows) {
  std::vector<block_q5_K> w((size_t)rows * NB);
  for (auto& b : w) {
    uint8_t* raw = reinterpret_cast<uint8_t*>(&b);
    for (size_t i = 0; i < sizeof(b); ++i) raw[i] = uint8_t(rng());
    b.d = fp32_to_fp16(0.002f + 0.001f * float(rng() % 7));
    b.dmin = fp32_to_fp16(0.004f * float(rng() % 5));
  }
  constexpr int NT = N_SPEC_DRAFT;
  std::vector<block_q8_K> x[NT];
  for (int t = 0; t < NT; ++t) {
    x[t].resize(NB);
    make_x(rng, x[t], t % 3);
  }

  std::vector<double> want[NT];
  std::vector<float> deq(QK_K);
  for (int t = 0; t < NT; ++t) want[t].assign(rows, 0.0);
  for (int r = 0; r < rows; ++r)
    for (int b = 0; b < NB; ++b) {
      dequantize_block_q5_K(&w[(size_t)r * NB + b], deq.data());
      for (int t = 0; t < NT; ++t)
        for (int i = 0; i < QK_K; ++i) want[t][r] += double(deq[i]) * x[t][b].d * x[t][b].qs[i];
    }

  block_q5_K* d_w;
  SlotPtrs<block_q8_K> d_x;
  SlotPtrs<float> d_outn;
  float* d_out1;
  CUDA_OK(cudaMalloc(&d_w, w.size() * sizeof(block_q5_K)));
  CUDA_OK(cudaMemcpy(d_w, w.data(), w.size() * sizeof(block_q5_K), cudaMemcpyHostToDevice));
  for (int t = 0; t < NT; ++t) {
    CUDA_OK(cudaMalloc(&d_x.p[t], NB * sizeof(block_q8_K)));
    CUDA_OK(cudaMemcpy(d_x[t], x[t].data(), NB * sizeof(block_q8_K), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMalloc(&d_outn.p[t], rows * sizeof(float)));
  }
  CUDA_OK(cudaMalloc(&d_out1, rows * sizeof(float)));
  const int grid = (rows + 7) / 8;
  cuda_matvec_q5K_kernel<NB><<<grid, 256>>>(d_w, d_x[0], d_out1, rows);
  cuda_matvec_q5K_batch_kernel<NB><<<grid, 256>>>(d_w, d_x, d_outn, rows);
  CUDA_OK(cudaDeviceSynchronize());

  std::vector<float> got1(rows), gotn[NT];
  CUDA_OK(cudaMemcpy(got1.data(), d_out1, rows * sizeof(float), cudaMemcpyDeviceToHost));
  for (int t = 0; t < NT; ++t) {
    gotn[t].resize(rows);
    CUDA_OK(cudaMemcpy(gotn[t].data(), d_outn[t], rows * sizeof(float), cudaMemcpyDeviceToHost));
  }
  auto compare = [&](const char* what, int t, const std::vector<float>& got) {
    double scale = 1.0, err = 0.0;
    for (int r = 0; r < rows; ++r) scale = std::max(scale, std::fabs(want[t][r]));
    for (int r = 0; r < rows; ++r) err = std::max(err, std::fabs(double(got[r]) - want[t][r]));
    const bool ok = std::isfinite(err) && err <= 1e-4 * scale;
    if (!ok) ++failures;
    std::printf("%s NB=%d token %d: max error %.3g of %.3g %s\n", what, NB, t, err, scale, ok ? "ok" : "FAIL");
  };
  compare("1-token", 0, got1);
  for (int t = 0; t < NT; ++t) compare("batch", t, gotn[t]);

  cudaFree(d_w);
  cudaFree(d_out1);
  for (int t = 0; t < NT; ++t) {
    cudaFree(d_x[t]);
    cudaFree(d_outn[t]);
  }
  return 0;
}

}  // namespace

int main() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
    std::printf("no CUDA device, skipped\n");
    return 77;
  }
  std::mt19937 rng(11);
  // Row counts are not multiples of the 8 rows a 256-thread block covers.
  if (check<20>(rng, 333) || check<24>(rng, 77) || check<68>(rng, 13)) return 1;
  std::printf(failures ? "%d check(s) failed\n" : "all checks passed\n", failures);
  return failures ? 1 : 0;
}
