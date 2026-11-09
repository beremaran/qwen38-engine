// Numeric check for the Q4_K and Q5_K x Q8_K warp dot (cuda_warp_dot_qw, include/qwen38_arch.cuh)
// through the 1-token and N_SPEC_DRAFT-token matvec kernels, against a CPU dot over dequantized
// weights. Every block uses random raw bytes, so all nibble and 5th-bit patterns, all 6-bit
// scale/min codes and both scale-packing halves occur. Activations include
// +-127 extremes and an all-zero vector. Also checks the warp Q8_K quantizers
// (single, batched, and fused with RMS norm) bit for bit against a serial reference
// on zero, tie, saturating, tiny and denormal inputs. Needs no model files.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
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

template <int NB, class B>
int check(std::mt19937& rng, int rows) {
  const char* quant = kHasHighBit<B> ? "Q5_K" : "Q4_K";
  std::vector<B> w((size_t)rows * NB);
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
      dequantize_block(&w[(size_t)r * NB + b], deq.data());
      for (int t = 0; t < NT; ++t)
        for (int i = 0; i < QK_K; ++i) want[t][r] += double(deq[i]) * x[t][b].d * x[t][b].qs[i];
    }

  B* d_w;
  SlotPtrs<block_q8_K> d_x;
  SlotPtrs<float> d_outn;
  float* d_out1;
  CUDA_OK(cudaMalloc(&d_w, w.size() * sizeof(B)));
  CUDA_OK(cudaMemcpy(d_w, w.data(), w.size() * sizeof(B), cudaMemcpyHostToDevice));
  for (int t = 0; t < NT; ++t) {
    CUDA_OK(cudaMalloc(&d_x.p[t], NB * sizeof(block_q8_K)));
    CUDA_OK(cudaMemcpy(d_x[t], x[t].data(), NB * sizeof(block_q8_K), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMalloc(&d_outn.p[t], rows * sizeof(float)));
  }
  CUDA_OK(cudaMalloc(&d_out1, rows * sizeof(float)));
  const int grid = (rows + 7) / 8;
  cuda_matvec_qw_kernel<NB><<<grid, 256>>>(d_w, d_x[0], d_out1, rows);
  cuda_matvec_qw_batch_kernel<NB><<<grid, 256>>>(d_w, d_x, d_outn, rows);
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
    std::printf("%s %s NB=%d token %d: max error %.3g of %.3g %s\n", quant, what, NB, t, err, scale, ok ? "ok" : "FAIL");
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

// The serial Q8_K quantizer the warp version replaced. Converts like __float2int_rn:
// half to even, saturating, NaN to 0.
block_q8_K ref_quantize(const float* xb) {
  block_q8_K y{};
  float max_abs = 0.0f;
  for (int i = 0; i < QK_K; ++i) max_abs = std::fmax(max_abs, std::fabs(xb[i]));
  const float id = max_abs > 0.0f ? 127.0f / max_abs : 0.0f;
  y.d = max_abs / 127.0f;
  for (int j = 0; j < 16; ++j) {
    int sum = 0;
    for (int i = 0; i < 16; ++i) {
      const float v = xb[16 * j + i] * id;  // a denormal max gives id = inf, so 0 * id is NaN
      const int q = std::isnan(v) ? 0 : int(std::nearbyint(std::fmax(-127.0f, std::fmin(127.0f, v))));
      y.qs[16 * j + i] = int8_t(q);
      sum += q;
    }
    y.bsums[j] = int16_t(sum);
  }
  return y;
}

bool same_block(const block_q8_K& a, const block_q8_K& b) {
  return std::memcmp(&a.d, &b.d, sizeof(float)) == 0 && std::memcmp(a.qs, b.qs, sizeof(a.qs)) == 0 &&
         std::memcmp(a.bsums, b.bsums, sizeof(a.bsums)) == 0;
}

// Block kinds: 0 random, 1 all zero, 2 exact .5 ties (max 127), 3 one spike so the rest round to 0,
// 4 all +-max (bsum extremes +-2032), 5 denormals only.
void fill_block(std::mt19937& rng, float* xb, int kind) {
  std::uniform_real_distribution<float> u(-3.0f, 3.0f);
  for (int i = 0; i < QK_K; ++i) {
    switch (kind) {
      case 0:
        xb[i] = u(rng);
        break;
      case 1:
        xb[i] = (i % 2) ? 0.0f : -0.0f;
        break;
      case 2:
        xb[i] = i == 0 ? 127.0f : float(int(rng() % 254) - 127) + ((rng() & 1) ? 0.5f : -0.5f);
        break;
      case 3:
        xb[i] = i == 77 ? -1e30f : u(rng);
        break;
      case 4:
        xb[i] = (i < 128 ? 1.0f : -1.0f) * 5.0f;
        break;
      default:
        xb[i] = float(int(rng() % 9) - 4) * 1e-40f;
        break;
    }
  }
}

int check_quantize(std::mt19937& rng) {
  constexpr int NT = N_SPEC_DRAFT;
  constexpr int NB = 24;
  std::vector<float> x[NT];
  SlotPtrs<float> d_x;
  SlotPtrs<block_q8_K> d_q1, d_qn;
  for (int t = 0; t < NT; ++t) {
    x[t].resize(NB * QK_K);
    for (int b = 0; b < NB; ++b) fill_block(rng, x[t].data() + b * QK_K, (b + t) % 6);
    CUDA_OK(cudaMalloc(&d_x.p[t], x[t].size() * sizeof(float)));
    CUDA_OK(cudaMemcpy(d_x[t], x[t].data(), x[t].size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMalloc(&d_q1.p[t], NB * sizeof(block_q8_K)));
    CUDA_OK(cudaMalloc(&d_qn.p[t], NB * sizeof(block_q8_K)));
    cuda_quantize_vec_to_q8K_kernel<<<NB, 32>>>(d_x[t], d_q1[t]);
  }
  cuda_quantize_vec_to_q8K_batch_kernel<<<dim3(NB, NT), 32>>>(d_x, d_qn);
  CUDA_OK(cudaDeviceSynchronize());
  int bad = 0;
  for (int t = 0; t < NT; ++t) {
    std::vector<block_q8_K> g1(NB), gn(NB);
    CUDA_OK(cudaMemcpy(g1.data(), d_q1[t], NB * sizeof(block_q8_K), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(gn.data(), d_qn[t], NB * sizeof(block_q8_K), cudaMemcpyDeviceToHost));
    for (int b = 0; b < NB; ++b) {
      const block_q8_K want = ref_quantize(x[t].data() + b * QK_K);
      if (!same_block(want, g1[b]) || !same_block(want, gn[b])) {
        ++bad;
        std::printf("quantize slot %d block %d (kind %d) differs from the serial reference\n", t, b, (b + t) % 6);
      }
    }
  }

  // Fused RMS norm + quantize: the batched kernel must match the 1-slot kernel per slot,
  // write x_norm only for non-null slots, and its Q8_K must match the reference on x_norm.
  float* d_w;
  std::vector<float> w(D_MODEL);
  for (auto& v : w) v = std::uniform_real_distribution<float>(-0.5f, 0.5f)(rng);
  CUDA_OK(cudaMalloc(&d_w, D_MODEL * sizeof(float)));
  CUDA_OK(cudaMemcpy(d_w, w.data(), D_MODEL * sizeof(float), cudaMemcpyHostToDevice));
  SlotPtrs<float> d_norm1, d_normn;
  for (int t = 0; t < NT; ++t) {
    CUDA_OK(cudaMalloc(&d_norm1.p[t], D_MODEL * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_normn.p[t], D_MODEL * sizeof(float)));
    CUDA_OK(cudaMemset(d_normn[t], 0xff, D_MODEL * sizeof(float)));
    cuda_rmsnorm_and_quant_q8K_kernel<<<1, 256>>>(d_x[t], d_w, d_norm1[t], d_q1[t]);
  }
  SlotPtrs<float> d_norm_arg = d_normn;
  d_norm_arg.p[1] = nullptr;
  cuda_rmsnorm_and_quant_q8K_batch_kernel<<<NT, 256>>>(d_x, d_w, d_norm_arg, d_qn);
  CUDA_OK(cudaDeviceSynchronize());
  for (int t = 0; t < NT; ++t) {
    std::vector<float> n1(D_MODEL), nn(D_MODEL);
    std::vector<block_q8_K> g1(BLOCKS_PER_COL), gn(BLOCKS_PER_COL);
    CUDA_OK(cudaMemcpy(n1.data(), d_norm1[t], D_MODEL * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(nn.data(), d_normn[t], D_MODEL * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(g1.data(), d_q1[t], BLOCKS_PER_COL * sizeof(block_q8_K), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(gn.data(), d_qn[t], BLOCKS_PER_COL * sizeof(block_q8_K), cudaMemcpyDeviceToHost));
    const bool norm_ok = t == 1 ? std::all_of(nn.begin(), nn.end(), [](float v) { return std::isnan(v); })
                                : std::memcmp(n1.data(), nn.data(), D_MODEL * sizeof(float)) == 0;
    bool q_ok = true;
    for (int b = 0; b < BLOCKS_PER_COL; ++b)
      q_ok = q_ok && same_block(g1[b], gn[b]) && same_block(ref_quantize(n1.data() + b * QK_K), g1[b]);
    if (!norm_ok || !q_ok) {
      ++bad;
      std::printf("rmsnorm+quantize slot %d: x_norm %s, q8 %s\n", t, norm_ok ? "ok" : "FAIL", q_ok ? "ok" : "FAIL");
    }
  }
  std::printf("quantizers: %s\n", bad ? "FAIL" : "ok");
  failures += bad;
  cudaFree(d_w);
  for (int t = 0; t < NT; ++t) {
    cudaFree(d_x[t]);
    cudaFree(d_q1[t]);
    cudaFree(d_qn[t]);
    cudaFree(d_norm1[t]);
    cudaFree(d_normn[t]);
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
  if (check_quantize(rng) || check<20, block_q5_K>(rng, 333) || check<24, block_q5_K>(rng, 77) || check<68, block_q5_K>(rng, 13) ||
      check<20, block_q4_K>(rng, 333) || check<24, block_q4_K>(rng, 77) || check<68, block_q4_K>(rng, 13))
    return 1;
  std::printf(failures ? "%d check(s) failed\n" : "all checks passed\n", failures);
  return failures ? 1 : 0;
}
