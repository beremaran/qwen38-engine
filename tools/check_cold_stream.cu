// Numeric check for decode's streamed cold neurons (launch_cold_stream_ffn and
// cuda_add_cold_partials_batch_kernel, src/gpu/gate_and_ffn_gpu.cu): the GPU reads the last
// D_FFN_STREAM_SLICE packets of a layer from pinned host RAM and their gate rows from VRAM.
// Checked against a CPU dequantize-then-multiply reference on random raw blocks (all nibble,
// 5th-bit and 6-bit scale/min patterns), with random, +-127 and all-zero activations.
// Also checks that a token's result is bit-identical whatever its batch companions are, and
// prints the time of one layer. Needs no model files.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "../include/qwen38_arch.cuh"
#include "repack_common.hpp"

using namespace qwen38;

#define CUDA_OK(call)                                                                 \
  do {                                                                                \
    cudaError_t e_ = (call);                                                          \
    if (e_ != cudaSuccess) {                                                          \
      std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
      return 1;                                                                       \
    }                                                                                 \
  } while (0)

namespace {

constexpr int kCpuPart = D_FFN_CPU_SLICE - D_FFN_STREAM_SLICE;  // packets before the streamed ones

constexpr int NT = N_SPEC_DRAFT;

void random_block(std::mt19937& rng, block_q4_K& b) {
  uint8_t* raw = reinterpret_cast<uint8_t*>(&b);
  for (size_t i = 0; i < sizeof(b); ++i) raw[i] = uint8_t(rng());
  b.d = fp32_to_fp16(0.002f + 0.001f * float(rng() % 7));
  b.dmin = fp32_to_fp16(0.004f * float(rng() % 5));
}

// kind 0: random, 1: +-127, 2: all zero (scale 0).
void make_x(std::mt19937& rng, block_q8_K* x, int kind) {
  for (int b = 0; b < BLOCKS_PER_COL; ++b) {
    x[b].d = kind == 2 ? 0.0f : 0.011f;
    for (int i = 0; i < QK_K; ++i) x[b].qs[i] = int8_t(kind == 2 ? 0 : kind == 1 ? ((rng() & 1) ? 127 : -127) : int(rng() % 255) - 127);
    for (int g = 0; g < QK_K / 16; ++g) {
      int s = 0;
      for (int i = 0; i < 16; ++i) s += x[b].qs[g * 16 + i];
      x[b].bsums[g] = int16_t(s);
    }
  }
}

int run(const NeuronPacket* d_layer, const SlotPtrs<block_q8_K>& d_x, const block_q4_K* d_gate, float* d_part, float* d_zero_cpu,
        const SlotPtrs<float>& d_y, std::vector<float> (&got)[NT]) {
  for (int t = 0; t < NT; ++t) CUDA_OK(cudaMemset(d_y.p[t], 0, D_MODEL * sizeof(float)));
  launch_cold_stream_ffn(0, d_layer + kCpuPart, d_gate, d_x, d_part);
  cuda_add_cold_partials_batch_kernel<<<D_MODEL / 256, 256>>>(d_y, d_zero_cpu, d_part);
  CUDA_OK(cudaDeviceSynchronize());
  for (int t = 0; t < NT; ++t) {
    got[t].resize(D_MODEL);
    CUDA_OK(cudaMemcpy(got[t].data(), d_y.p[t], D_MODEL * sizeof(float), cudaMemcpyDeviceToHost));
  }
  return 0;
}

}  // namespace

int main() {
  int n_dev = 0;
  if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
    std::printf("no GPU, skipped\n");
    return 77;
  }
  std::mt19937 rng(7);
  const size_t bytes = (size_t)D_FFN_CPU_SLICE * sizeof(NeuronPacket);
  auto* layer = static_cast<NeuronPacket*>(aligned_alloc(4096, (bytes + 4095) & ~size_t(4095)));
  for (int k = 0; k < D_FFN_CPU_SLICE; ++k)
    for (int b = 0; b < BLOCKS_PER_COL; ++b) {
      random_block(rng, layer[k].w_up_row[b]);
      random_block(rng, layer[k].w_down_col[b]);
    }
  CUDA_OK(cudaHostRegister(layer, bytes, cudaHostRegisterMapped));

  std::vector<block_q8_K> x(NT * BLOCKS_PER_COL);
  for (int t = 0; t < NT; ++t) make_x(rng, &x[t * BLOCKS_PER_COL], t == 1 ? 1 : t == 2 ? 2 : 0);
  std::vector<block_q4_K> gate((size_t)D_FFN_CPU_SLICE * BLOCKS_PER_COL);
  for (auto& b : gate) random_block(rng, b);

  SlotPtrs<block_q8_K> d_x;
  SlotPtrs<float> d_y;
  for (int t = 0; t < NT; ++t) {
    CUDA_OK(cudaMalloc(&d_x.p[t], BLOCKS_PER_COL * sizeof(block_q8_K)));
    CUDA_OK(cudaMemcpy(d_x.p[t], &x[t * BLOCKS_PER_COL], BLOCKS_PER_COL * sizeof(block_q8_K), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMalloc(&d_y.p[t], D_MODEL * sizeof(float)));
  }
  block_q4_K* d_gate;
  float *d_part, *d_zero_cpu;
  CUDA_OK(cudaMalloc(&d_gate, gate.size() * sizeof(block_q4_K)));
  CUDA_OK(cudaMemcpy(d_gate, gate.data(), gate.size() * sizeof(block_q4_K), cudaMemcpyHostToDevice));
  CUDA_OK(cudaMalloc(&d_part, (size_t)kColdStreamGroups * NT * D_MODEL * sizeof(float)));
  CUDA_OK(cudaMalloc(&d_zero_cpu, 8 * NT * D_MODEL * sizeof(float)));
  CUDA_OK(cudaMemset(d_zero_cpu, 0, 8 * NT * D_MODEL * sizeof(float)));

  std::vector<float> got[NT];
  if (run(layer, d_x, d_gate, d_part, d_zero_cpu, d_y, got)) return 1;

  // Reference over the streamed neurons [8 * NEURONS_PER_CORE, D_FFN_CPU_SLICE).
  std::vector<double> want[NT];
  for (int t = 0; t < NT; ++t) want[t].assign(D_MODEL, 0.0);
  std::vector<float> deq(QK_K);
  for (int k = 8 * NEURONS_PER_CORE; k < D_FFN_CPU_SLICE; ++k) {
    double up[NT] = {}, gt[NT] = {};
    std::vector<float> deq_g(QK_K);
    for (int b = 0; b < BLOCKS_PER_COL; ++b) {
      dequantize_block(&layer[k].w_up_row[b], deq.data());
      dequantize_block(&gate[(size_t)k * BLOCKS_PER_COL + b], deq_g.data());
      for (int t = 0; t < NT; ++t) {
        const block_q8_K& xb = x[t * BLOCKS_PER_COL + b];
        for (int i = 0; i < QK_K; ++i) {
          up[t] += double(deq[i]) * xb.d * xb.qs[i];
          gt[t] += double(deq_g[i]) * xb.d * xb.qs[i];
        }
      }
    }
    for (int b = 0; b < BLOCKS_PER_COL; ++b) {
      dequantize_block(&layer[k].w_down_col[b], deq.data());
      for (int t = 0; t < NT; ++t) {
        const double m = gt[t] / (1.0 + std::exp(-gt[t])) * up[t];
        for (int i = 0; i < QK_K; ++i) want[t][b * QK_K + i] += m * deq[i];
      }
    }
  }
  int failures = 0;
  for (int t = 0; t < NT; ++t) {
    double scale = 1.0, err = 0.0;
    for (int i = 0; i < D_MODEL; ++i) {
      scale = std::max(scale, std::fabs(want[t][i]));
      err = std::max(err, std::fabs(want[t][i] - got[t][i]));
    }
    const bool ok = std::isfinite(err) && err <= 1e-4 * scale && (t != 2 || scale == 1.0);
    std::printf("token %d: max error %.3e against max magnitude %.3e  %s\n", t, err, scale, ok ? "ok" : "FAIL");
    failures += !ok;
  }

  // A token's sum does not depend on the other tokens of its batch.
  make_x(rng, &x[0], 0);
  CUDA_OK(cudaMemcpy(d_x.p[0], &x[0], BLOCKS_PER_COL * sizeof(block_q8_K), cudaMemcpyHostToDevice));
  std::vector<float> got2[NT];
  if (run(layer, d_x, d_gate, d_part, d_zero_cpu, d_y, got2)) return 1;
  bool same = true;
  for (int t = 1; t < NT; ++t) same &= std::memcmp(got[t].data(), got2[t].data(), D_MODEL * sizeof(float)) == 0;
  std::printf("tokens 1..%d bit-identical after token 0 changed: %s\n", NT - 1, same ? "ok" : "FAIL");
  failures += !same;

  // Time of one layer (informational).
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  cudaEventRecord(e0);
  constexpr int kReps = 50;
  for (int r = 0; r < kReps; ++r) launch_cold_stream_ffn(0, layer + kCpuPart, d_gate, d_x, d_part);
  cudaEventRecord(e1);
  CUDA_OK(cudaEventSynchronize(e1));
  float ms;
  cudaEventElapsedTime(&ms, e0, e1);
  std::printf("one layer: %.3f ms for %d streamed neurons (%.1f GB/s of packets)\n", ms / kReps, D_FFN_STREAM_SLICE,
              (double)D_FFN_STREAM_SLICE * sizeof(NeuronPacket) / (ms / kReps * 1e-3) / 1e9);
  std::printf("%s\n", failures ? "FAIL" : "PASS");
  return failures ? 1 : 0;
}
