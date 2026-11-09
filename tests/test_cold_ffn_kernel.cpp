// CPU test. Compares the AVX-512 cold FFN passes (zen4_cold_ffn_up on a prefix,
// then zen4_cold_ffn_down for the rest) against a scalar dequantize-then-multiply reference on random
// Q5_K packets, for every way a token can enter them: gate zero, product under the
// 1e-4 filter, large scales, and live-neuron counts that do and do not fill a tile.
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "include/qwen38_common.hpp"
#include "include/zen4_kernels.hpp"
#include "tests/check.hpp"

using namespace qwen38;

namespace {

constexpr int kNeurons = 97;  // more than one tile, not a multiple of any tile size

uint16_t to_half(float f) {
  return _cvtss_sh(f, 0);
}
float from_half(uint16_t h) {
  return _cvtsh_ss(h);
}

// The reference decoder follows the Q5_K layout, not the kernel's code paths.
void dequantize(const block_q5_K& blk, float* out) {
  const float d = from_half(blk.d), dmin = from_half(blk.dmin);
  for (int chunk = 0; chunk < 4; ++chunk) {
    for (int half = 0; half < 2; ++half) {
      const int is = chunk * 2 + half;
      uint8_t sc, m;
      get_scale_min_k4(is, blk.scales, &sc, &m);
      for (int i = 0; i < 32; ++i) {
        const int nib = half == 0 ? (blk.qs[chunk * 32 + i] & 0xF) : (blk.qs[chunk * 32 + i] >> 4);
        const int hi = (blk.qh[i] >> is) & 1;
        out[chunk * 64 + half * 32 + i] = d * sc * float(nib | (hi << 4)) - dmin * m;
      }
    }
  }
}

void random_block(std::mt19937& rng, block_q5_K& blk, float scale) {
  std::uniform_real_distribution<float> u(0.5f, 1.0f);
  blk.d = to_half(scale * u(rng) / 31.0f / 63.0f);
  blk.dmin = to_half(scale * u(rng) / 63.0f);
  for (auto& b : blk.scales) b = uint8_t(rng());
  for (auto& b : blk.qh) b = uint8_t(rng());
  for (auto& b : blk.qs) b = uint8_t(rng());
}

void random_x(std::mt19937& rng, block_q8_K* x) {
  for (int b = 0; b < BLOCKS_PER_COL; ++b) {
    x[b].d = 0.01f;
    for (auto& q : x[b].qs) q = int8_t(int(rng() % 255) - 127);
    for (int g = 0; g < QK_K / 16; ++g) {
      int s = 0;
      for (int i = 0; i < 16; ++i) s += x[b].qs[g * 16 + i];
      x[b].bsums[g] = int16_t(s);
    }
  }
}

struct Case {
  const char* name;
  int count;  // neurons in the slice
  float scale;
  // gate for (token, neuron)
  float (*gate)(int t, int j);
};

void run_case(const Case& c, std::vector<NeuronPacket_Q5K>& packets, const block_q8_K (&x)[N_SPEC_DRAFT][BLOCKS_PER_COL],
              std::mt19937& rng) {
  for (auto& p : packets) {
    for (auto& b : p.w_up_row) random_block(rng, b, c.scale);
    for (auto& b : p.w_down_col) random_block(rng, b, c.scale);
  }
  static float gates[N_SPEC_DRAFT][kNeurons];
  for (int t = 0; t < N_SPEC_DRAFT; ++t)
    for (int j = 0; j < kNeurons; ++j) gates[t][j] = c.gate(t, j);

  std::vector<double> want(size_t(N_SPEC_DRAFT) * D_MODEL, 0.0);
  std::vector<float> w(D_MODEL), xs(D_MODEL);
  for (int j = 0; j < c.count; ++j) {
    for (int b = 0; b < BLOCKS_PER_COL; ++b) dequantize(packets[j].w_up_row[b], &w[b * QK_K]);
    for (int t = 0; t < N_SPEC_DRAFT; ++t) {
      if (gates[t][j] == 0.0f) continue;
      double up = 0;
      for (int i = 0; i < D_MODEL; ++i)
        up += double(w[i]) * x[t][i / QK_K].d * x[t][i / QK_K].qs[i % QK_K];  // NOLINT(bugprone-integer-division)
      const double m = gates[t][j] * up;
      if (std::fabs(m) < 1e-4) continue;
      std::vector<float> down(D_MODEL);
      for (int b = 0; b < BLOCKS_PER_COL; ++b) dequantize(packets[j].w_down_col[b], &down[b * QK_K]);
      for (int i = 0; i < D_MODEL; ++i) want[size_t(t) * D_MODEL + i] += m * down[i];
    }
  }

  alignas(64) static float got[N_SPEC_DRAFT][D_MODEL];
  for (auto& row : got)
    for (float& v : row) v = NAN;  // the kernel must overwrite, not accumulate into, its output
  static float up[kNeurons][N_SPEC_DRAFT];
  const float* gate[N_SPEC_DRAFT];
  for (int t = 0; t < N_SPEC_DRAFT; ++t) gate[t] = gates[t];
  // Precompute up for a prefix, as the worker does while it waits for the gate.
  const int n_up = c.count / 3;
  zen4_cold_ffn_up(packets.data(), n_up, x, up);
  zen4_cold_ffn_down(packets.data(), c.count, x, up, n_up, gate, got);

  double max_abs = 0, max_err = 0;
  for (int t = 0; t < N_SPEC_DRAFT; ++t)
    for (int i = 0; i < D_MODEL; ++i) {
      max_abs = std::max(max_abs, std::fabs(want[size_t(t) * D_MODEL + i]));
      max_err = std::max(max_err, std::fabs(double(got[t][i]) - want[size_t(t) * D_MODEL + i]));
    }
  CHECK_MSG(std::isfinite(max_err) && max_err <= 1e-4 * std::max(max_abs, 1.0),
            c.name << ": max error " << max_err << " against max magnitude " << max_abs);
}

}  // namespace

int main() {
  std::mt19937 rng(7);
  std::vector<NeuronPacket_Q5K> packets(kNeurons);
  alignas(64) static block_q8_K x[N_SPEC_DRAFT][BLOCKS_PER_COL];
  for (auto& t : x) random_x(rng, t);

  const Case cases[] = {
      {"all tokens, all neurons", kNeurons, 1.0f, [](int t, int j) { return 0.3f + 0.01f * float(t + j % 7); }},
      {"empty slice", 0, 1.0f, [](int, int) { return 1.0f; }},
      {"single neuron", 1, 1.0f, [](int t, int) { return t == 1 ? -2.0f : 0.5f; }},
      {"exactly one tile", 16, 1.0f, [](int t, int j) { return 0.1f * float(t - 1) + 0.01f * float(j); }},
      {"every other neuron gated off, token 0 off", kNeurons, 1.0f, [](int t, int j) { return t == 0 || j % 2 == 0 ? 0.0f : 0.7f; }},
      {"mixed zero gates per neuron", kNeurons, 1.0f, [](int t, int j) { return (j + t) % 3 == 0 ? 0.0f : -0.4f; }},
      {"products under the filter", kNeurons, 1.0f, [](int t, int j) { return j % 2 ? 1e-12f : 0.2f * float(t + 1); }},
      {"every token gated off", kNeurons, 1.0f, [](int, int) { return 0.0f; }},
      {"large fp16 scales", kNeurons, 400.0f, [](int t, int) { return 0.05f * float(t + 1); }},
  };
  for (const Case& c : cases) run_case(c, packets, x, rng);
  return qwen38_test::finish();
}
