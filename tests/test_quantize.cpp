// CPU test of the repack quantizers (tools/repack_common.hpp), Q4_K, on
// blocks that stress the scale/min fit: all zero, constant of each sign, a block too
// small for the fp16 super-block scale, one huge outlier, sub-blocks of very different
// range, all-negative, and normal weights. Every block must round-trip to finite
// values, zero must stay exactly zero, and the error must stay under a bound.
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "tests/check.hpp"
#include "tools/repack_common.hpp"

using namespace qwen38;

namespace {

struct Err {
  double rel_rms;  // sqrt(sum (y - x)^2 / sum x^2)
  double max_abs;
  bool finite;
};

Err round_trip(const std::vector<float>& x) {
  double se = 0.0, sx = 0.0, max_abs = 0.0;
  bool finite = true;
  float y[QK_K];
  for (size_t o = 0; o < x.size(); o += QK_K) {
    block_q4_K blk;
    quantize_block(x.data() + o, &blk);
    dequantize_block(&blk, y);
    for (int i = 0; i < QK_K; ++i) {
      finite &= std::isfinite(y[i]);
      const double d = double(y[i]) - x[o + i];
      se += d * d;
      sx += double(x[o + i]) * x[o + i];
      max_abs = std::max(max_abs, std::fabs(d));
    }
  }
  return {sx > 0.0 ? std::sqrt(se / sx) : std::sqrt(se), max_abs, finite};
}

std::vector<float> block_of(float (*f)(int, std::mt19937&), std::mt19937& rng, int n_blocks = 1) {
  std::vector<float> x(size_t(n_blocks) * QK_K);
  for (size_t i = 0; i < x.size(); ++i) x[i] = f(int(i % QK_K), rng);
  return x;
}

float normal(int, std::mt19937& rng) {
  return std::normal_distribution<float>(0.0f, 0.02f)(rng);
}

void check_format(const char* name, double normal_bound) {
  std::mt19937 rng(7);

  const Err zero = round_trip(std::vector<float>(QK_K, 0.0f));
  CHECK(zero.finite && zero.max_abs == 0.0);

  // Constants: lo is clamped to 0, so a positive constant is all at the top code and a
  // negative constant is all at the min.
  for (float c : {0.37f, -0.37f}) {
    const Err e = round_trip(std::vector<float>(QK_K, c));
    CHECK(e.finite && e.rel_rms < 0.02);
  }
  // d = 1e-6 / 31 / 63 is below the smallest fp16, so the block flushes to exact zero.
  for (float c : {1e-6f, -1e-6f}) {
    const Err e = round_trip(std::vector<float>(QK_K, c));
    CHECK(e.finite && e.max_abs == double(std::fabs(c)));
  }

  const Err all_neg = round_trip(block_of([](int, std::mt19937& r) { return -std::fabs(normal(0, r)) - 0.01f; }, rng, 64));
  CHECK(all_neg.finite && all_neg.rel_rms < 2 * normal_bound);

  // One outlier 1000x the rest: the outlier must survive; the other sub-blocks may
  // lose their 6-bit scale, but stay finite and bounded by their own range.
  std::vector<float> spike = block_of(normal, rng);
  spike[100] = 20.0f;
  {
    block_q4_K blk;
    float y[QK_K];
    quantize_block(spike.data(), &blk);
    dequantize_block(&blk, y);
    CHECK(std::fabs(y[100] - 20.0f) < 0.02f * 20.0f);
    for (int i = 0; i < QK_K; ++i) CHECK(std::isfinite(y[i]) && (i == 100 || std::fabs(y[i] - spike[i]) < 0.2f));
  }

  // Sub-block ranges from 1e-4 to 1: each sub-block gets its own 6-bit scale.
  const Err ranges = round_trip(block_of(
      [](int i, std::mt19937& r) {
        const int sub_block = i / 32;
        return normal(i, r) * std::pow(10.0f, float(sub_block) / 2.0f - 3.0f);
      },
      rng, 16));
  CHECK(ranges.finite && ranges.rel_rms < 2 * normal_bound);

  // Typical weights.
  const Err w = round_trip(block_of(normal, rng, 512));
  CHECK(w.finite && w.rel_rms < normal_bound);
  std::printf("%s: normal weights rel RMS %.4f (bound %.4f), spread ranges %.4f, all negative %.4f\n", name, w.rel_rms, normal_bound,
              ranges.rel_rms, all_neg.rel_rms);
}

}  // namespace

// unpack_scales_mins_k4 must give get_scale_min_k4's values for every 6-bit code layout:
// all-zero, all-one and alternating bytes, each single bit set, and random bytes.
void check_scale_unpack() {
  std::vector<std::array<uint8_t, 12>> cases;
  for (uint8_t fill : {0x00, 0xFF, 0xAA, 0x55, 0xC0, 0x3F})
    cases.push_back([&] {
      std::array<uint8_t, 12> q;
      q.fill(fill);
      return q;
    }());
  for (int bit = 0; bit < 96; ++bit) {
    std::array<uint8_t, 12> q{};
    q[bit / 8] = uint8_t(1u << (bit % 8));
    cases.push_back(q);
  }
  std::mt19937 rng(7);
  for (int i = 0; i < 100000; ++i) {
    std::array<uint8_t, 12> q;
    for (auto& v : q) v = uint8_t(rng());
    cases.push_back(q);
  }
  int bad = 0;
  for (const auto& q : cases) {
    uint8_t sc[8], mn[8];
    unpack_scales_mins_k4(q.data(), sc, mn);
    for (int j = 0; j < 8; ++j) {
      uint8_t d, m;
      get_scale_min_k4(j, q.data(), &d, &m);
      bad += (d != sc[j]) + (m != mn[j]);
    }
  }
  CHECK(bad == 0);
}

int main() {
  check_scale_unpack();
  // A plain min/max Q4_K fit gives 0.0785 here and the scale search 0.0715, so this
  // bound fails when the search stops working.
  check_format("Q4_K", 0.075);
  return qwen38_test::finish();
}
