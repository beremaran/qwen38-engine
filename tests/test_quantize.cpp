// CPU test of the repack quantizers (tools/repack_common.hpp), Q4_K and Q5_K, on
// blocks that stress the scale/min fit: all zero, constant of each sign, a block too
// small for the fp16 super-block scale, one huge outlier, sub-blocks of very different
// range, all-negative, and normal weights. Every block must round-trip to finite
// values, zero must stay exactly zero, and the error must stay under a bound for each
// format.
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

template <class B>
Err round_trip(const std::vector<float>& x) {
  double se = 0.0, sx = 0.0, max_abs = 0.0;
  bool finite = true;
  float y[QK_K];
  for (size_t o = 0; o < x.size(); o += QK_K) {
    B blk;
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

template <class B>
void check_format(const char* name, double normal_bound) {
  std::mt19937 rng(7);

  const Err zero = round_trip<B>(std::vector<float>(QK_K, 0.0f));
  CHECK(zero.finite && zero.max_abs == 0.0);

  // Constants: lo is clamped to 0, so a positive constant is all at the top code and a
  // negative constant is all at the min.
  for (float c : {0.37f, -0.37f}) {
    const Err e = round_trip<B>(std::vector<float>(QK_K, c));
    CHECK(e.finite && e.rel_rms < 0.02);
  }
  // d = 1e-6 / 31 / 63 is below the smallest fp16, so the block flushes to exact zero.
  for (float c : {1e-6f, -1e-6f}) {
    const Err e = round_trip<B>(std::vector<float>(QK_K, c));
    CHECK(e.finite && e.max_abs == double(std::fabs(c)));
  }

  const Err all_neg = round_trip<B>(block_of([](int, std::mt19937& r) { return -std::fabs(normal(0, r)) - 0.01f; }, rng, 64));
  CHECK(all_neg.finite && all_neg.rel_rms < 2 * normal_bound);

  // One outlier 1000x the rest: the outlier must survive; the other sub-blocks may
  // lose their 6-bit scale, but stay finite and bounded by their own range.
  std::vector<float> spike = block_of(normal, rng);
  spike[100] = 20.0f;
  {
    B blk;
    float y[QK_K];
    quantize_block(spike.data(), &blk);
    dequantize_block(&blk, y);
    CHECK(std::fabs(y[100] - 20.0f) < 0.02f * 20.0f);
    for (int i = 0; i < QK_K; ++i) CHECK(std::isfinite(y[i]) && (i == 100 || std::fabs(y[i] - spike[i]) < 0.2f));
  }

  // Sub-block ranges from 1e-4 to 1: each sub-block gets its own 6-bit scale.
  const Err ranges =
      round_trip<B>(block_of([](int i, std::mt19937& r) { return normal(i, r) * std::pow(10.0f, float(i / 32) / 2.0f - 3.0f); }, rng, 16));
  CHECK(ranges.finite && ranges.rel_rms < 2 * normal_bound);

  // Typical weights.
  const Err w = round_trip<B>(block_of(normal, rng, 512));
  CHECK(w.finite && w.rel_rms < normal_bound);
  std::printf("%s: normal weights rel RMS %.4f (bound %.4f), spread ranges %.4f, all negative %.4f\n", name, w.rel_rms, normal_bound,
              ranges.rel_rms, all_neg.rel_rms);
}

}  // namespace

int main() {
  check_format<block_q5_K>("Q5_K", 0.06);
  // A plain min/max Q4_K fit gives 0.0785 here and the scale search 0.0715, so this
  // bound fails when the search stops working.
  check_format<block_q4_K>("Q4_K", 0.075);
  return qwen38_test::finish();
}
