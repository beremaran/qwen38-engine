#include <cmath>
#include <limits>
#include <map>

#include "src/engine/sampler.hpp"
#include "tests/check.hpp"

using namespace qwen38;

namespace {

std::map<int, int> histogram(const std::vector<Candidate>& c, const SamplingParams& p, int draws, uint64_t seed = 7) {
  std::mt19937_64 rng(seed);
  std::map<int, int> h;
  for (int i = 0; i < draws; ++i) ++h[sample_candidates(c, p, rng)];
  return h;
}

}  // namespace

int main() {
  const std::vector<Candidate> four = {{10, 2.0f}, {11, 1.0f}, {12, 0.0f}, {13, -1.0f}};
  std::mt19937_64 rng(1);

  // Greedy ignores everything else.
  {
    SamplingParams p;
    p.temperature = 0.0f;
    CHECK(sample_candidates(four, p, rng) == 10);
  }

  // Full-distribution draw matches softmax at temperature 1.
  {
    SamplingParams p;
    p.top_p = 1.0f;
    const int n = 40000;
    const auto h = histogram(four, p, n);
    double z = 0;
    for (auto& c : four) z += std::exp(c.logit);
    for (auto& c : four) {
      const double want = std::exp(c.logit) / z;
      const double got = static_cast<double>(h.count(c.id) ? h.at(c.id) : 0) / n;
      CHECK_MSG(std::fabs(got - want) < 0.01, "id " << c.id << " got " << got << " want " << want);
    }
  }

  // Lower temperature sharpens, higher flattens.
  {
    SamplingParams cold, hot;
    cold.top_p = hot.top_p = 1.0f;
    cold.temperature = 0.3f;
    hot.temperature = 3.0f;
    CHECK(histogram(four, cold, 5000).at(10) > histogram(four, hot, 5000).at(10));
  }

  // top_p keeps the smallest prefix reaching the mass; one token when the head already exceeds it.
  {
    SamplingParams p;
    p.top_p = 0.01f;
    CHECK(histogram(four, p, 500).size() == 1);
    p.top_p = 0.7f;  // softmax: .64 .24 .09 .03 -> prefix of two reaches 0.88
    const auto h = histogram(four, p, 5000);
    CHECK(h.size() == 2 && h.count(10) && h.count(11));
  }

  // min_p drops tokens below min_p * max prob; the head always survives.
  {
    SamplingParams p;
    p.top_p = 1.0f;
    p.min_p = 0.2f;  // floor = 0.2 * .64 = .128 -> keeps .64 and .24
    const auto h = histogram(four, p, 5000);
    CHECK(h.size() == 2);
    p.min_p = 1.0f;
    CHECK(histogram(four, p, 500).size() == 1);
  }

  // Extreme logits do not overflow; non-finite candidates are skipped.
  {
    SamplingParams p;
    p.top_p = 1.0f;
    const std::vector<Candidate> big = {{1, 1e30f}, {2, 1e30f - 1e24f}, {3, -std::numeric_limits<float>::infinity()}};
    const auto h = histogram(big, p, 200);
    CHECK(!h.count(3));
    const std::vector<Candidate> bad = {{1, std::nanf("")}, {2, 0.0f}};
    CHECK(sample_candidates(bad, p, rng) == 2);
    CHECK_THROWS(sample_candidates({{1, std::nanf("")}}, p, rng));
    CHECK_THROWS(sample_candidates({}, p, rng));
  }

  // Same seed, same stream; different seed, different stream.
  {
    SamplingParams p;
    p.top_p = 1.0f;
    CHECK(histogram(four, p, 300, 5) == histogram(four, p, 300, 5));
    CHECK(histogram(four, p, 300, 5) != histogram(four, p, 300, 6));
  }

  // A single candidate is always chosen.
  CHECK(sample_candidates({{42, -5.0f}}, SamplingParams{}, rng) == 42);

  // Boundary validation.
  {
    CHECK(!SamplingParams{}.validate());
    auto bad = [](auto mutate) {
      SamplingParams p;
      mutate(p);
      return p.validate().has_value();
    };
    CHECK(bad([](SamplingParams& p) { p.temperature = -0.1f; }));
    CHECK(bad([](SamplingParams& p) { p.temperature = std::nanf(""); }));
    CHECK(bad([](SamplingParams& p) { p.top_p = 0.0f; }));
    CHECK(bad([](SamplingParams& p) { p.top_p = 1.01f; }));
    CHECK(bad([](SamplingParams& p) { p.top_k = -1; }));
    CHECK(bad([](SamplingParams& p) { p.min_p = 1.5f; }));
    CHECK(bad([](SamplingParams& p) { p.presence_penalty = 2.5f; }));
    CHECK(bad([](SamplingParams& p) { p.repetition_penalty = 0.0f; }));
    SamplingParams p;
    p.top_k = 0;
    CHECK(p.candidate_count() == SamplingParams::kMaxTopK);
    p.top_k = 1000;
    CHECK(p.candidate_count() == SamplingParams::kMaxTopK);
    p.top_k = 20;
    CHECK(p.candidate_count() == 20);
  }
  return qwen38_test::finish();
}
