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
  for (int i = 0; i < draws; ++i) ++h[draw(warp(c, p), rng)];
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
    CHECK(draw(warp(four, p), rng) == 10);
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
    CHECK(draw(warp(bad, p), rng) == 2);
    CHECK_THROWS(warp({{1, std::nanf("")}}, p));
    CHECK_THROWS(warp({}, p));
  }

  // Same seed, same stream; different seed, different stream.
  {
    SamplingParams p;
    p.top_p = 1.0f;
    CHECK(histogram(four, p, 300, 5) == histogram(four, p, 300, 5));
    CHECK(histogram(four, p, 300, 5) != histogram(four, p, 300, 6));
  }

  // warp keeps only the nucleus and renormalizes it, so draw never reads past the kept mass.
  {
    SamplingParams p;
    p.top_p = 0.7f;
    const Distribution d = warp(four, p);
    CHECK(d.size() == 2);
    CHECK(std::fabs(d[0].prob + d[1].prob - 1.0) < 1e-12);
  }

  // Speculative sampling: whatever the proposal, the output follows the target exactly,
  // and the draft is kept with probability sum(min(target, proposal)). The proposal
  // has a token outside the target (9), and the target has one the proposal lacks (3).
  {
    const Distribution target = {{1, 0.5}, {2, 0.3}, {3, 0.2}};
    const Distribution proposal = {{2, 0.6}, {1, 0.1}, {9, 0.3}};
    std::mt19937_64 r(11);
    const int n = 400000;
    std::map<int, int> h;
    int kept = 0;
    for (int i = 0; i < n; ++i) {
      const int d = draw(proposal, r);
      const Verdict v = verify_draft(target, proposal, d, r);
      CHECK(!v.accepted || v.token == d);
      kept += v.accepted;
      ++h[v.token];
    }
    CHECK(!h.count(9));
    for (const TokenProb& t : target) {
      const double got = static_cast<double>(h[t.id]) / n;
      CHECK_MSG(std::fabs(got - t.prob) < 0.005, "id " << t.id << " got " << got << " want " << t.prob);
    }
    const double accept = static_cast<double>(kept) / n;  // min sums: 0.1 + 0.3 = 0.4
    CHECK_MSG(std::fabs(accept - 0.4) < 0.005, "accept rate " << accept);
  }

  // Equal distributions always keep the draft; a draft the target rules out is never kept.
  {
    const Distribution same = {{1, 0.7}, {2, 0.3}};
    std::mt19937_64 r(3);
    for (int i = 0; i < 1000; ++i) CHECK(verify_draft(same, same, draw(same, r), r).accepted);
    const Distribution target = {{1, 1.0}};
    for (int i = 0; i < 1000; ++i) {
      const Verdict v = verify_draft(target, same, 2, r);
      CHECK(!v.accepted && v.token == 1);
    }
  }

  // Greedy is the point-mass case: keep on a match, else the target's argmax.
  {
    std::mt19937_64 r(5);
    CHECK(verify_draft({{4, 1.0}}, {{4, 1.0}}, 4, r).accepted);
    const Verdict v = verify_draft({{4, 1.0}}, {{8, 1.0}}, 8, r);
    CHECK(!v.accepted && v.token == 4);
  }

  // A draft outside its own proposal means the caller drew it from something else.
  CHECK_THROWS(verify_draft({{1, 1.0}}, {{2, 1.0}}, 1, rng));
  CHECK_THROWS(draw({}, rng));

  // A single candidate is always chosen.
  CHECK(draw(warp({{42, -5.0f}}, SamplingParams{}), rng) == 42);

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
