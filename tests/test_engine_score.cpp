// GPU test. Needs repacked/<quant> and ./model. Engine::score feeds true tokens through the
// decode path, so on the model's own greedy output (gate factor 0, batch-independent)
// every position's argmax must be the token that was generated there. Lengths that do
// and do not fill a 4-slot step are scored, then generation resumes after a score, which
// exercises commit_step and the DeltaNet replay of a partial last step.
#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "include/qwen38_common.hpp"
#include "src/engine/engine.hpp"
#include "src/tokenizer/tokenizer.hpp"
#include "tests/check.hpp"

using namespace qwen38;

int main() {
  if (!std::ifstream(std::string(kRepackedDir) + "/qwen38_gpu_weights.bin") || !std::ifstream("model/tokenizer.json")) {
    std::fprintf(stderr, "skip: weights not found\n");
    return 77;
  }
  const auto tok = Tokenizer::load("model/tokenizer.json");
  EngineOptions options;
  options.max_context = 4096;
  const auto engine = Engine::load(kRepackedDir, options);

  bool threw = false;
  try {
    engine->score({1, 2});
  } catch (const std::logic_error&) {
    threw = true;
  }
  CHECK_MSG(threw, "score() before prepare() must throw");

  SamplingParams greedy;
  greedy.temperature = 0.0f;
  const std::vector<int> prompt = tok->encode("def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n");
  constexpr int kGenerated = 23;  // not a multiple of N_SPEC_DRAFT
  engine->prepare(prompt, {});
  std::vector<int> want;
  engine->generate(kGenerated, greedy, [&](int t) {
    want.push_back(t);
    return Flow::Continue;
  });
  CHECK(want.size() == kGenerated);

  for (const int len : {1, N_SPEC_DRAFT, 7, kGenerated}) {
    engine->prepare(prompt, {});
    const std::vector<int> part(want.begin(), want.begin() + len);
    const std::vector<TokenScore> scores = engine->score(part);
    CHECK_MSG(scores.size() == part.size(), "length " << len << ": " << scores.size() << " scores");
    for (size_t i = 0; i < scores.size(); ++i) {
      CHECK_MSG(scores[i].argmax == part[i],
                "length " << len << " position " << i << ": argmax " << scores[i].argmax << ", greedy " << part[i]);
      CHECK_MSG(std::isfinite(scores[i].logprob) && scores[i].logprob <= 0.0f, "position " << i << ": log-prob " << scores[i].logprob);
    }
    // The scored tokens are committed: greedy generation must pick up where the greedy run did.
    std::vector<int> rest;
    engine->generate(kGenerated - len, greedy, [&](int t) {
      rest.push_back(t);
      return Flow::Continue;
    });
    CHECK_MSG(std::equal(rest.begin(), rest.end(), want.begin() + len), "length " << len << ": generation after score() diverged");
  }

  engine->prepare(prompt, {});
  CHECK(engine->score({}).empty());
  threw = false;
  try {
    engine->score({want[0], options.vocab_limit});
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK_MSG(threw, "a token id past the vocabulary must throw");

  // Probes: a probe of the scored token or of the argmax returns exactly that log-probability,
  // a duplicate probe repeats it, and an empty list is allowed at any position.
  engine->prepare(prompt, {});
  const std::vector<int> part(want.begin(), want.begin() + 6);
  std::vector<std::vector<int>> probes(part.size());
  probes[0] = {part[0], part[0], 0};
  probes[2] = {};
  probes[5] = {part[5]};
  const std::vector<TokenScore> probed = engine->score(part, probes);
  CHECK(probed.size() == part.size());
  CHECK(probed[0].probe_logprobs.size() == 3 && probed[0].probe_logprobs[0] == probed[0].logprob &&
        probed[0].probe_logprobs[1] == probed[0].logprob && probed[0].probe_logprobs[2] <= probed[0].argmax_logprob);
  CHECK(probed[2].probe_logprobs.empty());
  CHECK(probed[5].probe_logprobs.size() == 1 && probed[5].probe_logprobs[0] == probed[5].argmax_logprob);

  // Malformed probes are rejected before any token is committed: the next score still
  // sees the state right after prepare().
  const auto rejects = [&](const std::vector<std::vector<int>>& bad, const char* what) {
    engine->prepare(prompt, {});
    bool rejected = false;
    try {
      engine->score(part, bad);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    CHECK_MSG(rejected, what);
    const std::vector<TokenScore> after = engine->score({part[0]});
    CHECK_MSG(after.size() == 1 && after[0].logprob == probed[0].logprob, what << ": state moved after the rejected call");
  };
  rejects(std::vector<std::vector<int>>(part.size() - 1), "fewer probe lists than tokens must throw");
  rejects(std::vector<std::vector<int>>(part.size() + 1), "more probe lists than tokens must throw");
  std::vector<std::vector<int>> out_of_range(part.size());
  out_of_range[3] = {-1};
  rejects(out_of_range, "a negative probe id must throw");
  out_of_range[3] = {options.vocab_limit};
  rejects(out_of_range, "a probe id past the vocabulary must throw");
  return qwen38_test::finish();
}
