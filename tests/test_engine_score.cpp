// GPU test. Needs ./repacked and ./model. Engine::score feeds true tokens through the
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
  if (!std::ifstream("repacked/qwen38_gpu_weights.bin") || !std::ifstream("model/tokenizer.json")) {
    std::fprintf(stderr, "skip: weights not found\n");
    return 77;
  }
  const auto tok = Tokenizer::load("model/tokenizer.json");
  EngineOptions options;
  options.gate_factor = 0.0f;
  options.max_context = 4096;
  const auto engine = Engine::load("repacked", options);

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
  return qwen38_test::finish();
}
