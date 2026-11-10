// GPU test. Needs repacked/<quant> and ./model. Batched prefill must leave the model in the
// state the token-by-token decode path does. For each prompt, the batched prefill and a
// greedy continuation come first; then the decode path (Engine::score, teacher forced
// from the first two tokens) runs over the prompt and that continuation, and its
// argmax at each continuation position must be the generated token. The reference
// comes from the same weights, so the test holds for every weight quant. The prompts
// cover a single batch, a ragged final batch, and several batches (the batch size here
// is 64 so the long prompt takes three passes).
//
// Batched prefill rounds differently from the decode path (int8 and fp16 GEMMs, other
// summation orders), so a near-tie can flip: the 144-token prompt has one (two tokens at
// 0.077 nats apart). The continuation is teacher forced, so every position stays comparable:
// each generated token must be the decode argmax or within kNearTie nats of it. A wrong KV
// entry or recurrent state makes the continuation unlikely under the decode path at once.
#include <cstdio>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "src/engine/engine.hpp"
#include "src/tokenizer/tokenizer.hpp"
#include "tests/check.hpp"

using namespace qwen38;

namespace {

constexpr int kGenerate = 24;
constexpr float kNearTie = 0.15f;

std::string long_prompt() {
  const char* sentences[] = {"The river Danube flows through ten countries before reaching the Black Sea. ",
                             "In 1905 Albert Einstein published four papers that changed physics. ",
                             "A binary search tree keeps its keys ordered so lookups take logarithmic time. ",
                             "The monsoon season brings heavy rain to much of South Asia between June and September. ",
                             "Photosynthesis converts light, water and carbon dioxide into sugar and oxygen. ",
                             "The printing press let books spread faster than scribes ever could. "};
  std::string text;
  for (int i = 0; i < 9; ++i) text += sentences[i % 6];
  return text + "Question: which sentence above mentions Einstein? Answer:";
}

}  // namespace

int main() {
  if (!std::ifstream(std::string(kRepackedDir) + "/qwen38_gpu_weights.bin") || !std::ifstream("model/tokenizer.json")) {
    std::fprintf(stderr, "skip: weights not found\n");
    return 77;
  }
  const std::vector<std::pair<std::string, size_t>> prompts = {
      {"The capital of France is", 5},
      {"Write a Python function that returns the n-th Fibonacci number. def fib(n):", 16},
      {long_prompt(), 144},
  };

  const auto tok = Tokenizer::load("model/tokenizer.json");
  EngineOptions options;
  options.prefill_batch = 64;
  const auto engine = Engine::load(kRepackedDir, options);
  SamplingParams greedy;
  greedy.temperature = 0.0f;

  for (const auto& [prompt, prompt_tokens] : prompts) {
    const std::vector<int> ids = tok->encode(prompt);
    CHECK_MSG(ids.size() == prompt_tokens, "tokenizer drifted: " << ids.size() << " tokens");
    CHECK(engine->prepare(ids, {}).completed);
    std::vector<int> out;
    engine->generate(kGenerate, greedy, [&](int t) {
      out.push_back(t);
      return Flow::Continue;
    });
    CHECK(out.size() == size_t(kGenerate));

    CHECK(engine->prepare({ids[0], ids[1]}, {}).completed);
    std::vector<int> forced(ids.begin() + 2, ids.end());
    forced.insert(forced.end(), out.begin(), out.end());
    const std::vector<TokenScore> scores = engine->score(forced);
    CHECK(scores.size() == forced.size());
    const size_t base = ids.size() - 2;
    for (int i = 0; i < kGenerate && base + i < scores.size(); ++i) {
      const TokenScore& sc = scores[base + i];
      CHECK_MSG(sc.argmax == out[i] || sc.argmax_logprob - sc.logprob < kNearTie,
                "prompt of " << ids.size() << " tokens, output " << i << ": batched prefill chose a token "
                             << sc.argmax_logprob - sc.logprob << " nats below the decode path's argmax");
    }
  }
  return qwen38_test::finish();
}
