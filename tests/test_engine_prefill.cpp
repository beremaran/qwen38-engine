// GPU test. Needs ./repacked and ./model. Batched prefill must leave the model in the
// state the original token-by-token prefill did: the greedy continuations below were
// recorded from that original path (commit a2c00ee, gate_factor 0, 24 tokens). The
// prompts cover a single batch, a ragged final batch, and several batches (the batch
// size here is 64 so the long prompt takes three passes).
//
// Batched prefill feeds the model fp16 activations where the original used q8, so a
// near-tie logit can flip. Output 23 of the Fibonacci prompt does (both tokens are
// fluent continuations), so only the first kMustMatch tokens are compared. A wrong KV
// entry or recurrent state derails the output within a few tokens, far before that.
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "src/engine/engine.hpp"
#include "src/tokenizer/tokenizer.hpp"
#include "tests/check.hpp"

using namespace qwen38;

namespace {

struct Reference {
  std::string prompt;
  size_t prompt_tokens;
  std::vector<int> greedy;
};

constexpr int kMustMatch = 22;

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
  if (!std::ifstream("repacked/qwen38_gpu_weights.bin") || !std::ifstream("model/tokenizer.json")) {
    std::fprintf(stderr, "skip: weights not found\n");
    return 77;
  }
  const std::vector<Reference> references = {
      {"The capital of France is", 5, {11751, 13,  198,   760, 6511,  314, 9564, 369, 19241, 13,  198,   760,
                                       6511,  314, 14898, 369, 21047, 13,  198,  760, 6511,  314, 17163, 369}},
      {"Write a Python function that returns the n-th Fibonacci number. def fib(n):", 16, {271, 248068, 198,   760,  1156, 6587,
                                                                                           264, 12654,  709,   421,  4523, 279,
                                                                                           307, 7324,   76938, 1324, 13,   6558,
                                                                                           728, 3165,   264,   4101, 11,   4145}},
      {long_prompt(), 144, {271, 760, 11316, 421,   32726, 52237, 369,  25,    2972, 623,  220,   16,
                            24,  15,  20,    16993, 52237, 4501,  2943, 15228, 421,  5324, 20665, 159029}},
  };

  const auto tok = Tokenizer::load("model/tokenizer.json");
  EngineOptions options;
  options.gate_factor = 0.0f;
  options.prefill_batch = 64;
  const auto engine = Engine::load("repacked", options);
  SamplingParams greedy;
  greedy.temperature = 0.0f;

  for (const Reference& ref : references) {
    const std::vector<int> ids = tok->encode(ref.prompt);
    CHECK_MSG(ids.size() == ref.prompt_tokens, "tokenizer drifted: " << ids.size() << " tokens");
    CHECK(engine->prepare(ids, {}).completed);
    std::vector<int> out;
    engine->generate(static_cast<int>(ref.greedy.size()), greedy, [&](int t) {
      out.push_back(t);
      return Flow::Continue;
    });
    int first_diff = 0;
    while (first_diff < (int)out.size() && first_diff < (int)ref.greedy.size() && out[first_diff] == ref.greedy[first_diff]) ++first_diff;
    CHECK_MSG(first_diff >= kMustMatch,
              "prompt of " << ids.size() << " tokens diverges from the token-by-token prefill at output " << first_diff);
  }
  return qwen38_test::finish();
}
