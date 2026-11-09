// GPU test. Needs ./repacked and ./model. Runs with gate_factor 0 (every cold
// neuron active) because the production gate makes a token depend on its draft
// companions, and interrupting a run shifts those companions. With the gate
// open, every scenario must reproduce one uninterrupted greedy run exactly.
#include <algorithm>
#include <cstdio>
#include <fstream>

#include "include/qwen38_common.hpp"
#include "src/engine/engine.hpp"
#include "src/tokenizer/tokenizer.hpp"
#include "tests/check.hpp"

using namespace qwen38;

namespace {

SamplingParams greedy() {
  SamplingParams p;
  p.temperature = 0.0f;
  return p;
}

std::vector<int> generate_all(Engine& engine, int count, const SamplingParams& params = greedy()) {
  std::vector<int> out;
  engine.generate(count, params, [&](int t) {
    out.push_back(t);
    return Flow::Continue;
  });
  return out;
}

std::vector<int> slice(const std::vector<int>& v, size_t from, size_t to) {
  return {v.begin() + from, v.begin() + to};
}

std::vector<int> concat(std::vector<int> a, const std::vector<int>& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

}  // namespace

int main() {
  if (!std::ifstream("repacked/qwen38_gpu_weights.bin") || !std::ifstream("model/tokenizer.json")) {
    std::fprintf(stderr, "skip: weights not found\n");
    return 77;
  }
  const auto tok = Tokenizer::load("model/tokenizer.json");
  EngineOptions options;
  options.gate_factor = 0.0f;
  options.prefill_batch = 4;  // small batches so an abort and a ragged final batch happen on short prompts
  const auto engine = Engine::load("repacked", options);
  const std::vector<int> prompt = tok->encode("The capital of France is");
  constexpr int kN = 12;

  {
    const PrefixMatch fresh = engine->match_prefix(prompt);
    CHECK_MSG(fresh.state_tokens == 0 && fresh.common_tokens == 0 && !fresh.reusable, "a fresh engine holds no state");
  }

  // Baseline: one uninterrupted run.
  CHECK(engine->prepare(prompt, {}).completed);
  const std::vector<int> base = generate_all(*engine, kN);
  CHECK(base.size() == kN);
  {
    const DecodeStats d = engine->decode_stats();
    CHECK_MSG(d.steps > 0 && d.steps <= kN && d.drafts_proposed == (N_SPEC_DRAFT - 1) * d.steps && d.drafts_accepted >= 0 &&
                  d.drafts_accepted <= d.drafts_proposed,
              "implausible decode stats: steps " << d.steps << " proposed " << d.drafts_proposed << " accepted " << d.drafts_accepted);
  }

  // A different prompt cannot reuse state; coming back must match the baseline exactly.
  {
    const std::vector<int> other_prompt = tok->encode("Water boils at a temperature of");
    const PrefixMatch miss = engine->match_prefix(other_prompt);
    CHECK_MSG(!miss.reusable && miss.state_tokens > 0 && miss.common_tokens < miss.state_tokens, "unrelated prompt must be a miss");
    const PrepareResult other = engine->prepare(other_prompt, {});
    CHECK(other.reused_tokens == 0);
    generate_all(*engine, 4);
    const PrepareResult back = engine->prepare(prompt, {});
    CHECK(back.reused_tokens == 0);
    CHECK_MSG(generate_all(*engine, kN) == base, "reset did not clear recurrent state");
  }

  // Sink stops mid-step: committed state ends exactly at the stop token.
  {
    engine->prepare(prompt, {});
    std::vector<int> first;
    engine->generate(kN, greedy(), [&](int t) {
      first.push_back(t);
      return first.size() == 5 ? Flow::Stop : Flow::Continue;
    });
    CHECK(first == slice(base, 0, 5));

    const std::vector<int> continued = concat(prompt, first);
    const PrefixMatch hit = engine->match_prefix(continued);
    CHECK_MSG(hit.reusable && hit.common_tokens == hit.state_tokens, "continuation must be a full match");
    const PrepareResult cont = engine->prepare(continued, {});
    CHECK(hit.reused_tokens() == cont.reused_tokens);
    CHECK(cont.completed);
    CHECK_MSG(cont.prefilled_tokens == 0, "stop token should stay pending, not be re-fed: prefilled " << cont.prefilled_tokens);
    CHECK(cont.reused_tokens == static_cast<int>(prompt.size() + first.size()) - 1);
    CHECK_MSG(generate_all(*engine, kN - 5) == slice(base, 5, kN), "continuation after a mid-step stop diverged");
  }

  // Token budget ends mid-step.
  {
    engine->prepare(prompt, {});
    std::vector<int> got = generate_all(*engine, 1);
    const std::vector<int> rest = generate_all(*engine, kN - 1);
    got.insert(got.end(), rest.begin(), rest.end());
    CHECK_MSG(got == base, "max_tokens truncation corrupted state");
  }

  // Extending the prompt past the cached sequence feeds only the new tokens.
  {
    engine->prepare(prompt, {});
    const std::vector<int> head = generate_all(*engine, 5);
    const std::vector<int> extended = concat(concat(prompt, head), slice(base, 5, 7));
    const PrepareResult ext = engine->prepare(extended, {});
    CHECK(ext.completed);
    CHECK_MSG(ext.prefilled_tokens == 2, "expected 2 new tokens fed, got " << ext.prefilled_tokens);
    CHECK_MSG(generate_all(*engine, kN - 7) == slice(base, 7, kN), "continuation after prompt extension diverged");
  }

  // Aborted prefill leaves a consistent prefix state that the next call resumes.
  {
    const std::vector<int> long_prompt = tok->encode("The capital of France is Paris. The capital of Italy is");
    CHECK(long_prompt.size() > 6);
    const PrepareResult cut = engine->prepare(long_prompt, [](int done, int) { return done < 4; });
    CHECK(!cut.completed);
    CHECK_MSG(cut.prefilled_tokens == 4, "abort should stop after the first batch of 4, prefilled " << cut.prefilled_tokens);
    const PrepareResult resumed = engine->prepare(long_prompt, {});
    CHECK(resumed.completed);
    CHECK_MSG(resumed.reused_tokens == 4, "abort should keep 4 prefilled tokens, kept " << resumed.reused_tokens);

    engine->prepare(long_prompt, {});
    const std::vector<int> warm = generate_all(*engine, 6);
    engine->prepare(prompt, {});
    engine->prepare(long_prompt, {});
    CHECK_MSG(generate_all(*engine, 6) == warm, "resumed prefill differs from uninterrupted prefill");
  }

  // Seeded sampling reproduces itself and stays inside the tokenizer's vocabulary.
  {
    SamplingParams sampled;  // model-card defaults: T=1.0, top_p=0.95, top_k=20
    sampled.seed = 1234;
    engine->prepare(prompt, {});
    const std::vector<int> a = generate_all(*engine, 16, sampled);
    engine->prepare(prompt, {});
    const std::vector<int> b = generate_all(*engine, 16, sampled);
    CHECK_MSG(a == b, "same seed produced different tokens");
    for (int t : a) CHECK(t >= 0 && t < EngineOptions{}.vocab_limit);
  }

  // A strong repetition penalty keeps greedy decoding off every token already in context.
  {
    SamplingParams penalized = greedy();
    penalized.repetition_penalty = 100.0f;
    engine->prepare(prompt, {});
    const std::vector<int> out = generate_all(*engine, 10, penalized);
    std::vector<int> seen = prompt;
    for (int t : out) {
      CHECK_MSG(std::find(seen.begin(), seen.end(), t) == seen.end(), "token " << t << " repeated despite penalty");
      seen.push_back(t);
    }
  }

  // Invalid sampling parameters are rejected before any state changes.
  {
    SamplingParams bad;
    bad.top_p = 0.0f;
    engine->prepare(prompt, {});
    CHECK_THROWS(engine->generate(4, bad, [](int) { return Flow::Continue; }));
  }

  // Boundary errors.
  CHECK_THROWS(engine->prepare({760}, {}));
  CHECK_THROWS(engine->prepare({}, {}));
  CHECK_THROWS(engine->prepare({760, -1}, {}));
  CHECK_THROWS(engine->prepare({760, 99999999}, {}));
  CHECK_THROWS(engine->prepare(std::vector<int>(engine->max_prompt_tokens() + 1, 760), {}));

  return qwen38_test::finish();
}
