#include <chrono>
#include <cstdio>
#include <exception>

#include "src/engine/engine.hpp"
#include "src/tokenizer/tokenizer.hpp"

int main() {
  using namespace qwen38;
  constexpr int kNumGenerate = 12;
  const char* kPrompt = "The capital of France is";

  try {
    const auto tokenizer = Tokenizer::load("model/tokenizer.json");
    const auto engine = Engine::load("repacked");

    const std::vector<int> prompt = tokenizer->encode(kPrompt);
    const PrepareResult prepared = engine->prepare(prompt, {});
    std::printf("prompt \"%s\" -> %zu tokens, prefilled %d\n", kPrompt, prompt.size(), prepared.prefilled_tokens);

    std::vector<int> generated;
    const auto t0 = std::chrono::high_resolution_clock::now();
    SamplingParams greedy;
    greedy.temperature = 0.0f;
    engine->generate(kNumGenerate, greedy, [&](int token) {
      generated.push_back(token);
      return Flow::Continue;
    });
    const auto t1 = std::chrono::high_resolution_clock::now();
    const double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::printf("\n=== Full generated text ===\n\"%s", kPrompt);
    for (int id : generated) std::fputs(tokenizer->token_bytes(id).c_str(), stdout);
    std::printf("\"\ngenerated ids:");
    for (int id : generated) std::printf(" %d", id);

    const EngineStats& s = engine->stats();
    std::printf("\n\n=== MTP Speculative Decode Summary ===\n");
    std::printf("Generation steps : %lld for %zu tokens (%.2f tokens/step average, %lld/%lld drafts accepted)\n", s.steps, generated.size(),
                (double)generated.size() / (double)s.steps, s.drafts_accepted, s.steps * 2);
    std::printf("Avg Active Cold CPU Neurons / Layer-Dispatch : %.0f\n", (double)s.active_cold_neurons / (double)s.layer_dispatches);
    std::printf("End-to-End Generation Latency   : %.2f ms total, %.2f ms/token (%.1f tok/s)\n", total_ms,
                total_ms / (double)generated.size(), 1000.0 * (double)generated.size() / total_ms);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "fatal: %s\n", e.what());
    return 1;
  }
  return 0;
}
