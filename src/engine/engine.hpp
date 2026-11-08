#pragma once

#include <memory>
#include <string>

#include "src/engine/backend.hpp"

namespace qwen38 {

struct EngineStats {
  long long steps = 0;
  long long tokens = 0;
  long long drafts_accepted = 0;
  long long active_cold_neurons = 0;
  long long layer_dispatches = 0;
};

struct EngineOptions {
  // Cold-FFN neuron gate: a neuron runs when its activation exceeds this factor times
  // the group mean. The gate looks at all tokens of a speculative batch, so a token's
  // result depends on its draft companions. 0 runs every neuron and removes that
  // dependence (slow; used by exact-equality tests).
  float gate_factor = 1.15f;
  // Rows of lm_head past the tokenizer's last id are padding and must never be sampled.
  int vocab_limit = 248077;
};

// The real engine: 64-layer hybrid GPU+CPU decode with MTP speculation.
// One instance owns the GPU and 8 pinned CPU cores.
class Engine final : public InferenceBackend {
 public:
  // Reads the repacked weight files from `repacked_dir`. Throws std::runtime_error
  // when a file is missing or short.
  static std::unique_ptr<Engine> load(const std::string& repacked_dir, const EngineOptions& options = {});
  ~Engine() override;

  int max_prompt_tokens() const override;
  PrepareResult prepare(const std::vector<int>& prompt, const PrefillProgress& progress) override;
  EndReason generate(int max_new_tokens, const SamplingParams& sampling, const TokenSink& sink) override;

  const EngineStats& stats() const;

 private:
  struct Impl;
  explicit Engine(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace qwen38
