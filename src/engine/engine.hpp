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
  // Positions the KV cache can hold; the model's full window is 262144. The host
  // store costs 2176 bytes per position per attention layer (17 layers), pinned.
  int max_context = 262144;
  // Newest positions kept in VRAM per layer (17 * 2176 bytes each). Older positions
  // are attended on the CPU, so a larger window is faster at long context.
  int kv_window = 8192;
  // Prompt tokens per prefill pass; clamped to the KV window. Each pass reads every
  // weight once, so larger batches prefill faster until compute bound.
  int prefill_batch = 512;
  // MTP speculation: draft two extra tokens per step and keep the ones the model
  // confirms. Off, every step commits exactly one token and no draft is computed.
  bool mtp = true;
};

// A teacher-forced token: its log-probability under the model, and the model's own top token there.
struct TokenScore {
  float logprob;
  int argmax;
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
  DecodeStats decode_stats() const override;
  PrefixMatch match_prefix(const std::vector<int>& prompt) const override;
  PrepareResult prepare(const std::vector<int>& prompt, const PrefillProgress& progress) override;
  EndReason generate(int max_new_tokens, const SamplingParams& sampling, const TokenSink& sink) override;
  // After prepare(prompt), feeds `continuation` through the decode path (the kernels and
  // CPU split generate() uses), N_SPEC_DRAFT tokens per step, and scores each token.
  // The tokens are committed, as generated ones would be.
  std::vector<TokenScore> score(const std::vector<int>& continuation);

  const EngineStats& stats() const;

 private:
  struct Impl;
  explicit Engine(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace qwen38
