#pragma once

// An InferenceBackend that replays prepared token scripts and records what it was asked.
#include <algorithm>
#include <deque>

#include "src/engine/backend.hpp"

namespace qwen38_test {

class ScriptedBackend final : public qwen38::InferenceBackend {
 public:
  int max_prompt_limit = 100000;
  int reused_tokens = 0;
  std::deque<std::vector<int>> scripts;  // one per generate() call
  std::vector<std::vector<int>> prompts;
  std::vector<qwen38::SamplingParams> sampling;
  std::vector<int> max_new_requested;
  int tokens_delivered = 0;

  int max_prompt_tokens() const override { return max_prompt_limit; }

  qwen38::PrepareResult prepare(const std::vector<int>& prompt, const qwen38::PrefillProgress& progress) override {
    prompts.push_back(prompt);
    qwen38::PrepareResult r;
    r.reused_tokens = reused_tokens;
    r.prefilled_tokens = static_cast<int>(prompt.size()) - 1 - reused_tokens;
    if (progress && !progress(r.prefilled_tokens, r.prefilled_tokens)) return r;
    r.completed = true;
    return r;
  }

  qwen38::EndReason generate(int max_new_tokens, const qwen38::SamplingParams& params, const qwen38::TokenSink& sink) override {
    sampling.push_back(params);
    max_new_requested.push_back(max_new_tokens);
    std::vector<int> script = scripts.empty() ? std::vector<int>{} : scripts.front();
    if (!scripts.empty()) scripts.pop_front();
    int emitted = 0;
    for (int token : script) {
      if (emitted == max_new_tokens) return qwen38::EndReason::MaxTokens;
      ++emitted;
      ++tokens_delivered;
      if (sink(token) == qwen38::Flow::Stop) return qwen38::EndReason::SinkStopped;
    }
    return qwen38::EndReason::MaxTokens;
  }
};

}  // namespace qwen38_test
