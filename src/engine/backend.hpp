#pragma once

#include <functional>
#include <vector>

#include "src/engine/sampler.hpp"

namespace qwen38 {

enum class Flow { Continue, Stop };

enum class EndReason {
  SinkStopped,  // the sink returned Flow::Stop
  MaxTokens,    // the requested token budget is used up
  ContextFull,  // no room left in the KV window for another speculative step
};

struct PrepareResult {
  int reused_tokens = 0;     // prompt tokens already in model state (prefix cache hit)
  int prefilled_tokens = 0;  // prompt tokens run through the model by this call
  bool completed = false;    // false when the progress callback aborted prefill
};

// Return false to abort. Called after every prefill batch; the batch just run stays committed.
using PrefillProgress = std::function<bool(int done, int total)>;
// Receives each generated token in order. Return Flow::Stop to end generation.
using TokenSink = std::function<Flow(int token)>;

// One conversation state, one caller at a time. Callers serialize access.
class InferenceBackend {
 public:
  virtual ~InferenceBackend() = default;

  // Longest prompt prepare() accepts.
  virtual int max_prompt_tokens() const = 0;

  // Puts the model in the state "prompt consumed, last prompt token pending".
  // Reuses the previous state when it is a prefix of `prompt`; otherwise resets.
  // Throws std::invalid_argument when the prompt has fewer than 2 or more than
  // max_prompt_tokens() tokens.
  virtual PrepareResult prepare(const std::vector<int>& prompt, const PrefillProgress& progress) = 0;

  // Continues from the state left by a completed prepare() or generate().
  // Throws std::invalid_argument when `sampling` fails SamplingParams::validate().
  virtual EndReason generate(int max_new_tokens, const SamplingParams& sampling, const TokenSink& sink) = 0;
};

}  // namespace qwen38
