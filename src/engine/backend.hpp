#pragma once

#include <algorithm>
#include <functional>
#include <stdexcept>
#include <vector>

#include "src/engine/sampler.hpp"

namespace qwen38 {

enum class Flow { Continue, Stop };

enum class EndReason {
  SinkStopped,  // the sink returned Flow::Stop
  MaxTokens,    // the requested token budget is used up
  ContextFull,  // no room left in the KV window for another speculative step
};

// How the state a backend holds relates to a prompt, before prepare() touches it.
struct PrefixMatch {
  int state_tokens = 0;   // tokens the held state covers, pending token included; 0 on a fresh backend
  int common_tokens = 0;  // leading tokens the state and the prompt share
  bool reusable = false;  // the whole state is a prefix of the prompt, so prepare() keeps it
  int disk_tokens = 0;    // prompt tokens the longest stored disk checkpoint covers; 0 when none
  bool disk_ram = false;  // that checkpoint is resident in the RAM tier, at match time
  int held_tokens() const { return reusable ? state_tokens - 1 : 0; }  // the pending token is not a processed one
  bool from_disk() const { return disk_tokens > held_tokens(); }
  // Prompt tokens prepare() skips.
  int reused_tokens() const { return std::max(held_tokens(), disk_tokens); }
};

// Speculative decoding counters, cumulative over the backend's life. A step proposes
// drafts and keeps the longest run the target model agrees with, plus one real token.
struct DecodeStats {
  long long steps = 0;
  long long drafts_proposed = 0;
  long long drafts_accepted = 0;
  DecodeStats since(const DecodeStats& earlier) const {
    return {steps - earlier.steps, drafts_proposed - earlier.drafts_proposed, drafts_accepted - earlier.drafts_accepted};
  }
};

struct PrepareResult {
  int reused_tokens = 0;     // prompt tokens already in model state or restored from disk (prefix cache hit)
  int prefilled_tokens = 0;  // prompt tokens run through the model by this call
  bool completed = false;    // false when the progress callback aborted prefill
  bool restored = false;     // the state came back from a stored checkpoint (RAM tier or disk)
  long long restore_ns = 0;  // wall time of that restore, including the recurrent state copies
};

// Return false to abort. Called after every prefill batch; the batch just run stays committed.
using PrefillProgress = std::function<bool(int done, int total)>;
// Receives each generated token in order. Return Flow::Stop to end generation.
using TokenSink = std::function<Flow(int token)>;

struct ConcurrentCallbacks {
  std::function<void(const PrefixMatch&)> on_match;
  PrefillProgress on_prefill;
  std::function<void(const PrepareResult&, double prefill_seconds)> on_prepared;
  TokenSink on_token;
};

struct ConcurrentOutcome {
  PrepareResult prepared;
  EndReason end = EndReason::MaxTokens;
  DecodeStats decode_stats;
  double prefill_seconds = 0.0;
  double decode_seconds = 0.0;
};

// One conversation state, one caller at a time (or concurrent when supports_concurrent() is true).
class InferenceBackend {
 public:
  virtual ~InferenceBackend() = default;

  // Longest prompt prepare() accepts.
  virtual int max_prompt_tokens() const = 0;

  // Read-only preview of what prepare() would do with `prompt`.
  virtual PrefixMatch match_prefix(const std::vector<int>& prompt) const = 0;

  virtual DecodeStats decode_stats() const = 0;

  // Puts the model in the state "prompt consumed, last prompt token pending".
  // Reuses the previous state when it is a prefix of `prompt`; otherwise resets.
  // Throws std::invalid_argument when the prompt has fewer than 2 or more than
  // max_prompt_tokens() tokens.
  virtual PrepareResult prepare(const std::vector<int>& prompt, const PrefillProgress& progress) = 0;

  // Continues from the state left by a completed prepare() or generate().
  // Throws std::invalid_argument when `sampling` fails SamplingParams::validate().
  virtual EndReason generate(int max_new_tokens, const SamplingParams& sampling, const TokenSink& sink) = 0;

  // True when the backend runs multiple concurrent sessions safely via run_concurrent().
  virtual bool supports_concurrent() const { return false; }
  virtual ConcurrentOutcome run_concurrent(const std::vector<int>& /*prompt*/, int /*max_new_tokens*/, const SamplingParams& /*sampling*/,
                                           const ConcurrentCallbacks& /*cb*/) {
    throw std::logic_error("concurrent execution not supported by this backend");
  }
};

}  // namespace qwen38
