#pragma once

#include <cstdint>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace qwen38 {

// Defaults are the model card's thinking-mode recommendation.
struct SamplingParams {
  static constexpr int kMaxTopK = 64;  // fast GPU top-k cutoff; larger or 0 (unlimited) falls back to full-vocab sort

  float temperature = 1.0f;  // 0 selects greedy decoding
  int top_k = 20;            // 0 means "no limit"
  float top_p = 0.95f;
  float min_p = 0.0f;
  float presence_penalty = 0.0f;
  float repetition_penalty = 1.0f;
  std::optional<uint64_t> seed;

  bool greedy() const { return temperature == 0.0f; }
  bool uses_fast_topk() const { return top_k > 0 && top_k <= kMaxTopK; }
  int candidate_count() const { return top_k <= 0 || top_k > kMaxTopK ? kMaxTopK : top_k; }

  // Returns a message naming the first bad field, or nullopt when usable.
  std::optional<std::string> validate() const;
};

struct Candidate {
  int id;
  float logit;
};

struct TokenProb {
  int id;
  double prob;
};
// The distribution a token is drawn from: positive probabilities summing to 1.
using Distribution = std::vector<TokenProb>;

// `candidates` must be sorted by descending logit and already penalized.
// Order of operations: temperature, top-k (already applied by the caller's
// candidate list), softmax, min_p, top_p. Greedy gives the head with probability 1.
Distribution warp(const std::vector<Candidate>& candidates, const SamplingParams& params);
int draw(const Distribution& dist, std::mt19937_64& rng);

struct Verdict {
  int token;
  bool accepted;  // token is the draft
};
// Speculative sampling: `draft` was drawn from `proposal`. Keeps it with probability
// min(1, target/proposal), else draws from the residual max(target - proposal, 0).
// The result is distributed exactly as `target`, for any proposal that contains the draft.
Verdict verify_draft(const Distribution& target, const Distribution& proposal, int draft, std::mt19937_64& rng);

}  // namespace qwen38
