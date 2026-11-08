#pragma once

#include <cstdint>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace qwen38 {

// Defaults are the model card's thinking-mode recommendation.
struct SamplingParams {
  static constexpr int kMaxTopK = 64;  // candidates the GPU extracts per token

  float temperature = 1.0f;  // 0 selects greedy decoding
  int top_k = 20;            // 0 means "no limit", capped at kMaxTopK
  float top_p = 0.95f;
  float min_p = 0.0f;
  float presence_penalty = 0.0f;
  float repetition_penalty = 1.0f;
  std::optional<uint64_t> seed;

  bool greedy() const { return temperature == 0.0f; }
  int candidate_count() const { return top_k <= 0 || top_k > kMaxTopK ? kMaxTopK : top_k; }

  // Returns a message naming the first bad field, or nullopt when usable.
  std::optional<std::string> validate() const;
};

struct Candidate {
  int id;
  float logit;
};

// `candidates` must be sorted by descending logit and already penalized.
// Order of operations: temperature, top-k (already applied by the caller's
// candidate list), softmax, min_p, top_p, draw.
int sample_candidates(const std::vector<Candidate>& candidates, const SamplingParams& params, std::mt19937_64& rng);

}  // namespace qwen38
