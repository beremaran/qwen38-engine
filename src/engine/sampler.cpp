#include "src/engine/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace qwen38 {

std::optional<std::string> SamplingParams::validate() const {
  if (!std::isfinite(temperature) || temperature < 0.0f) return "temperature must be a finite number >= 0";
  if (top_k < 0) return "top_k must be >= 0";
  if (!std::isfinite(top_p) || top_p <= 0.0f || top_p > 1.0f) return "top_p must be in (0, 1]";
  if (!std::isfinite(min_p) || min_p < 0.0f || min_p > 1.0f) return "min_p must be in [0, 1]";
  if (!std::isfinite(presence_penalty) || presence_penalty < -2.0f || presence_penalty > 2.0f) return "presence_penalty must be in [-2, 2]";
  if (!std::isfinite(repetition_penalty) || repetition_penalty <= 0.0f) return "repetition_penalty must be a finite number > 0";
  return std::nullopt;
}

int sample_candidates(const std::vector<Candidate>& candidates, const SamplingParams& params, std::mt19937_64& rng) {
  if (candidates.empty()) throw std::invalid_argument("no sampling candidates");
  if (params.greedy()) return candidates.front().id;

  std::vector<Candidate> live;
  live.reserve(candidates.size());
  for (const Candidate& c : candidates) {
    if (std::isfinite(c.logit)) live.push_back(c);
  }
  if (live.empty()) throw std::invalid_argument("every sampling candidate has a non-finite logit");

  const double top_logit = static_cast<double>(live.front().logit) / params.temperature;
  std::vector<double> prob(live.size());
  double sum = 0.0;
  for (size_t i = 0; i < live.size(); ++i) {
    prob[i] = std::exp(static_cast<double>(live[i].logit) / params.temperature - top_logit);
    sum += prob[i];
  }
  for (double& p : prob) p /= sum;

  size_t keep = prob.size();
  if (params.min_p > 0.0f) {
    const double floor = static_cast<double>(params.min_p) * prob.front();
    keep = 1;
    while (keep < prob.size() && prob[keep] >= floor) ++keep;
  }
  if (params.top_p < 1.0f) {
    double cumulative = 0.0;
    size_t nucleus = 0;
    while (nucleus < keep) {
      cumulative += prob[nucleus++];
      if (cumulative >= static_cast<double>(params.top_p)) break;
    }
    keep = std::max<size_t>(nucleus, 1);
  }

  double kept_mass = 0.0;
  for (size_t i = 0; i < keep; ++i) kept_mass += prob[i];
  double draw = std::uniform_real_distribution<double>(0.0, kept_mass)(rng);
  for (size_t i = 0; i < keep; ++i) {
    draw -= prob[i];
    if (draw < 0.0) return live[i].id;
  }
  return live[keep - 1].id;
}

}  // namespace qwen38
