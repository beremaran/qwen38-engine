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

Distribution warp(const std::vector<Candidate>& candidates, const SamplingParams& params) {
  if (candidates.empty()) throw std::invalid_argument("no sampling candidates");
  std::vector<Candidate> live;
  live.reserve(candidates.size());
  for (const Candidate& c : candidates) {
    if (std::isfinite(c.logit)) live.push_back(c);
  }
  if (live.empty()) throw std::invalid_argument("every sampling candidate has a non-finite logit");
  if (params.greedy()) return {{live.front().id, 1.0}};

  const double top_logit = static_cast<double>(live.front().logit) / params.temperature;
  Distribution dist(live.size());
  double sum = 0.0;
  for (size_t i = 0; i < live.size(); ++i) {
    dist[i] = {live[i].id, std::exp(static_cast<double>(live[i].logit) / params.temperature - top_logit)};
    sum += dist[i].prob;
  }
  for (TokenProb& t : dist) t.prob /= sum;

  size_t keep = dist.size();
  if (params.min_p > 0.0f) {
    const double floor = static_cast<double>(params.min_p) * dist.front().prob;
    keep = 1;
    while (keep < dist.size() && dist[keep].prob >= floor) ++keep;
  }
  if (params.top_p < 1.0f) {
    double cumulative = 0.0;
    size_t nucleus = 0;
    while (nucleus < keep) {
      cumulative += dist[nucleus++].prob;
      if (cumulative >= static_cast<double>(params.top_p)) break;
    }
    keep = std::max<size_t>(nucleus, 1);
  }
  dist.resize(keep);
  double kept_mass = 0.0;
  for (const TokenProb& t : dist) kept_mass += t.prob;
  for (TokenProb& t : dist) t.prob /= kept_mass;
  return dist;
}

int draw(const Distribution& dist, std::mt19937_64& rng) {
  if (dist.empty()) throw std::invalid_argument("draw from an empty distribution");
  double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
  for (const TokenProb& t : dist) {
    u -= t.prob;
    if (u < 0.0) return t.id;
  }
  return dist.back().id;
}

namespace {
double prob_of(const Distribution& dist, int id) {
  for (const TokenProb& t : dist)
    if (t.id == id) return t.prob;
  return 0.0;
}
}  // namespace

Verdict verify_draft(const Distribution& target, const Distribution& proposal, int draft, std::mt19937_64& rng) {
  const double q = prob_of(proposal, draft);
  if (q <= 0.0) throw std::invalid_argument("the draft is not in its proposal distribution");
  const double p = prob_of(target, draft);
  if (p >= q || std::uniform_real_distribution<double>(0.0, 1.0)(rng) * q < p) return {draft, true};

  Distribution residual;
  double mass = 0.0;
  for (const TokenProb& t : target) {
    const double r = t.prob - prob_of(proposal, t.id);
    if (r > 0.0) {
      residual.push_back({t.id, r});
      mass += r;
    }
  }
  // A rejection means p(draft) < q(draft), so some other token has p > q; only
  // rounding can leave the residual empty, and then the target itself is correct.
  if (mass <= 0.0) return {draw(target, rng), false};
  for (TokenProb& t : residual) t.prob /= mass;
  return {draw(residual, rng), false};
}

}  // namespace qwen38
