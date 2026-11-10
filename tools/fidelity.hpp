// The per-token score file that eval_nll (this engine) and ref_logprobs (llama.cpp) write,
// and the comparison of a run against a reference run on the same tokens.
//
// One line per scored token: doc, position, token, log-probability, argmax, then zero or
// more id:logprob pairs. A reference run lists its own top tokens there; a run that was
// told about a reference lists its log-probabilities for the reference's top ids, in the
// reference's order. That second form gives a KL estimate (see compare()).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace qwen38::fidelity {

struct Scored {
  int doc, pos, token, argmax;
  float logprob;
  std::vector<std::pair<int, float>> top;  // id, log-probability
};

inline std::vector<Scored> read(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot read " + path);
  std::vector<Scored> rows;
  std::string line;
  for (int n = 1; std::getline(in, line); ++n) {
    std::istringstream f(line);
    Scored r{};
    if (!(f >> r.doc >> r.pos >> r.token >> r.logprob >> r.argmax))
      throw std::runtime_error(path + ":" + std::to_string(n) + ": not a score line");
    std::string pair;
    while (f >> pair) {
      const size_t colon = pair.find(':');
      if (colon == std::string::npos) throw std::runtime_error(path + ":" + std::to_string(n) + ": bad id:logprob '" + pair + "'");
      r.top.emplace_back(std::stoi(pair.substr(0, colon)), std::stof(pair.substr(colon + 1)));
    }
    rows.push_back(std::move(r));
  }
  return rows;
}

inline void write(const std::string& path, const std::vector<Scored>& rows) {
  FILE* out = std::fopen(path.c_str(), "w");
  if (!out) throw std::runtime_error("cannot write " + path);
  for (const Scored& r : rows) {
    std::fprintf(out, "%d\t%d\t%d\t%.9g\t%d", r.doc, r.pos, r.token, r.logprob, r.argmax);
    for (const auto& [id, lp] : r.top) std::fprintf(out, "\t%d:%.7g", id, lp);
    std::fputc('\n', out);
  }
  std::fclose(out);
}

// The reference's top ids at each position: the probes a run needs for compare().
inline std::vector<std::vector<int>> probe_ids(const std::vector<Scored>& ref) {
  std::vector<std::vector<int>> ids(ref.size());
  for (size_t i = 0; i < ref.size(); ++i)
    for (const auto& [id, lp] : ref[i].top) ids[i].push_back(id);
  return ids;
}

// Prints how far `got` is from `ref` on the same tokens. Exits when the token streams differ.
//
// KL(ref || got) is estimated on the reference's top-K tokens plus one bucket for the rest
// of the vocabulary. Merging tokens can only lower a KL divergence, so the estimate is a
// lower bound; with K = 32 the bucket holds little mass on natural text. It needs `got` to
// carry its log-probabilities at the reference's ids (eval_nll --reference does that).
inline void compare(const std::vector<Scored>& got, const std::vector<Scored>& ref) {
  if (got.size() != ref.size()) {
    std::printf("reference has %zu tokens, this run %zu: not the same documents\n", ref.size(), got.size());
    std::exit(1);
  }
  size_t agree = 0, kl_n = 0;
  double sum_abs = 0, max_abs = 0, sum_d = 0, sum_d2 = 0, kl_sum = 0, kl_sum2 = 0;
  std::vector<double> kls;
  for (size_t i = 0; i < got.size(); ++i) {
    if (got[i].token != ref[i].token || got[i].doc != ref[i].doc || got[i].pos != ref[i].pos) {
      std::printf("token %zu differs from the reference: not the same documents or tokenizer\n", i);
      std::exit(1);
    }
    agree += got[i].argmax == ref[i].argmax;
    const double d = double(ref[i].logprob) - got[i].logprob;  // NLL shift, positive = worse
    sum_abs += std::fabs(d);
    max_abs = std::max(max_abs, std::fabs(d));
    sum_d += d;
    sum_d2 += d * d;

    if (ref[i].top.empty() || got[i].top.size() != ref[i].top.size()) continue;
    double kl = 0, p_head = 0, q_head = 0;
    for (size_t k = 0; k < ref[i].top.size(); ++k) {
      if (got[i].top[k].first != ref[i].top[k].first) {
        std::printf("token %zu: probe ids are not the reference's top ids\n", i);
        std::exit(1);
      }
      const double lp = ref[i].top[k].second, lq = got[i].top[k].second, p = std::exp(lp);
      kl += p * (lp - lq);
      p_head += p;
      q_head += std::exp(lq);
    }
    const double p_tail = std::max(0.0, 1.0 - p_head), q_tail = std::max(1e-12, 1.0 - q_head);
    if (p_tail > 0) kl += p_tail * std::log(p_tail / q_tail);
    kl = std::max(0.0, kl);
    kls.push_back(kl);
    kl_sum += kl;
    kl_sum2 += kl * kl;
    ++kl_n;
  }
  const double n = double(got.size());
  const double mean = sum_d / n;
  const double se = std::sqrt(std::max(0.0, sum_d2 / n - mean * mean) / n);
  const double agree_p = agree / n;
  std::printf("vs reference: argmax agreement %.2f%% +- %.2f (%zu of %zu), mean |dlogp| %.5f, max |dlogp| %.4f\n", 100.0 * agree_p,
              196.0 * std::sqrt(agree_p * (1 - agree_p) / n), agree, got.size(), sum_abs / n, max_abs);
  std::printf("              NLL shift %+.5f nats/token (standard error %.5f)\n", mean, se);
  if (kl_n) {
    std::sort(kls.begin(), kls.end());
    const double kl_mean = kl_sum / kl_n;
    const double kl_se = std::sqrt(std::max(0.0, kl_sum2 / kl_n - kl_mean * kl_mean) / kl_n);
    std::printf("              KL(ref||run) top-%zu lower bound: mean %.5f (standard error %.5f), median %.5f, p99 %.4f, max %.4f\n",
                ref[0].top.size(), kl_mean, kl_se, kls[kls.size() / 2], kls[std::min(kls.size() - 1, size_t(0.99 * kls.size()))],
                kls.back());
  }
}

}  // namespace qwen38::fidelity
