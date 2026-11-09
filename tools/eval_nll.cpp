// Teacher-forced accuracy eval on the real decode path (Engine::score), for changes that
// should not move the model's output: neuron splits, kernels, quantization of activations.
// Each document's first --prefill tokens (default 2, the least prepare takes) are the prompt; every later
// token up to --max-tokens is scored. A long --prefill scores tokens at depth, for long-context changes
// such as --sparse-budget. The run uses the server's settings (KV window 65536, prefill batch 2048) unless
// told otherwise, so a configuration that does not fit in VRAM fails here too.
//
//   eval_nll OUT.tsv DOC... [--repacked DIR] [--baseline BASE.tsv] [--max-tokens N] [--prefill N]
//                           [--kv-window N] [--sparse-budget N]
//
// OUT.tsv has one line per scored token: doc, position, token, log-probability, argmax.
// With --baseline (same documents), it also prints the paired difference: argmax
// agreement, mean and max |delta log-prob|, and the NLL shift with its standard error.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "src/engine/engine.hpp"
#include "src/tokenizer/tokenizer.hpp"

using namespace qwen38;

namespace {

struct Row {
  int doc, pos, token, argmax;
  float logprob;
};

std::vector<Row> read_tsv(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot read " + path);
  std::vector<Row> rows;
  Row r{};
  while (in >> r.doc >> r.pos >> r.token >> r.logprob >> r.argmax) rows.push_back(r);
  return rows;
}

void compare(const std::vector<Row>& got, const std::vector<Row>& base) {
  if (got.size() != base.size()) {
    std::printf("baseline has %zu tokens, this run %zu: not the same documents\n", base.size(), got.size());
    std::exit(1);
  }
  size_t agree = 0;
  double sum_abs = 0, max_abs = 0, sum_d = 0, sum_d2 = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    if (got[i].token != base[i].token || got[i].doc != base[i].doc) {
      std::printf("token %zu differs from the baseline: not the same documents\n", i);
      std::exit(1);
    }
    agree += got[i].argmax == base[i].argmax;
    const double d = double(base[i].logprob) - got[i].logprob;  // NLL shift, positive = worse
    sum_abs += std::fabs(d);
    max_abs = std::max(max_abs, std::fabs(d));
    sum_d += d;
    sum_d2 += d * d;
  }
  const double n = double(got.size());
  const double mean = sum_d / n;
  const double se = std::sqrt(std::max(0.0, sum_d2 / n - mean * mean) / n);
  std::printf("vs baseline: argmax agreement %.2f%% (%zu of %zu), mean |dlogp| %.5f, max |dlogp| %.4f\n", 100.0 * agree / n, agree,
              got.size(), sum_abs / n, max_abs);
  std::printf("             NLL shift %+.5f nats/token (standard error %.5f)\n", mean, se);
}

}  // namespace

int main(int argc, char** argv) {
  std::string out_path, repacked = kRepackedDir, baseline;
  std::vector<std::string> docs;
  int max_tokens = 700, prefill = 2;
  EngineOptions options;
  options.kv_window = 65536;
  options.prefill_batch = 2048;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--repacked" && i + 1 < argc)
      repacked = argv[++i];
    else if (a == "--baseline" && i + 1 < argc)
      baseline = argv[++i];
    else if (a == "--max-tokens" && i + 1 < argc)
      max_tokens = std::atoi(argv[++i]);
    else if (a == "--prefill" && i + 1 < argc)
      prefill = std::atoi(argv[++i]);
    else if (a == "--kv-window" && i + 1 < argc)
      options.kv_window = std::atoi(argv[++i]);
    else if (a == "--sparse-budget" && i + 1 < argc)
      options.kv_sparse_budget = std::atoi(argv[++i]);
    else if (out_path.empty())
      out_path = a;
    else
      docs.push_back(a);
  }
  if (out_path.empty() || docs.empty() || prefill < 2 || max_tokens <= prefill) {
    std::fprintf(stderr,
                 "usage: eval_nll OUT.tsv DOC... [--repacked DIR] [--baseline BASE.tsv] [--max-tokens N > prefill]\n"
                 "                [--prefill N >= 2] [--kv-window N] [--sparse-budget N]\n");
    return 2;
  }

  const auto tok = Tokenizer::load("model/tokenizer.json");
  const auto engine = Engine::load(repacked, options);

  std::vector<Row> rows;
  double total_nll = 0;
  for (size_t d = 0; d < docs.size(); ++d) {
    std::ifstream in(docs[d]);
    if (!in) {
      std::fprintf(stderr, "cannot read %s\n", docs[d].c_str());
      return 1;
    }
    std::stringstream text;
    text << in.rdbuf();
    std::vector<int> ids = tok->encode(text.str());
    if (ids.size() > size_t(max_tokens)) ids.resize(max_tokens);
    if (ids.size() <= size_t(prefill)) {
      std::fprintf(stderr, "%s has %zu tokens, not more than --prefill %d\n", docs[d].c_str(), ids.size(), prefill);
      return 1;
    }
    engine->prepare(std::vector<int>(ids.begin(), ids.begin() + prefill), nullptr);
    const std::vector<int> rest(ids.begin() + prefill, ids.end());
    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<TokenScore> scores = engine->score(rest);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double nll = 0;
    for (size_t i = 0; i < scores.size(); ++i) {
      rows.push_back({int(d), int(i) + prefill, rest[i], scores[i].argmax, scores[i].logprob});
      nll -= scores[i].logprob;
    }
    total_nll += nll;
    std::printf("%-40s %4zu tokens  NLL %.4f  perplexity %.3f  scored at %.1f tok/s\n", docs[d].c_str(), scores.size(), nll / scores.size(),
                std::exp(nll / scores.size()), scores.size() / secs);
  }
  std::printf("all documents: %zu tokens, NLL %.4f, perplexity %.3f\n", rows.size(), total_nll / rows.size(),
              std::exp(total_nll / rows.size()));

  FILE* out = std::fopen(out_path.c_str(), "w");
  if (!out) return std::perror(out_path.c_str()), 1;
  for (const Row& r : rows) std::fprintf(out, "%d\t%d\t%d\t%.9g\t%d\n", r.doc, r.pos, r.token, r.logprob, r.argmax);
  std::fclose(out);
  if (!baseline.empty()) compare(rows, read_tsv(baseline));
  return 0;
}
