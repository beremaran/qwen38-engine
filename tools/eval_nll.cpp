// Teacher-forced accuracy eval on the real decode path (Engine::score), for changes that
// should not move the model's output: neuron splits, kernels, quantization of activations.
// Each document's first --prefill tokens (default 2, the least prepare takes) are the prompt; every later
// token up to --max-tokens is scored. A long --prefill scores tokens at depth, for long-context changes
// such as --kv-sparse-budget. The run uses the server's settings (KV window 65536, prefill batch 2048) unless
// told otherwise, so a configuration that does not fit in VRAM fails here too.
//
//   eval_nll OUT.tsv DOC... [--repacked DIR] [--reference REF.tsv] [--max-tokens N] [--prefill N]
//                           [--kv-window N] [--kv-sparse-budget N]
//
// OUT.tsv is the score file of tools/fidelity.hpp. With --reference (same documents: an
// earlier eval_nll run, or ref_logprobs on llama.cpp), it also prints the paired difference:
// argmax agreement, |delta log-prob|, the NLL shift with its standard error, and, when the
// reference lists its top tokens, a KL estimate from this run's log-probabilities at them.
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
#include "tools/fidelity.hpp"

using namespace qwen38;

int main(int argc, char** argv) {
  std::string out_path, repacked = kRepackedDir, reference_path, model_dir = "model";
  std::vector<std::string> docs;
  int max_tokens = 700, prefill = 2;
  EngineOptions options;
  options.kv_window = 65536;
  options.prefill_batch = 2048;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--repacked" && i + 1 < argc)
      repacked = argv[++i];
    else if (a == "--model-dir" && i + 1 < argc)
      model_dir = argv[++i];
    else if (a == "--reference" && i + 1 < argc)
      reference_path = argv[++i];
    else if (a == "--max-tokens" && i + 1 < argc)
      max_tokens = std::atoi(argv[++i]);
    else if (a == "--prefill" && i + 1 < argc)
      prefill = std::atoi(argv[++i]);
    else if (a == "--kv-window" && i + 1 < argc)
      options.kv_window = std::atoi(argv[++i]);
    else if (a == "--kv-sparse-budget" && i + 1 < argc)
      options.kv_sparse_budget = std::atoi(argv[++i]);
    else if (out_path.empty())
      out_path = a;
    else
      docs.push_back(a);
  }
  if (out_path.empty() || docs.empty() || prefill < 2 || max_tokens <= prefill) {
    std::fprintf(stderr,
                 "usage: eval_nll OUT.tsv DOC... [--repacked DIR] [--reference REF.tsv] [--max-tokens N > prefill]\n"
                 "                [--prefill N >= 2] [--kv-window N] [--kv-sparse-budget N]\n");
    return 2;
  }

  const std::vector<fidelity::Scored> reference = reference_path.empty() ? std::vector<fidelity::Scored>{} : fidelity::read(reference_path);
  const std::vector<std::vector<int>> all_probes = fidelity::probe_ids(reference);
  const auto tok = Tokenizer::load(model_dir + "/tokenizer.json");
  const auto engine = Engine::load(repacked, options);

  std::vector<fidelity::Scored> rows;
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
    // The reference rows of this document, in order, give the probes; a mismatch is reported by compare().
    std::vector<std::vector<int>> probes;
    for (size_t r = 0; r < reference.size(); ++r)
      if (reference[r].doc == int(d)) probes.push_back(all_probes[r]);
    if (probes.size() != rest.size()) probes.clear();
    const std::vector<TokenScore> scores = engine->score(rest, probes);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double nll = 0;
    for (size_t i = 0; i < scores.size(); ++i) {
      fidelity::Scored& r = rows.emplace_back(fidelity::Scored{int(d), int(i) + prefill, rest[i], scores[i].argmax, scores[i].logprob, {}});
      for (size_t k = 0; k < scores[i].probe_logprobs.size(); ++k) r.top.emplace_back(probes[i][k], scores[i].probe_logprobs[k]);
      nll -= scores[i].logprob;
    }
    total_nll += nll;
    std::printf("%-40s %4zu tokens  NLL %.4f  perplexity %.3f  scored at %.1f tok/s\n", docs[d].c_str(), scores.size(), nll / scores.size(),
                std::exp(nll / scores.size()), scores.size() / secs);
  }
  std::printf("all documents: %zu tokens, NLL %.4f, perplexity %.3f\n", rows.size(), total_nll / rows.size(),
              std::exp(total_nll / rows.size()));

  fidelity::write(out_path, rows);
  if (!reference.empty()) fidelity::compare(rows, reference);
  return 0;
}
