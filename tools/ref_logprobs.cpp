// Teacher-forced reference scores from llama.cpp, in the score file format of
// tools/fidelity.hpp, for eval_nll --reference. Run it on the BF16 GGUF to get the
// fidelity reference, and on a quantized GGUF (with --reference) to see how far
// llama.cpp's own quant is from BF16 on the same tokens.
//
//   ref_logprobs MODEL.gguf OUT.tsv DOC... [--prefill N] [--max-tokens N] [--top K]
//                [--reference REF.tsv] [--gpu-layers N] [--threads N]
//
// Each document's first --prefill tokens are context; every later token up to --max-tokens
// is scored, as in eval_nll. Without --reference each line lists the model's top-K tokens;
// with it, the log-probabilities at the reference's top ids, and the comparison is printed.
// Log-probabilities are normalized over the engine's vocabulary (EngineOptions::vocab_limit),
// so both sides use the same support.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "llama.h"
#include "src/engine/engine.hpp"
#include "tools/fidelity.hpp"

using namespace qwen38;

namespace {

std::vector<llama_token> tokenize(const llama_vocab* vocab, const std::string& text) {
  int n = -llama_tokenize(vocab, text.data(), int32_t(text.size()), nullptr, 0, false, false);
  std::vector<llama_token> ids(n);
  if (llama_tokenize(vocab, text.data(), int32_t(text.size()), ids.data(), n, false, false) != n)
    throw std::runtime_error("tokenize failed");
  return ids;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_path, out_path, reference_path;
  std::vector<std::string> docs;
  int prefill = 2, max_tokens = 700, top_k = 32, gpu_layers = 0, threads = int(std::thread::hardware_concurrency());
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    const bool has = i + 1 < argc;
    if (a == "--prefill" && has)
      prefill = std::atoi(argv[++i]);
    else if (a == "--max-tokens" && has)
      max_tokens = std::atoi(argv[++i]);
    else if (a == "--top" && has)
      top_k = std::atoi(argv[++i]);
    else if (a == "--reference" && has)
      reference_path = argv[++i];
    else if (a == "--gpu-layers" && has)
      gpu_layers = std::atoi(argv[++i]);
    else if (a == "--threads" && has)
      threads = std::atoi(argv[++i]);
    else if (model_path.empty())
      model_path = a;
    else if (out_path.empty())
      out_path = a;
    else
      docs.push_back(a);
  }
  if (docs.empty() || prefill < 1 || max_tokens <= prefill || top_k < 1) {
    std::fprintf(stderr,
                 "usage: ref_logprobs MODEL.gguf OUT.tsv DOC... [--prefill N >= 1] [--max-tokens N > prefill] [--top K >= 1]\n"
                 "                    [--reference REF.tsv] [--gpu-layers N] [--threads N]\n");
    return 2;
  }
  const std::vector<fidelity::Scored> reference = reference_path.empty() ? std::vector<fidelity::Scored>{} : fidelity::read(reference_path);
  const std::vector<std::vector<int>> probes = fidelity::probe_ids(reference);

  llama_backend_init();
  llama_model_params mp = llama_model_default_params();
  mp.n_gpu_layers = gpu_layers;
  llama_model* model = llama_model_load_from_file(model_path.c_str(), mp);
  if (!model) return std::fprintf(stderr, "cannot load %s\n", model_path.c_str()), 1;
  const llama_vocab* vocab = llama_model_get_vocab(model);
  const int n_vocab = std::min(llama_vocab_n_tokens(vocab), EngineOptions{}.vocab_limit);
  const int batch = 2048;

  std::vector<fidelity::Scored> rows;
  for (size_t d = 0; d < docs.size(); ++d) {
    std::ifstream in(docs[d]);
    if (!in) return std::fprintf(stderr, "cannot read %s\n", docs[d].c_str()), 1;
    std::stringstream text;
    text << in.rdbuf();
    std::vector<llama_token> ids = tokenize(vocab, text.str());
    if (ids.size() > size_t(max_tokens)) ids.resize(max_tokens);
    if (ids.size() <= size_t(prefill)) return std::fprintf(stderr, "%s is not longer than --prefill\n", docs[d].c_str()), 1;

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = uint32_t(ids.size());
    cp.n_batch = batch;
    cp.n_ubatch = batch;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context* ctx = llama_init_from_model(model, cp);
    if (!ctx) return std::fprintf(stderr, "cannot create a context of %zu tokens\n", ids.size()), 1;

    const auto t0 = std::chrono::steady_clock::now();
    llama_batch b = llama_batch_init(batch, 0, 1);
    std::vector<double> lp(n_vocab);
    std::vector<int> order(n_vocab);
    double nll = 0;
    size_t scored = 0;
    for (size_t start = 0; start + 1 < ids.size(); start += batch) {
      // Position p's logits predict token p + 1; only predictions of tokens >= prefill are kept.
      const size_t end = std::min(ids.size() - 1, start + batch);
      b.n_tokens = 0;
      for (size_t p = start; p < end; ++p) {
        const int k = b.n_tokens++;
        b.token[k] = ids[p];
        b.pos[k] = llama_pos(p);
        b.n_seq_id[k] = 1;
        b.seq_id[k][0] = 0;
        b.logits[k] = p + 1 >= size_t(prefill);
      }
      if (llama_decode(ctx, b) != 0) return std::fprintf(stderr, "llama_decode failed at %zu\n", start), 1;
      for (size_t p = std::max(start, size_t(prefill) - 1); p < end; ++p) {
        const float* logits = llama_get_logits_ith(ctx, int32_t(p - start));
        double max_logit = logits[0];
        int best = 0;
        for (int v = 1; v < n_vocab; ++v)
          if (logits[v] > max_logit) max_logit = logits[best = v];
        double sum = 0;
        for (int v = 0; v < n_vocab; ++v) sum += std::exp(double(logits[v]) - max_logit);
        const double log_norm = max_logit + std::log(sum);
        for (int v = 0; v < n_vocab; ++v) lp[v] = double(logits[v]) - log_norm;

        const int token = ids[p + 1];
        fidelity::Scored& r = rows.emplace_back(fidelity::Scored{int(d), int(p + 1), token, best, float(lp[token]), {}});
        if (reference.empty()) {
          for (int v = 0; v < n_vocab; ++v) order[v] = v;
          std::partial_sort(order.begin(), order.begin() + top_k, order.end(), [&](int x, int y) { return lp[x] > lp[y]; });
          for (int k = 0; k < top_k; ++k) r.top.emplace_back(order[k], float(lp[order[k]]));
        } else if (rows.size() <= probes.size()) {
          for (int id : probes[rows.size() - 1]) r.top.emplace_back(id, float(lp[id]));
        }
        nll -= lp[token];
        ++scored;
      }
      std::fprintf(stderr, "\r%s: %zu of %zu tokens", docs[d].c_str(), end + 1, ids.size());
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("\n%-40s %4zu tokens  NLL %.4f  perplexity %.3f  in %.0f s\n", docs[d].c_str(), scored, nll / scored,
                std::exp(nll / scored), secs);
    llama_batch_free(b);
    llama_free(ctx);
  }
  fidelity::write(out_path, rows);
  if (!reference.empty()) fidelity::compare(rows, reference);
  llama_model_free(model);
  return 0;
}
