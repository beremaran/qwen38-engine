// Collects a per-channel squared activation importance matrix (imatrix) by running
// prefill over calibration text (e.g. wiki.train.raw + code files).
//
//   compute_imatrix OUT.bin [--repacked DIR] [--model-dir DIR] [--chunks N] [--chunk-len L] FILE...
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "src/engine/engine.hpp"
#include "src/tokenizer/tokenizer.hpp"

using namespace qwen38;

int main(int argc, char** argv) {
  std::string out_path, repacked = kRepackedDir, model_dir = "model";
  int max_chunks = 128;
  int chunk_len = 512;
  std::vector<std::string> files;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--repacked" && i + 1 < argc)
      repacked = argv[++i];
    else if (a == "--model-dir" && i + 1 < argc)
      model_dir = argv[++i];
    else if (a == "--chunks" && i + 1 < argc)
      max_chunks = std::atoi(argv[++i]);
    else if (a == "--chunk-len" && i + 1 < argc)
      chunk_len = std::atoi(argv[++i]);
    else if (out_path.empty())
      out_path = a;
    else
      files.push_back(a);
  }
  if (out_path.empty() || files.empty()) {
    std::fprintf(stderr, "usage: compute_imatrix OUT.bin [--repacked DIR] [--model-dir DIR] [--chunks N] [--chunk-len L] FILE...\n");
    return 2;
  }

  const auto tok = Tokenizer::load(model_dir + "/tokenizer.json");
  std::vector<std::vector<int>> chunks;
  for (const std::string& path : files) {
    std::ifstream in(path);
    if (!in) {
      std::fprintf(stderr, "cannot read %s\n", path.c_str());
      return 1;
    }
    std::stringstream ss;
    ss << in.rdbuf();
    std::vector<int> ids = tok->encode(ss.str());
    for (size_t off = 0; off + static_cast<size_t>(chunk_len) <= ids.size() && static_cast<int>(chunks.size()) < max_chunks;
         off += static_cast<size_t>(chunk_len)) {
      chunks.emplace_back(ids.begin() + static_cast<long>(off), ids.begin() + static_cast<long>(off + chunk_len));
    }
    if (static_cast<int>(chunks.size()) >= max_chunks) break;
  }
  std::fprintf(stderr, "[imatrix] %zu chunks of %d tokens (%zu total tokens)\n", chunks.size(), chunk_len,
               chunks.size() * static_cast<size_t>(chunk_len));

  EngineOptions opts;
  opts.max_context = chunk_len + 64;
  opts.kv_window = chunk_len + 64;
  opts.prefill_batch = chunk_len;
  opts.max_sessions = 1;
  const auto engine = Engine::load(repacked, opts);

  const auto t0 = std::chrono::steady_clock::now();
  const ImatrixData im = engine->collect_imatrix(chunks);
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  im.save(out_path);
  std::fprintf(stderr, "[imatrix] saved %s (%llu tokens in %.1f s, %.0f tok/s)\n", out_path.c_str(),
               static_cast<unsigned long long>(im.n_tokens), sec, im.n_tokens / sec);
  return 0;
}
