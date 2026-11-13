// GPU test. Needs repacked/<quant> and ./model. Decode's streamed cold neurons come either from
// the KV ring's tail (resident, short context) or from host RAM through copy buffers (staged).
// Both must give bit-identical scores: the same packets go through the same kernel. One child
// process per mode, because an Engine does not release VRAM until process exit. Each child also
// scores a second, shorter prompt that does not extend the first, so the state reset after a
// longer sequence is covered too.
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "include/qwen38_quant.hpp"
#include "src/engine/engine.hpp"
#include "src/tokenizer/tokenizer.hpp"
#include "tests/check.hpp"

using namespace qwen38;

namespace {

constexpr const char* kText =
    "The streamed cold neurons of each layer are computed on the GPU. Their packets either stay in "
    "video memory or arrive through a copy engine from pinned host memory before every layer.\n";
constexpr const char* kOther = "int main() {\n  return 0;\n}\n";

std::string child_output(const std::string& self, bool cache) {
  const std::string cmd = self + " child " + (cache ? "1" : "0") + " 2>/dev/null";
  FILE* pipe = popen(cmd.c_str(), "r");
  std::string out;
  char buf[4096];
  while (pipe && fgets(buf, sizeof(buf), pipe)) out += buf;
  if (pipe) pclose(pipe);
  return out;
}

// Prints the exact bits of every scored log-probability.
void print_scores(const std::vector<TokenScore>& scores) {
  for (const TokenScore& s : scores) {
    uint32_t a, b;
    std::memcpy(&a, &s.logprob, 4);
    std::memcpy(&b, &s.argmax_logprob, 4);
    std::printf("%08x:%d:%08x ", a, s.argmax, b);
  }
  std::printf("|\n");
}

int run_child(bool cache) {
  const auto tok = Tokenizer::load("model/tokenizer.json");
  EngineOptions options;
  options.max_context = 65536;  // a ring large enough for the tails
  options.stream_cache = cache;
  const auto engine = Engine::load(kRepackedDir, options);
  for (const char* text : {kText, kOther}) {
    const std::vector<int> ids = tok->encode(text);
    const int split = static_cast<int>(ids.size()) / 3;
    engine->prepare(std::vector<int>(ids.begin(), ids.begin() + split), {});
    print_scores(engine->score(std::vector<int>(ids.begin() + split, ids.end())));
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 3 && std::string(argv[1]) == "child") return run_child(std::string(argv[2]) == "1");
  if (!std::ifstream(std::string(kRepackedDir) + "/qwen38_gpu_weights.bin") || !std::ifstream("model/tokenizer.json")) {
    std::fprintf(stderr, "skip: weights not found\n");
    return 77;
  }
  char self[4096];
  const ssize_t n = readlink("/proc/self/exe", self, sizeof(self) - 1);
  CHECK(n > 0);
  self[n > 0 ? n : 0] = 0;

  const std::string resident = child_output(self, true);
  const std::string staged = child_output(self, false);
  CHECK_MSG(resident.find('|') != std::string::npos, "child produced no output: '" << resident << "'");
  CHECK_MSG(resident == staged, "resident and staged packets give different scores:\n  " << resident << "  " << staged);
  return qwen38_test::finish();
}
