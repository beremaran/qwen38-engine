// GPU test. Needs ./repacked and ./model. A VRAM window of 8 positions forces almost
// the whole context through the host-RAM tier and the CPU attention workers; the
// output must equal a run whose window holds everything. The parent process starts
// one child per window because an Engine does not release VRAM until process exit.
#include <unistd.h>

#include <cstdio>
#include <fstream>
#include <string>

#include "src/engine/engine.hpp"
#include "src/tokenizer/tokenizer.hpp"
#include "tests/check.hpp"

using namespace qwen38;

namespace {

// More than 50 tokens, so window 50 also splits the context between the tiers. Streaming
// cold positions in chunks changes the fp16 accumulation order against the ring path, which
// moves logits by up to about 0.2 between windows. With this prompt every compared token
// (and every MTP draft) wins by at least 0.7, so only a real tier or ordering bug can change
// the output. The earlier prose prompt had a tie under 0.08 at the continuation and flipped
// whenever kernel summation order changed.
constexpr const char* kText =
    "import math\n\n\ndef is_perfect_square(value):\n    \"\"\"Return True when value is the square of an integer.\"\"\"\n"
    "    if value < 0:\n        return False\n    root = math.isqrt(value)\n    return root * root == value\n\n\n"
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n    if n < 2:\n";

constexpr int kFirst = 5;
constexpr int kSecond = 8;

std::string child_output(const std::string& self, int window) {
  const std::string cmd = self + " child " + std::to_string(window) + " 2>/dev/null";
  FILE* pipe = popen(cmd.c_str(), "r");
  std::string out;
  char buf[256];
  while (pipe && fgets(buf, sizeof(buf), pipe)) out += buf;
  if (pipe) pclose(pipe);
  return out;
}

int run_child(int window) {
  const auto tok = Tokenizer::load("model/tokenizer.json");
  EngineOptions options;
  options.gate_factor = 0.0f;
  options.kv_window = window;
  options.max_context = 4096;
  const auto engine = Engine::load("repacked", options);

  SamplingParams greedy;
  greedy.temperature = 0.0f;
  auto generate = [&](int count) {
    std::vector<int> out;
    engine->generate(count, greedy, [&](int t) {
      out.push_back(t);
      return Flow::Continue;
    });
    return out;
  };
  std::vector<int> prompt = tok->encode(kText);
  engine->prepare(prompt, {});
  std::vector<int> first = generate(kFirst);
  // Continue from the cached state: rejected speculative positions must not leak
  // stale K/V into the host store.
  std::vector<int> extended = prompt;
  extended.insert(extended.end(), first.begin(), first.end());
  engine->prepare(extended, {});
  std::vector<int> second = generate(kSecond);
  for (int t : first) std::printf("%d ", t);
  std::printf("| ");
  for (int t : second) std::printf("%d ", t);
  std::printf("\n");
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 3 && std::string(argv[1]) == "child") return run_child(std::stoi(argv[2]));
  if (!std::ifstream("repacked/qwen38_gpu_weights.bin") || !std::ifstream("model/tokenizer.json")) {
    std::fprintf(stderr, "skip: weights not found\n");
    return 77;
  }
  char self[4096];
  const ssize_t n = readlink("/proc/self/exe", self, sizeof(self) - 1);
  CHECK(n > 0);
  self[n > 0 ? n : 0] = 0;

  const std::string full = child_output(self, 4096);
  const std::string tiny = child_output(self, 8);
  const std::string mid = child_output(self, 50);
  CHECK_MSG(full.find('|') != std::string::npos, "child produced no output: '" << full << "'");
  CHECK_MSG(tiny == full, "window 8 differs from full window:\n  " << tiny << "  " << full);
  CHECK_MSG(mid == full, "window 50 differs from full window:\n  " << mid << "  " << full);
  return qwen38_test::finish();
}
