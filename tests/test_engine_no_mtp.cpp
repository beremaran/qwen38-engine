// GPU test. Needs ./repacked and ./model. With MTP off every step must commit
// exactly one token and the greedy output must equal the MTP run's, including
// after a continuation (the filler batch slots must leave no state behind). The
// parent starts one child per mode because an Engine does not release VRAM until
// process exit.
#include <unistd.h>

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

#include "include/qwen38_common.hpp"
#include "src/engine/engine.hpp"
#include "src/tokenizer/tokenizer.hpp"
#include "tests/check.hpp"

using namespace qwen38;

namespace {

constexpr int kFirst = 5;
constexpr int kSecond = 8;

std::string child_output(const std::string& self, const char* mode) {
  const std::string cmd = self + " child " + mode + " 2>/dev/null";
  FILE* pipe = popen(cmd.c_str(), "r");
  std::string out;
  char buf[256];
  while (pipe && fgets(buf, sizeof(buf), pipe)) out += buf;
  if (pipe) pclose(pipe);
  return out;
}

int run_child(bool mtp) {
  const auto tok = Tokenizer::load("model/tokenizer.json");
  EngineOptions options;
  options.gate_factor = 0.0f;
  options.max_context = 4096;
  options.mtp = mtp;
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
  std::vector<int> prompt = tok->encode("The capital of France is");
  engine->prepare(prompt, {});
  std::vector<int> first = generate(kFirst);
  std::vector<int> extended = prompt;
  extended.insert(extended.end(), first.begin(), first.end());
  engine->prepare(extended, {});
  std::vector<int> second = generate(kSecond);

  for (int t : first) std::printf("%d ", t);
  std::printf("| ");
  for (int t : second) std::printf("%d ", t);
  const DecodeStats d = engine->decode_stats();
  std::printf("\nsteps %lld proposed %lld accepted %lld\n", d.steps, d.drafts_proposed, d.drafts_accepted);
  return 0;
}

struct Result {
  std::string tokens;
  long long steps = -1, proposed = -1, accepted = -1;
};

Result parse(const std::string& out) {
  Result r;
  std::istringstream in(out);
  std::getline(in, r.tokens);
  std::string line;
  std::getline(in, line);
  // NOLINTNEXTLINE(bugprone-unchecked-string-to-number-conversion): the count check below catches bad input
  CHECK(std::sscanf(line.c_str(), "steps %lld proposed %lld accepted %lld", &r.steps, &r.proposed, &r.accepted) == 3);
  return r;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 3 && std::string(argv[1]) == "child") return run_child(std::string(argv[2]) == "mtp");
  if (!std::ifstream("repacked/qwen38_gpu_weights.bin") || !std::ifstream("model/tokenizer.json")) {
    std::fprintf(stderr, "skip: weights not found\n");
    return 77;
  }
  char self[4096];
  const ssize_t n = readlink("/proc/self/exe", self, sizeof(self) - 1);
  CHECK(n > 0);
  self[n > 0 ? n : 0] = 0;

  const Result with = parse(child_output(self, "mtp"));
  const Result without = parse(child_output(self, "plain"));
  CHECK_MSG(with.tokens.find('|') != std::string::npos, "MTP child produced no output: '" << with.tokens << "'");
  CHECK_MSG(without.tokens == with.tokens, "no-MTP output differs from MTP output:\n  " << without.tokens << "\n  " << with.tokens);
  CHECK_MSG(without.steps == kFirst + kSecond && without.proposed == 0 && without.accepted == 0,
            "no-MTP stats: steps " << without.steps << " proposed " << without.proposed << " accepted " << without.accepted);
  CHECK_MSG(with.proposed == (N_SPEC_DRAFT - 1) * with.steps, "MTP stats: steps " << with.steps << " proposed " << with.proposed);
  return qwen38_test::finish();
}
