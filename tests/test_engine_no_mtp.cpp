// GPU test. Needs repacked/<quant> and ./model. With MTP off every step must commit
// exactly one token and the greedy output must equal the MTP run's, for several
// prompts, hundreds of tokens each, and after a continuation (the filler batch
// slots and the rejected drafts must leave no state behind). Greedy decoding with
// MTP on rejects a draft many times in every prompt, and the decoding goes on
// after each rejection, so a wrong state restore shows as a different token. The
// parent starts one child per mode because an Engine does not release VRAM until
// process exit.
#include <unistd.h>

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "include/qwen38_common.hpp"
#include "src/engine/engine.hpp"
#include "src/tokenizer/tokenizer.hpp"
#include "tests/check.hpp"

using namespace qwen38;

namespace {

constexpr int kFirst = 150;
constexpr int kSecond = 150;

// Prose, code, numbers, a repeated pattern and a non-English line: the accepted share of drafts differs between them.
const char* const kPrompts[] = {
    "The capital of France is",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "1, 2, 3, 5, 8, 13, 21, 34, 55, 89,",
    "Once upon a time, in a small village by the sea, there lived an old fisherman who",
    "abc abc abc abc abc abc abc abc abc abc abc",
    "Die Hauptstadt von Deutschland ist Berlin. Die Stadt hat",
    "Q: What is 17 times 23? Show the steps.\nA:",
};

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
  options.max_context = 4096;
  options.mtp = mtp;
  const auto engine = Engine::load(kRepackedDir, options);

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
  for (const char* text : kPrompts) {
    const std::vector<int> prompt = tok->encode(text);
    const DecodeStats before = engine->decode_stats();
    engine->prepare(prompt, {});
    std::vector<int> first = generate(kFirst);
    std::vector<int> extended = prompt;
    extended.insert(extended.end(), first.begin(), first.end());
    engine->prepare(extended, {});
    std::vector<int> second = generate(kSecond);

    for (int t : first) std::printf("%d ", t);
    std::printf("| ");
    for (int t : second) std::printf("%d ", t);
    const DecodeStats d = engine->decode_stats().since(before);
    std::printf("\nsteps %lld proposed %lld accepted %lld\n", d.steps, d.drafts_proposed, d.drafts_accepted);
  }
  return 0;
}

struct Result {
  std::string tokens;
  long long steps = -1, proposed = -1, accepted = -1;
};

// One prompt is two lines: the tokens, then the step counts.
std::vector<Result> parse(const std::string& out) {
  std::vector<Result> results;
  std::istringstream in(out);
  std::string tokens;
  while (std::getline(in, tokens)) {
    Result r;
    r.tokens = tokens;
    std::string line;
    std::getline(in, line);
    // NOLINTNEXTLINE(bugprone-unchecked-string-to-number-conversion): the count check below catches bad input
    CHECK(std::sscanf(line.c_str(), "steps %lld proposed %lld accepted %lld", &r.steps, &r.proposed, &r.accepted) == 3);
    results.push_back(r);
  }
  return results;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 3 && std::string(argv[1]) == "child") return run_child(std::string(argv[2]) == "mtp");
  if (!std::ifstream(std::string(kRepackedDir) + "/qwen38_gpu_weights.bin") || !std::ifstream("model/tokenizer.json")) {
    std::fprintf(stderr, "skip: weights not found\n");
    return 77;
  }
  char self[4096];
  const ssize_t n = readlink("/proc/self/exe", self, sizeof(self) - 1);
  CHECK(n > 0);
  self[n > 0 ? n : 0] = 0;

  const auto with = parse(child_output(self, "mtp"));
  const auto without = parse(child_output(self, "plain"));
  const size_t count = sizeof(kPrompts) / sizeof(kPrompts[0]);
  CHECK_MSG(with.size() == count && without.size() == count,
            "a child produced " << with.size() << " (MTP) and " << without.size() << " (plain) prompt results, wanted " << count);
  for (size_t i = 0; i < count && i < with.size() && i < without.size(); ++i) {
    const Result& w = with[i];
    const Result& p = without[i];
    std::printf("prompt %zu: MTP steps %lld, drafts proposed %lld, accepted %lld (%.1f%%)\n", i, w.steps, w.proposed, w.accepted,
                w.proposed ? 100.0 * w.accepted / w.proposed : 0.0);
    CHECK_MSG(w.tokens.find('|') != std::string::npos, "prompt " << i << ": MTP child produced no output: '" << w.tokens << "'");
    CHECK_MSG(p.tokens == w.tokens, "prompt " << i << ": no-MTP output differs from MTP output:\n  " << p.tokens << "\n  " << w.tokens);
    CHECK_MSG(p.steps == kFirst + kSecond && p.proposed == 0 && p.accepted == 0,
              "prompt " << i << ": no-MTP stats: steps " << p.steps << " proposed " << p.proposed << " accepted " << p.accepted);
    CHECK_MSG(w.proposed == (N_SPEC_DRAFT - 1) * w.steps, "prompt " << i << ": MTP stats: steps " << w.steps << " proposed " << w.proposed);
    // A run that never rejects a draft cannot test the state restore after a rejection.
    CHECK_MSG(w.accepted < w.proposed, "prompt " << i << ": no draft was rejected");
  }
  return qwen38_test::finish();
}
