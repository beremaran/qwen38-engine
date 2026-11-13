// GPU test. Needs repacked/<quant> and ./model. A prompt resumed from a disk checkpoint
// must generate exactly what the uninterrupted greedy run of that prompt generated, from
// the RAM tier and, after a restart, from the files.
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>

#include "src/engine/engine.hpp"
#include "src/kv/disk_checkpoints.hpp"
#include "src/tokenizer/tokenizer.hpp"
#include "tests/check.hpp"

using namespace qwen38;

namespace {

SamplingParams greedy() {
  SamplingParams p;
  p.temperature = 0.0f;
  return p;
}

std::vector<int> generate_all(Engine& engine, int count) {
  std::vector<int> out;
  engine.generate(count, greedy(), [&](int t) {
    out.push_back(t);
    return Flow::Continue;
  });
  return out;
}

}  // namespace

int main() {
  if (!std::ifstream(std::string(kRepackedDir) + "/qwen38_gpu_weights.bin") || !std::ifstream("model/tokenizer.json")) {
    std::fprintf(stderr, "skip: weights not found\n");
    return 77;
  }
  const auto tok = Tokenizer::load("model/tokenizer.json");
  // Under build/, not /tmp: each checkpoint holds ~157 MB of recurrent state.
  const std::string dir = "build/test_engine_disk_checkpoints." + std::to_string(getpid());
  std::filesystem::remove_all(dir);

  DiskCheckpointOptions disk;
  disk.dir = dir;
  disk.boundary_token = tok->added_token_id("<|im_end|>");
  disk.interval = 16;
  EngineOptions options;
  options.prefill_batch = 8;  // a checkpoint lands inside a batch, so batches must split there
  // A tiny VRAM window: a restore must refill a wrapped ring, and the CPU attends the cold
  // range with sparse page selection, whose page summaries a restore makes stale.
  options.kv_window = 16;
  options.kv_sparse_budget = 32;
  options.disk_checkpoints = disk;
  const std::vector<int> prompt = tok->encode(
      "<|im_start|>system\nYou answer in one short sentence.<|im_end|>\n<|im_start|>user\nWhat is the capital of France, and "
      "which river runs through it?<|im_end|>\n<|im_start|>assistant\n");
  const int n = static_cast<int>(prompt.size());
  const std::vector<int> stops = checkpoint_plan(prompt, 0, n - 1, disk.boundary_token, disk.interval);
  constexpr int kN = 16;
  const std::string base_file = dir + "/base.tokens";
  std::vector<int> base;
  // An Engine keeps its VRAM until the process ends, so the first life runs in a child
  // process. The parent has not touched CUDA yet when it forks.
  const pid_t child = fork();
  if (child == 0) {
    const auto engine = Engine::load(kRepackedDir, options);
    CHECK_MSG(stops.size() >= 3 && stops.back() < n - 1, "the prompt must give checkpoints with a tail after the last one");
    CHECK(engine->match_prefix(prompt).disk_tokens == 0);
    const PrepareResult cold = engine->prepare(prompt, {});
    CHECK(cold.completed && cold.reused_tokens == 0 && cold.prefilled_tokens == n - 1);
    base = generate_all(*engine, kN);
    CHECK(base.size() == kN);

    // An unrelated prompt replaces the held state; the disk still knows the first prompt.
    engine->prepare(tok->encode("Water boils at a temperature of"), {});
    generate_all(*engine, 4);
    const PrefixMatch match = engine->match_prefix(prompt);
    CHECK_MSG(match.from_disk() && match.disk_tokens == stops.back(), "disk " << match.disk_tokens << ", expected " << stops.back());
    CHECK_MSG(match.disk_ram, "a checkpoint saved by this process must be in the RAM tier");
    const PrepareResult resumed = engine->prepare(prompt, {});
    CHECK(resumed.completed && resumed.restored && resumed.restore_ns > 0);
    CHECK(resumed.reused_tokens == stops.back() && resumed.prefilled_tokens == n - 1 - stops.back());
    CHECK_MSG(generate_all(*engine, kN) == base, "resuming from the RAM tier changed the output");

    // A longer held state wins over a shorter disk checkpoint.
    std::vector<int> follow = prompt;
    follow.insert(follow.end(), base.begin(), base.end());
    follow.push_back(base.back());  // the held state ends with the last emitted token pending
    const PrefixMatch held = engine->match_prefix(follow);
    CHECK_MSG(held.reusable && !held.from_disk() && held.reused_tokens() == held.held_tokens(),
              "held " << held.state_tokens << " reusable " << held.reusable << " disk " << held.disk_tokens);

    // Another prompt that shares only the system message resumes from its checkpoint.
    const std::vector<int> other = tok->encode(
        "<|im_start|>system\nYou answer in one short sentence.<|im_end|>\n<|im_start|>user\nName a large ocean.<|im_end|>\n"
        "<|im_start|>assistant\n");
    const int common = static_cast<int>(std::mismatch(prompt.begin(), prompt.end(), other.begin(), other.end()).first - prompt.begin());
    int expected = 0;
    for (int s : stops)
      if (s <= common) expected = s;
    CHECK_MSG(expected >= stops.front(), "the prompts must share the system message");
    const PrepareResult shared = engine->prepare(other, {});
    CHECK_MSG(shared.reused_tokens == expected, "reused " << shared.reused_tokens << ", expected " << expected);
    CHECK(generate_all(*engine, 4).size() == 4);
    std::ofstream(base_file, std::ios::binary).write(reinterpret_cast<const char*>(base.data()), base.size() * sizeof(int));
  }  // the engine finishes its disk writes here
  if (child == 0) _exit(qwen38_test::finish());
  int status = 0;
  CHECK(child > 0 && waitpid(child, &status, 0) == child);
  CHECK_MSG(WIFEXITED(status) && WEXITSTATUS(status) == 0, "the first engine life failed, status " << status);
  base.resize(kN);
  std::ifstream(base_file, std::ios::binary).read(reinterpret_cast<char*>(base.data()), kN * sizeof(int));

  // A restart empties the RAM tier: the same checkpoint now comes from the files, with
  // the same output. With a zero budget it also stays out of RAM after the load.
  {
    options.disk_checkpoints->ram_bytes = 0;
    const auto engine = Engine::load(kRepackedDir, options);
    const PrefixMatch match = engine->match_prefix(prompt);
    CHECK_MSG(match.from_disk() && match.disk_tokens == stops.back() && !match.disk_ram,
              "disk " << match.disk_tokens << " ram " << match.disk_ram);
    const PrepareResult resumed = engine->prepare(prompt, {});
    CHECK(resumed.completed && resumed.restored && resumed.reused_tokens == stops.back());
    CHECK_MSG(generate_all(*engine, kN) == base, "resuming from the disk files changed the output");
    CHECK(!engine->match_prefix(prompt).disk_ram);
  }
  std::filesystem::remove_all(dir);
  return qwen38_test::finish();
}
