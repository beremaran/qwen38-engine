// DiskCheckpoints on a temporary directory with a small fake layout.
#include <unistd.h>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>

#include "src/kv/disk_checkpoints.hpp"
#include "tests/check.hpp"

using namespace qwen38;
namespace fs = std::filesystem;

namespace {

constexpr int kLayers = 3;
constexpr size_t kPosBytes = 8;
constexpr size_t kRecBytes = 100;  // not a multiple of 8: the checksum tail path
constexpr int kMaxPos = 4 * DiskCheckpoints::kChunk;
const CheckpointLayout kLayout{kLayers, kPosBytes, kRecBytes};

// A fake host KV store whose content at (layer, position) is derived from the token there,
// so two prompts with a common prefix have the same KV over it, as in the engine.
struct Store {
  std::vector<std::vector<char>> layers = std::vector<std::vector<char>>(kLayers, std::vector<char>(kMaxPos* kPosBytes));
  std::vector<char*> bases() {
    std::vector<char*> b(kLayers);
    for (int l = 0; l < kLayers; ++l) b[l] = layers[l].data();
    return b;
  }
  void fill(const std::vector<int>& tokens) {
    for (int l = 0; l < kLayers; ++l)
      for (size_t p = 0; p < tokens.size(); ++p)
        for (size_t b = 0; b < kPosBytes; ++b) layers[l][p * kPosBytes + b] = static_cast<char>(tokens[p] * 7 + l * 3 + b);
  }
  bool matches(const std::vector<int>& tokens, int c) const {
    for (int l = 0; l < kLayers; ++l)
      for (int p = 0; p < c; ++p)
        for (size_t b = 0; b < kPosBytes; ++b)
          if (layers[l][p * kPosBytes + b] != static_cast<char>(tokens[p] * 7 + l * 3 + b)) return false;
    return true;
  }
};

std::vector<char> recurrent_for(int c) {
  std::vector<char> r(kRecBytes);
  for (size_t i = 0; i < r.size(); ++i) r[i] = static_cast<char>(c + i);
  return r;
}

std::vector<int> tokens(int n, int seed) {
  std::vector<int> t(n);
  for (int i = 0; i < n; ++i) t[i] = (i * 31 + seed) % 50000;
  return t;
}

void save(DiskCheckpoints& d, const std::vector<int>& t, int c) {
  Store s;
  s.fill(t);
  const auto b = s.bases();
  std::vector<const char*> cb(b.begin(), b.end());
  d.save(t, c, cb.data(), recurrent_for(c));
}

// Loads checkpoint c of `prompt` into a clean store and checks every byte.
bool load_ok(DiskCheckpoints& d, const std::vector<int>& prompt, int c) {
  Store s;
  std::vector<char> rec;
  auto b = s.bases();
  return d.load(prompt, c, b.data(), rec) && s.matches(prompt, c) && rec == recurrent_for(c);
}

constexpr uint64_t kHeader = 56;  // FileHeader

uint64_t ckpt_bytes(int c) {
  return kHeader + c * sizeof(int) + kRecBytes;
}
uint64_t chunk_bytes(int n) {
  return kHeader + (uint64_t)kLayers * n * kPosBytes;
}

struct TempDir {
  std::string path;
  TempDir() {
    char tmpl[] = "/tmp/qwen38_disk_ckpt_XXXXXX";
    path = mkdtemp(tmpl);
  }
  ~TempDir() { fs::remove_all(path); }
};

void test_plan() {
  // Boundary token 9 at indexes 2 and 7; interval 4; prompt of 12, last = 11.
  const std::vector<int> p{1, 1, 9, 1, 1, 1, 1, 9, 1, 1, 1, 9};
  CHECK((checkpoint_plan(p, 0, 11, 9, 4) == std::vector<int>{3, 4, 8}));
  // The last boundary at index 11 lies at `last`, outside [0, last): the one at 7 counts.
  CHECK((checkpoint_plan(p, 3, 11, 9, 4) == std::vector<int>{4, 8}));  // C == from is already held
  CHECK((checkpoint_plan(p, 8, 11, 9, 0).empty()));
  CHECK((checkpoint_plan(p, 0, 11, -1, 0).empty()));
  CHECK((checkpoint_plan(p, 0, 12, 9, 0) == std::vector<int>{3, 12}));  // a boundary as the last committed token
  CHECK((checkpoint_plan(p, 11, 11, 9, 4).empty()));
  CHECK((checkpoint_plan(p, 5, 3, 9, 4).empty()));
  CHECK((checkpoint_plan({}, 0, 0, 9, 4).empty()));
}

void test_round_trip_and_sharing() {
  TempDir dir;
  DiskCheckpoints d(dir.path, 1ull << 30, kLayout);
  const auto a = tokens(2500, 1);
  auto b = a;
  b.resize(2100);  // shares the first two full chunks with a
  b.push_back(1);
  CHECK(d.longest_prefix(a, 2499) == 0);
  save(d, a, 2400);
  save(d, b, 2101);
  save(d, a, 2400);  // a duplicate only refreshes its use time
  d.flush();
  CHECK(d.checkpoints() == 2);
  CHECK_MSG(d.chunks() == 4, "two shared full chunks plus one tail each, got " << d.chunks());
  CHECK(d.bytes() == ckpt_bytes(2400) + ckpt_bytes(2101) + 2 * chunk_bytes(1024) + chunk_bytes(352) + chunk_bytes(53));

  CHECK(d.longest_prefix(a, 2499) == 2400);
  CHECK(d.longest_prefix(a, 2399) == 0);  // limit below the only match
  CHECK(d.longest_prefix(b, 2101) == 2101);
  auto longer_b = b;
  longer_b.push_back(5);
  CHECK(d.longest_prefix(longer_b, 1 << 20) == 2101);  // limit past the prompt is clamped
  auto diverged = a;
  diverged[2399] ^= 1;  // differs in the last token of the checkpoint
  CHECK(d.longest_prefix(diverged, 2499) == 0);
  CHECK(!load_ok(d, diverged, 2400));
  CHECK(load_ok(d, a, 2400));
  CHECK(load_ok(d, longer_b, 2101));
  CHECK(!load_ok(d, a, 0));
  CHECK(!load_ok(d, a, 2401));  // no checkpoint of that length

  // A restart finds the same index.
  DiskCheckpoints again(dir.path, 1ull << 30, kLayout);
  CHECK(again.checkpoints() == 2 && again.chunks() == 4 && again.bytes() == d.bytes());
  CHECK(load_ok(again, a, 2400));
}

void test_lru_eviction() {
  TempDir dir;
  // Room for two independent checkpoints of 500 tokens, not three.
  const uint64_t one = ckpt_bytes(500) + chunk_bytes(500);
  DiskCheckpoints d(dir.path, 2 * one + one / 2, kLayout);
  const auto a = tokens(600, 1), b = tokens(600, 2), c = tokens(600, 3);
  save(d, a, 500);
  save(d, b, 500);
  d.flush();
  CHECK(load_ok(d, a, 500));  // a is now newer than b
  save(d, c, 500);
  d.flush();
  CHECK(d.checkpoints() == 2 && d.chunks() == 2);
  CHECK(d.bytes() <= 2 * one + one / 2);
  CHECK(d.longest_prefix(a, 599) == 500);
  CHECK_MSG(d.longest_prefix(b, 599) == 0, "least recently used checkpoint must go first");
  CHECK(d.longest_prefix(c, 599) == 500);

  // Use order survives a restart, and a smaller limit evicts at startup.
  DiskCheckpoints smaller(dir.path, one + one / 2, kLayout);
  CHECK(smaller.checkpoints() == 1 && smaller.longest_prefix(c, 599) == 500);
  CHECK(fs::exists(dir.path + "/chunks") && std::distance(fs::directory_iterator(dir.path + "/chunks"), {}) == 1);
}

void test_shared_chunk_outlives_one_owner() {
  TempDir dir;
  const auto a = tokens(1500, 1);
  auto b = a;
  b[1100] += 1;
  const uint64_t full = chunk_bytes(1024);
  // Both fit, but a third unrelated one forces one out.
  const uint64_t limit = full + 2 * (ckpt_bytes(1200) + chunk_bytes(176)) + ckpt_bytes(10) + chunk_bytes(10) - 1;
  DiskCheckpoints d(dir.path, limit, kLayout);
  save(d, a, 1200);
  save(d, b, 1200);
  save(d, tokens(20, 9), 10);
  d.flush();
  CHECK(d.checkpoints() == 2);
  CHECK_MSG(load_ok(d, b, 1200), "the shared chunk must stay while b uses it");
}

void test_too_big_is_skipped() {
  TempDir dir;
  DiskCheckpoints d(dir.path, ckpt_bytes(100), kLayout);
  save(d, tokens(200, 1), 100);
  d.flush();
  CHECK(d.checkpoints() == 0 && d.bytes() == 0);
}

void test_damage() {
  TempDir dir;
  const auto a = tokens(1500, 1);
  {
    DiskCheckpoints d(dir.path, 1ull << 30, kLayout);
    save(d, a, 1300);
    d.flush();
  }
  // Flip one KV byte in the tail chunk: the load fails, and the checkpoint is gone.
  for (const auto& e : fs::directory_iterator(dir.path + "/chunks")) {
    if (fs::file_size(e.path()) != chunk_bytes(276)) continue;
    std::fstream f(e.path(), std::ios::in | std::ios::out | std::ios::binary);
    f.seekg(kHeader + 5);
    const char byte = static_cast<char>(f.get());
    f.seekp(kHeader + 5);
    f.put(static_cast<char>(byte ^ 1));
  }
  {
    DiskCheckpoints d(dir.path, 1ull << 30, kLayout);
    CHECK(d.longest_prefix(a, 1499) == 1300);  // the scan does not read payloads
    CHECK(!load_ok(d, a, 1300));
    CHECK(d.longest_prefix(a, 1499) == 0);
    CHECK(d.bytes() == 0 && d.chunks() == 0);
  }
  // A truncated checkpoint, a stray temporary and junk are dropped by the scan.
  {
    DiskCheckpoints d(dir.path, 1ull << 30, kLayout);
    save(d, a, 1300);
    d.flush();
  }
  for (const auto& e : fs::directory_iterator(dir.path + "/checkpoints")) fs::resize_file(e.path(), fs::file_size(e.path()) - 1);
  std::ofstream(dir.path + "/chunks/0000000000000001.kv.tmp") << "half";
  std::ofstream(dir.path + "/checkpoints/junk.ckpt") << "x";
  {
    DiskCheckpoints d(dir.path, 1ull << 30, kLayout);
    CHECK(d.checkpoints() == 0 && d.chunks() == 0 && d.bytes() == 0);
    CHECK(std::distance(fs::directory_iterator(dir.path + "/chunks"), {}) == 0);
    CHECK(std::distance(fs::directory_iterator(dir.path + "/checkpoints"), {}) == 0);
  }
  // Files written for another layout are not used.
  {
    DiskCheckpoints d(dir.path, 1ull << 30, kLayout);
    save(d, a, 1300);
  }
  DiskCheckpoints other(dir.path, 1ull << 30, CheckpointLayout{kLayers, kPosBytes, kRecBytes + 8});
  CHECK(other.checkpoints() == 0 && other.chunks() == 0);
}

void test_bad_arguments() {
  TempDir dir;
  DiskCheckpoints d(dir.path, 1ull << 30, kLayout);
  bool threw = false;
  try {
    Store s;
    const auto b = s.bases();
    std::vector<const char*> cb(b.begin(), b.end());
    d.save(tokens(10, 1), 10, cb.data(), std::vector<char>(kRecBytes - 1));
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
  threw = false;
  try {
    DiskCheckpoints bad("/proc/qwen38-no-such-dir", 1, kLayout);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHECK(threw);
}

// The destructor finishes every queued write: nothing is lost on shutdown.
void test_shutdown_drains() {
  TempDir dir;
  const auto a = tokens(4000, 4);
  {
    DiskCheckpoints d(dir.path, 1ull << 30, kLayout);
    for (int c = 100; c <= 4000; c += 300) save(d, a, c);
  }
  DiskCheckpoints d(dir.path, 1ull << 30, kLayout);
  CHECK(d.checkpoints() == 14);
  CHECK(d.longest_prefix(a, 4000) == 4000);  // c = 100 + 13 * 300
  CHECK(d.longest_prefix(a, 3999) == 3700);
  CHECK(load_ok(d, a, 3700));
}

}  // namespace

int main() {
  test_plan();
  test_round_trip_and_sharing();
  test_lru_eviction();
  test_shared_chunk_outlives_one_owner();
  test_too_big_is_skipped();
  test_damage();
  test_bad_arguments();
  test_shutdown_drains();
  return qwen38_test::finish();
}
