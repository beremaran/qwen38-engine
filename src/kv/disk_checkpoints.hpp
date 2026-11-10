#pragma once

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace qwen38 {

// What one checkpoint holds. Files written for another layout are ignored and deleted.
struct CheckpointLayout {
  int layers = 0;              // KV layers
  size_t position_bytes = 0;   // KV bytes of one position in one layer
  size_t recurrent_bytes = 0;  // the state that cannot be cut back to a prefix (DeltaNet + last hidden)
};

// Positions in (from, last] where prepare() saves a checkpoint of prompt[0..C): after the
// first and the last `boundary` token (the end of the system message and of the newest
// message), and at every multiple of `interval`. Sorted, unique. boundary < 0 disables
// the boundary rule.
std::vector<int> checkpoint_plan(const std::vector<int>& prompt, int from, int last, int boundary, int interval);

// Prefix checkpoints on disk, limited to `max_bytes` and evicted least recently used first.
//
// A checkpoint of prompt[0..C) is the recurrent state at C plus the KV of [0, C). The
// recurrent state is only valid at C, so a prompt resumes from the longest checkpoint
// that is a prefix of it. KV is stored once, in chunks of kChunk positions keyed by a hash
// of every token before the chunk end, so checkpoints that share a prefix share its chunks.
//
// Files are written by one background thread. Every file carries a checksum; a file that
// fails it is deleted and the checkpoint counts as a miss.
class DiskCheckpoints {
 public:
  static constexpr int kChunk = 1024;

  // Creates `dir` when it is missing and indexes the files in it. Throws std::runtime_error
  // when the directory cannot be created.
  DiskCheckpoints(std::string dir, uint64_t max_bytes, CheckpointLayout layout);
  ~DiskCheckpoints();  // finishes the queued writes
  DiskCheckpoints(const DiskCheckpoints&) = delete;
  DiskCheckpoints& operator=(const DiskCheckpoints&) = delete;

  // Length C of the longest checkpoint whose tokens are prompt[0..C), with 1 <= C <= limit; 0 when none.
  int longest_prefix(const std::vector<int>& prompt, int limit) const;

  // Restores the checkpoint of prompt[0..c): KV position p of layer l into layer_store[l] + p * position_bytes,
  // and the recurrent state into `recurrent`. Returns false when the checkpoint is gone or a file
  // is damaged; the store then forgets it, and layer_store[l][0..c) holds garbage.
  bool load(const std::vector<int>& prompt, int c, char* const layer_store[], std::vector<char>& recurrent);

  // Stores the checkpoint of tokens[0..c). Copies the KV chunks it does not have yet before it
  // returns, and writes them later. Blocks while too much data waits for the disk. Skips a
  // checkpoint whose new data alone exceeds the limit.
  void save(const std::vector<int>& tokens, int c, const char* const layer_store[], std::vector<char> recurrent);

  void flush();            // waits until every queued write is on disk
  uint64_t bytes() const;  // stored plus queued
  size_t checkpoints() const;
  size_t chunks() const;

 private:
  struct Checkpoint {
    std::vector<int> tokens;
    uint64_t bytes = 0;
    uint64_t last_use = 0;
    bool pending = false;
  };
  struct Chunk {
    uint64_t bytes = 0;
    int refs = 0;
    bool pending = false;
  };
  struct Job {
    bool chunk = false;
    uint64_t key = 0;
    uint32_t first = 0, count = 0;
    std::vector<std::vector<char>> parts;
  };

  std::string checkpoint_path(uint64_t key) const;
  std::string chunk_path(uint64_t key) const;
  void scan();
  void writer_loop();
  void write_job(Job& job);
  // Callers hold mutex_.
  void drop_checkpoint(uint64_t key);
  void drop_chunk(uint64_t key);
  void evict();
  const Checkpoint* find(const std::vector<int>& prompt, int c, uint64_t key) const;

  std::string dir_;
  uint64_t max_bytes_;
  CheckpointLayout layout_;

  mutable std::mutex mutex_;
  std::condition_variable changed_;
  std::unordered_map<uint64_t, Checkpoint> checkpoints_;
  std::unordered_map<uint64_t, Chunk> chunks_;
  uint64_t bytes_ = 0;
  uint64_t queued_bytes_ = 0;
  uint64_t clock_ = 0;  // last_use stamps; starts past every stamp found on disk
  std::deque<Job> queue_;
  bool writing_ = false;
  bool stopping_ = false;
  std::thread writer_;
};

}  // namespace qwen38
