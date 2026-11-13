#pragma once

#include <cuda_runtime.h>

#include <functional>
#include <vector>

#include "src/kv/kv_format.hpp"

namespace qwen38 {

struct KvConfig {
  int max_pos = KV_MAX_POS;  // positions the host store holds per layer
  int window = 16384;        // newest positions kept in VRAM per layer
  // Cold positions attended per (token, KV head), in pages of KV_PAGE. 0 attends every
  // cold position (exact). Otherwise the CPU attends page 0, the partial last page and
  // the pages with the highest score bound, up to this many positions (Quest-style).
  int sparse_budget = 0;
};

// Quantized KV cache for all attention layers, tiered across VRAM and host RAM.
//
// The host store (pinned) holds every position. A VRAM ring holds the newest
// `window` positions and is where K/V are first written; each write is copied to the
// host store right away. For a step whose first position is p0, the cold range
// [0, p0 - window + 1) is attended on the CPU workers while the GPU attends the
// rest, and a merge kernel combines the partials. A cache that fits in the window
// never touches the CPU.
class KvCache {
 public:
  // Runs a cold-range job on the CPU workers and returns when it is done.
  using CpuRunner = std::function<void(const CpuAttnJob&)>;

  KvCache(const KvConfig& config, CpuRunner run_cpu);
  ~KvCache();
  KvCache(const KvCache&) = delete;
  KvCache& operator=(const KvCache&) = delete;

  int window() const { return window_; }
  int sparse_budget() const { return budget_pages_ * KV_PAGE; }
  int max_pos() const { return max_pos_; }
  size_t device_bytes() const;
  size_t host_bytes() const;

  // The ring of a layer: position p lives in slot p % ring_size(). A slot stays valid
  // until position p + ring_size() is written.
  KvPos* ring_layer(int layer) const { return ring_ + (size_t)layer * ring_size_; }
  int ring_size() const { return ring_size_; }
  const KvPos* host_layer(int layer) const { return host_ + (size_t)layer * max_pos_; }
  KvPos* host_layer(int layer) { return host_ + (size_t)layer * max_pos_; }

  // After positions [0, n) of every layer's host store were filled from outside (a disk
  // checkpoint): copies the newest of them into the ring and forgets the page summaries.
  void restored(cudaStream_t stream, int n);

  // Copies n freshly written ring slots starting at pos0 to the host store. attend()
  // does this itself; prefill calls it for a whole batch.
  void write_through(cudaStream_t stream, int layer, int pos0, int n);

  // Attends n (1..N_SPEC_DRAFT) consecutive positions pos[0..n) of one layer. Their K/V
  // must already be written through slot(). Reads processed queries from d_qz[t]
  // and writes the gated attention output to d_out[t].
  void attend(cudaStream_t stream, int layer, int n, const int pos[], float* const d_qz[], float* const d_out[]);

 private:
  void attend_cold_sparse(CpuAttnJob job, int layer);

  int window_, max_pos_, ring_size_;
  // Positions per GPU attention split. Fixed for the cache, and the splits start at the cold
  // boundary, so a token's sums do not depend on the other tokens of its batch.
  int split_len_;
  // Sparse path. summarized_[layer] pages of pages_ are valid; a write before their end
  // invalidates the rest.
  int budget_pages_ = 0, page_stride_ = 0;
  std::vector<KvPageSummary> pages_;
  std::vector<int> summarized_;
  std::vector<float> bounds_;
  std::vector<int> sel_, sel_count_;
  KvPos* ring_ = nullptr;
  KvPos* host_ = nullptr;
  float* d_part_ = nullptr;
  float* h_q_ = nullptr;
  float* h_part_ = nullptr;
  cudaEvent_t q_ready_ = nullptr;
  CpuRunner run_cpu_;
};

}  // namespace qwen38
