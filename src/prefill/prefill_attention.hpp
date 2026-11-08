#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "src/kv/kv_cache.hpp"

namespace qwen38 {

// Batched attention of n consecutive tokens at positions p0.. for one attention layer.
// Owns the softmax-state buffers and the double-buffered staging area that cold KV
// positions are streamed through from the host store.
class PrefillAttention {
 public:
  PrefillAttention(int max_tokens, int chunk_positions);
  ~PrefillAttention();
  PrefillAttention(const PrefillAttention&) = delete;
  PrefillAttention& operator=(const PrefillAttention&) = delete;

  size_t device_bytes() const;

  // The batch's K/V must already be in the cache's ring and written through. d_qz is
  // [n][ATTN_QZ_DIM] processed queries; d_out receives [n][ATTN_Q_DIM] gated outputs.
  // Requires n <= kv.ring_size().
  void run(cudaStream_t stream, KvCache& kv, int layer, const float* d_qz, int n, int p0, __half* d_out);

 private:
  int max_tokens_, chunk_;
  float* acc_ = nullptr;
  float* ml_ = nullptr;
  KvPos* stage_[2] = {nullptr, nullptr};
  cudaStream_t copy_stream_ = nullptr;
  cudaEvent_t ready_[2] = {nullptr, nullptr};
  cudaEvent_t free_[2] = {nullptr, nullptr};
  cudaEvent_t written_ = nullptr;
};

}  // namespace qwen38
