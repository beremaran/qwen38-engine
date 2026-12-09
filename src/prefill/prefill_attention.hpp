#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "src/kv/kv_cache.hpp"
#include "src/prefill/gemm_q8.cuh"

namespace qwen38 {

// Batched attention of n consecutive tokens at positions p0.. for one attention layer.
// Owns the softmax max/sum buffer and the double-buffered staging area that cold KV positions
// are streamed through from the host store. The unnormalized output accumulator is the
// caller's scratch: [max_tokens][ATTN_Q_HEADS][ATTN_HEAD_DIM] floats, free outside run(). So is
// kv_scratch: it holds the fp16 K/V of up to kv_scratch_bytes / 4 KiB positions at a time.
class PrefillAttention {
 public:
  PrefillAttention(int max_tokens, int chunk_positions, float* acc_scratch, void* kv_scratch, size_t kv_scratch_bytes);
  ~PrefillAttention();
  PrefillAttention(const PrefillAttention&) = delete;
  PrefillAttention& operator=(const PrefillAttention&) = delete;

  size_t device_bytes() const;

  // The batch's K/V must already be in the cache's ring and written through. d_qz is
  // [n][ATTN_QZ_DIM] processed queries. The [n][ATTN_Q_DIM] gated outputs go to d_out as fp16 or,
  // when d_out is null, to q8_out quantized for the o_proj GEMM. Requires n <= kv.ring_size().
  void run(cudaStream_t stream, KvCache& kv, int layer, const float* d_qz, int n, int p0, __half* d_out, const XQ* q8_out = nullptr);

 private:
  void attend(cudaStream_t stream, const KvPos* kv, int kv_mod, int kv_base, int lo, int hi, bool causal, const float* d_qz, int n, int p0,
              bool& init);

  int max_tokens_, chunk_;
  int device_ = 0;
  float* acc_ = nullptr;
  __half* kvh_ = nullptr;
  int kvh_positions_ = 0;
  float* ml_ = nullptr;
  KvPos* stage_[2] = {nullptr, nullptr};
  KvPos* h_stage_[2] = {nullptr, nullptr};
  cudaStream_t copy_stream_ = nullptr;
  cudaEvent_t ready_[2] = {nullptr, nullptr};
  cudaEvent_t free_[2] = {nullptr, nullptr};
  cudaEvent_t written_ = nullptr;
};

}  // namespace qwen38
