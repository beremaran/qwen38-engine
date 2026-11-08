#include "src/prefill/prefill_attention.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "src/prefill/prefill_attention.cuh"

namespace qwen38 {

#define PA_CUDA_CHECK(call)                                                                                  \
  do {                                                                                                       \
    cudaError_t err = (call);                                                                                \
    if (err != cudaSuccess) {                                                                                \
      fprintf(stderr, "\n[FATAL CUDA ERROR] at %s:%d -> %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
      fflush(stderr);                                                                                        \
      exit(1);                                                                                               \
    }                                                                                                        \
  } while (0)

PrefillAttention::PrefillAttention(int max_tokens, int chunk_positions) : max_tokens_(max_tokens), chunk_(chunk_positions) {
  PA_CUDA_CHECK(cudaMalloc(&acc_, (size_t)max_tokens * ATTN_Q_HEADS * ATTN_HEAD_DIM * sizeof(float)));
  PA_CUDA_CHECK(cudaMalloc(&ml_, (size_t)max_tokens * ATTN_Q_HEADS * 2 * sizeof(float)));
  for (int i = 0; i < 2; ++i) {
    PA_CUDA_CHECK(cudaMalloc(&stage_[i], (size_t)chunk_ * sizeof(KvPos)));
    PA_CUDA_CHECK(cudaEventCreateWithFlags(&ready_[i], cudaEventDisableTiming));
    PA_CUDA_CHECK(cudaEventCreateWithFlags(&free_[i], cudaEventDisableTiming));
  }
  PA_CUDA_CHECK(cudaEventCreateWithFlags(&written_, cudaEventDisableTiming));
  PA_CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking));
}

PrefillAttention::~PrefillAttention() {
  cudaFree(acc_);
  cudaFree(ml_);
  for (int i = 0; i < 2; ++i) {
    cudaFree(stage_[i]);
    cudaEventDestroy(ready_[i]);
    cudaEventDestroy(free_[i]);
  }
  cudaEventDestroy(written_);
  cudaStreamDestroy(copy_stream_);
}

size_t PrefillAttention::device_bytes() const {
  return (size_t)max_tokens_ * ATTN_Q_HEADS * (ATTN_HEAD_DIM + 2) * sizeof(float) + 2 * (size_t)chunk_ * sizeof(KvPos);
}

void PrefillAttention::run(cudaStream_t stream, KvCache& kv, int layer, const float* d_qz, int n, int p0, __half* d_out) {
  if (n < 1 || n > max_tokens_ || n > kv.ring_size()) throw std::invalid_argument("PrefillAttention::run: bad token count");
  if (p0 + n > kv.max_pos()) throw std::invalid_argument("PrefillAttention::run: positions beyond the cache");

  // The ring holds [p0 + n - ring_size, p0 + n); everything older is cold.
  const int cold = std::max(0, p0 + n - kv.ring_size());
  bool init = true;

  const KvPos* host = kv.host_layer(layer);
  // Cold chunks are read from the host store, which the main stream filled with write_through.
  PA_CUDA_CHECK(cudaEventRecord(written_, stream));
  PA_CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, written_));
  for (int start = 0, i = 0; start < cold; start += chunk_, ++i) {
    const int buf = i % 2;
    const int len = std::min(chunk_, cold - start);
    // An event that was never recorded completes at once, so this is safe for the first two chunks.
    // It also guards the staging buffers against the kernel of the previous layer.
    PA_CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, free_[buf]));
    PA_CUDA_CHECK(cudaMemcpyAsync(stage_[buf], host + start, (size_t)len * sizeof(KvPos), cudaMemcpyHostToDevice, copy_stream_));
    PA_CUDA_CHECK(cudaEventRecord(ready_[buf], copy_stream_));
    PA_CUDA_CHECK(cudaStreamWaitEvent(stream, ready_[buf]));
    PrefillAttnRange r{stage_[buf], 0, start, start, start + len, false};
    launch_prefill_attention(stream, d_qz, n, p0, r, acc_, ml_, init);
    init = false;
    PA_CUDA_CHECK(cudaEventRecord(free_[buf], stream));
  }

  PrefillAttnRange ring{kv.ring_layer(layer), kv.ring_size(), 0, cold, p0 + n, true};
  launch_prefill_attention(stream, d_qz, n, p0, ring, acc_, ml_, init);
  cuda_prefill_attn_finalize_kernel<<<dim3(ATTN_Q_HEADS, n), ATTN_HEAD_DIM, 0, stream>>>(d_qz, acc_, ml_, d_out);
}

}  // namespace qwen38
