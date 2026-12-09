#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "src/prefill/prefill_attention.cuh"
#include "src/prefill/prefill_attention.hpp"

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

PrefillAttention::PrefillAttention(int max_tokens, int chunk_positions, float* acc_scratch, void* kv_scratch, size_t kv_scratch_bytes)
    : max_tokens_(max_tokens),
      chunk_(chunk_positions),
      acc_(acc_scratch),
      kvh_(static_cast<__half*>(kv_scratch)),
      kvh_positions_((int)(kv_scratch_bytes / (attn_detail::kKvPosHalves * sizeof(__half)))) {
  if (kvh_positions_ < 1) throw std::invalid_argument("PrefillAttention: the K/V scratch holds no position");
  PA_CUDA_CHECK(cudaGetDevice(&device_));
  PA_CUDA_CHECK(cudaMalloc(&ml_, (size_t)max_tokens * ATTN_Q_HEADS * 2 * sizeof(float)));
  for (int i = 0; i < 2; ++i) {
    PA_CUDA_CHECK(cudaMalloc(&stage_[i], (size_t)chunk_ * sizeof(KvPos)));
    PA_CUDA_CHECK(cudaHostAlloc(&h_stage_[i], (size_t)chunk_ * sizeof(KvPos), cudaHostAllocPortable));
    PA_CUDA_CHECK(cudaEventCreateWithFlags(&ready_[i], cudaEventDisableTiming));
    PA_CUDA_CHECK(cudaEventCreateWithFlags(&free_[i], cudaEventDisableTiming));
  }
  PA_CUDA_CHECK(cudaEventCreateWithFlags(&written_, cudaEventDisableTiming));
  PA_CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking));
}

PrefillAttention::~PrefillAttention() {
  cudaSetDevice(device_);
  cudaFree(ml_);
  for (int i = 0; i < 2; ++i) {
    cudaFree(stage_[i]);
    cudaFreeHost(h_stage_[i]);
    cudaEventDestroy(ready_[i]);
    cudaEventDestroy(free_[i]);
  }
  cudaEventDestroy(written_);
  cudaStreamDestroy(copy_stream_);
}

size_t PrefillAttention::device_bytes() const {
  return (size_t)max_tokens_ * ATTN_Q_HEADS * 2 * sizeof(float) + 2 * (size_t)chunk_ * sizeof(KvPos);
}

// Attends positions [lo, hi) of a KvPos source in pieces that fit the fp16 scratch.
void PrefillAttention::attend(cudaStream_t stream, const KvPos* kv, int kv_mod, int kv_base, int lo, int hi, bool causal, const float* d_qz,
                              int n, int p0, bool& init) {
  for (int a = lo; a < hi; a += kvh_positions_) {
    const int b = std::min(hi, a + kvh_positions_);
    cuda_prefill_kv_dequant_kernel<<<b - a, 256, 0, stream>>>(kv, kv_mod, kv_base, a, kvh_);
    const PrefillAttnRange r{kvh_, a, a, b, causal};
    launch_prefill_attention(stream, d_qz, n, p0, r, acc_, ml_, init);
    init = false;
  }
}

struct ColdStageArgs {
  KvPos* dst;
  const KvPos* src;
  size_t bytes;
};

static void CUDART_CB cold_stage_host_cb(void* user_data) {
  auto* args = static_cast<ColdStageArgs*>(user_data);
  std::memcpy(args->dst, args->src, args->bytes);
  delete args;
}

void PrefillAttention::run(cudaStream_t stream, KvCache& kv, int layer, const float* d_qz, int n, int p0, __half* d_out, const XQ* q8_out) {
  if (n < 1 || n > max_tokens_ || n > kv.ring_size()) throw std::invalid_argument("PrefillAttention::run: bad token count");
  if (p0 + n > kv.max_pos()) throw std::invalid_argument("PrefillAttention::run: positions beyond the cache");

  // The ring holds [p0 + n - ring_size, p0 + n); everything older is cold.
  const int cold = std::max(0, p0 + n - kv.ring_size());
  bool init = true;

  const KvPos* host = kv.host_layer(layer);
  if (cold > 0 && kv.is_lazy_host()) kv.flush_write_through_to(layer, cold);
  // Cold chunks are read from the host store, which the main stream filled with write_through.
  PA_CUDA_CHECK(cudaEventRecord(written_, stream));
  PA_CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, written_));
  for (int start = 0, i = 0; start < cold; start += chunk_, ++i) {
    const int buf = i % 2;
    const int len = std::min(chunk_, cold - start);
    // An event that was never recorded completes at once, so this is safe for the first two chunks.
    // It also guards the staging buffers against the kernel of the previous layer.
    PA_CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, free_[buf]));
    if (kv.is_lazy_host()) {
      // Stage mmap -> pinned h_stage_[buf] asynchronously on copy_stream_ (zero host sync!).
      auto* args = new ColdStageArgs{h_stage_[buf], host + start, (size_t)len * sizeof(KvPos)};
      PA_CUDA_CHECK(cudaLaunchHostFunc(copy_stream_, cold_stage_host_cb, args));
      PA_CUDA_CHECK(cudaMemcpyAsync(stage_[buf], h_stage_[buf], (size_t)len * sizeof(KvPos), cudaMemcpyHostToDevice, copy_stream_));
    } else {
      PA_CUDA_CHECK(cudaMemcpyAsync(stage_[buf], host + start, (size_t)len * sizeof(KvPos), cudaMemcpyHostToDevice, copy_stream_));
    }
    PA_CUDA_CHECK(cudaEventRecord(ready_[buf], copy_stream_));
    PA_CUDA_CHECK(cudaStreamWaitEvent(stream, ready_[buf]));
    attend(stream, stage_[buf], 0, start, start, start + len, false, d_qz, n, p0, init);
    PA_CUDA_CHECK(cudaEventRecord(free_[buf], stream));
  }
  attend(stream, kv.ring_layer(layer), kv.ring_size(), 0, cold, p0 + n, true, d_qz, n, p0, init);
  if (d_out)
    cuda_prefill_attn_finalize_kernel<<<dim3(ATTN_Q_HEADS, n), ATTN_HEAD_DIM, 0, stream>>>(d_qz, acc_, ml_, d_out);
  else
    cuda_prefill_attn_finalize_q8_kernel<<<dim3(ATTN_Q_HEADS, n), ATTN_HEAD_DIM, 0, stream>>>(d_qz, acc_, ml_, *q8_out);
}

}  // namespace qwen38
