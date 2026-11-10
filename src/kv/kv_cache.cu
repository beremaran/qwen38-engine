#include <cuda_fp16.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "src/kv/kv_cache.hpp"

namespace qwen38 {

namespace {

#define KV_CUDA_CHECK(call)                                                                                  \
  do {                                                                                                       \
    cudaError_t err = (call);                                                                                \
    if (err != cudaSuccess) {                                                                                \
      fprintf(stderr, "\n[FATAL CUDA ERROR] at %s:%d -> %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
      fflush(stderr);                                                                                        \
      exit(1);                                                                                               \
    }                                                                                                        \
  } while (0)

constexpr int kPartFloats = ATTN_Q_HEADS * ATTN_PART_STRIDE;
constexpr int kPositionsPerHotSplit = 512;
constexpr int kGroup = ATTN_Q_HEADS / ATTN_KV_HEADS;

__device__ __forceinline__ float warp_allreduce_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffff, v, offset);
  return v;
}

__device__ __forceinline__ void load8(const int8_t* p, float out[8]) {
  const int2 raw = *reinterpret_cast<const int2*>(p);
  const int8_t* b = reinterpret_cast<const int8_t*>(&raw);
#pragma unroll
  for (int j = 0; j < 8; ++j) out[j] = (float)b[j];
}

// Partial attention of one query head over absolute positions [lo, hi], one block per
// (head, split). Each warp walks positions and keeps an online softmax; lane l owns
// dims [8l, 8l+8) of the head.
__global__ void cuda_kv_attn_hot_kernel(const float* __restrict__ d_qz, const KvPos* __restrict__ ring, int ring_size, int lo, int hi,
                                        float* __restrict__ part) {
  const int head = blockIdx.x;
  const int split = blockIdx.y;
  const int kv_head = head / kGroup;
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;

  const int n = hi - lo + 1;
  const int per = (n + gridDim.y - 1) / gridDim.y;
  const int begin = lo + split * per;
  const int end = min(hi + 1, begin + per);

  float q[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) q[j] = d_qz[head * 512 + lane * 8 + j] * 0.0625f;  // head_dim^-1/2

  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float m = -INFINITY, l = 0.0f;
  for (int p = begin + warp; p < end; p += 8) {
    const KvPos* kp = ring + (p % ring_size);
    float k[8];
    load8(kp->k_q + kv_head * ATTN_HEAD_DIM + lane * 8, k);
    const float ks = __half2float(__ushort_as_half(kp->k_s[kv_head * (ATTN_HEAD_DIM / KV_QBLOCK) + lane / 4]));
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) dot += q[j] * k[j];
    const float s = warp_allreduce_sum(dot * ks);

    const float m_new = fmaxf(m, s);
    const float resc = expf(m - m_new);
    const float pr = expf(s - m_new);
    l = l * resc + pr;
    float v[8];
    load8(kp->v_q + kv_head * ATTN_HEAD_DIM + lane * 8, v);
    const float vs = __half2float(__ushort_as_half(kp->v_s[kv_head * (ATTN_HEAD_DIM / KV_QBLOCK) + lane / 4])) * pr;
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = acc[j] * resc + vs * v[j];
    m = m_new;
  }

  __shared__ float s_acc[8][ATTN_HEAD_DIM];
  __shared__ float s_m[8], s_l[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) s_acc[warp][lane * 8 + j] = acc[j];
  if (lane == 0) {
    s_m[warp] = m;
    s_l[warp] = l;
  }
  __syncthreads();

  float M = -INFINITY;
  for (int w = 0; w < 8; ++w) M = fmaxf(M, s_m[w]);
  float* dst = part + ((size_t)split * ATTN_Q_HEADS + head) * ATTN_PART_STRIDE;
  const int d = threadIdx.x;
  if (M == -INFINITY) {
    dst[d] = 0.0f;
    if (d == 0) {
      dst[ATTN_PART_M] = -INFINITY;
      dst[ATTN_PART_L] = 0.0f;
    }
    return;
  }
  float out = 0.0f, L = 0.0f;
  for (int w = 0; w < 8; ++w) {
    const float scale = expf(s_m[w] - M);  // empty warps have m = -inf and weigh 0
    out += s_acc[w][d] * scale;
    L += s_l[w] * scale;
  }
  dst[d] = out;
  if (d == 0) {
    dst[ATTN_PART_M] = M;
    dst[ATTN_PART_L] = L;
  }
}

// Combines the hot partials [0, n_hot) and, when has_cold, the 8 CPU partials, then
// applies the output gate: out = softmax(...)V * sigmoid(z).
__global__ void cuda_kv_attn_merge_kernel(const float* __restrict__ part, int n_hot, int has_cold, const float* __restrict__ d_qz,
                                          float* __restrict__ d_out) {
  const int head = blockIdx.x;
  const int d = threadIdx.x;
  const int total = n_hot + (has_cold ? KV_CPU_PARTS : 0);
  auto slot_of = [&](int i) { return i < n_hot ? i : KV_MAX_HOT_SPLITS + (i - n_hot); };
  auto at = [&](int i) { return part + ((size_t)slot_of(i) * ATTN_Q_HEADS + head) * ATTN_PART_STRIDE; };

  float M = -INFINITY;
  for (int i = 0; i < total; ++i) M = fmaxf(M, at(i)[ATTN_PART_M]);
  float out = 0.0f, L = 0.0f;
  for (int i = 0; i < total; ++i) {
    const float* pi = at(i);
    const float mi = pi[ATTN_PART_M];
    if (mi == -INFINITY) continue;
    const float scale = expf(mi - M);
    out += pi[d] * scale;
    L += pi[ATTN_PART_L] * scale;
  }
  const float z = d_qz[head * 512 + ATTN_HEAD_DIM + d];
  const float gate = 1.0f / (1.0f + expf(-z));  // HF: attn_output * sigmoid(gate)
  d_out[head * ATTN_HEAD_DIM + d] = (out / L) * gate;
}

}  // namespace

KvCache::KvCache(const KvConfig& config, CpuRunner run_cpu)
    : window_(config.window), max_pos_(config.max_pos), run_cpu_(std::move(run_cpu)) {
  if (window_ < 2 * N_SPEC_DRAFT) throw std::invalid_argument("kv window too small: " + std::to_string(window_));
  if (max_pos_ < window_) window_ = max_pos_;
  ring_size_ = std::min(max_pos_, window_ + N_SPEC_DRAFT);
  if (config.sparse_budget < 0 || (config.sparse_budget > 0 && config.sparse_budget < 2 * KV_PAGE))
    throw std::invalid_argument("kv sparse budget must be 0 or at least " + std::to_string(2 * KV_PAGE));
  if (config.sparse_budget > 0) {
    budget_pages_ = config.sparse_budget / KV_PAGE;
    page_stride_ = (max_pos_ + KV_PAGE - 1) / KV_PAGE;
    pages_.resize((size_t)KV_LAYERS * page_stride_);
    summarized_.assign(KV_LAYERS, 0);
    bounds_.resize((size_t)N_SPEC_DRAFT * ATTN_KV_HEADS * page_stride_);
    sel_.resize(bounds_.size());
    sel_count_.resize(N_SPEC_DRAFT * ATTN_KV_HEADS);
  }

  KV_CUDA_CHECK(cudaMalloc(&ring_, (size_t)KV_LAYERS * ring_size_ * sizeof(KvPos)));
  KV_CUDA_CHECK(cudaMalloc(&d_part_, (size_t)N_SPEC_DRAFT * KV_PART_SLOTS * kPartFloats * sizeof(float)));
  KV_CUDA_CHECK(cudaHostAlloc(&host_, (size_t)KV_LAYERS * max_pos_ * sizeof(KvPos), cudaHostAllocPortable));
  KV_CUDA_CHECK(cudaHostAlloc(&h_q_, (size_t)N_SPEC_DRAFT * ATTN_QZ_DIM * sizeof(float), cudaHostAllocPortable));
  KV_CUDA_CHECK(cudaHostAlloc(&h_part_, (size_t)N_SPEC_DRAFT * KV_CPU_PARTS * kPartFloats * sizeof(float), cudaHostAllocPortable));
  KV_CUDA_CHECK(cudaEventCreateWithFlags(&q_ready_, cudaEventDisableTiming));
}

KvCache::~KvCache() {
  cudaFree(ring_);
  cudaFree(d_part_);
  cudaFreeHost(host_);
  cudaFreeHost(h_q_);
  cudaFreeHost(h_part_);
  cudaEventDestroy(q_ready_);
}

size_t KvCache::device_bytes() const {
  return (size_t)KV_LAYERS * ring_size_ * sizeof(KvPos) + (size_t)N_SPEC_DRAFT * KV_PART_SLOTS * kPartFloats * sizeof(float);
}

size_t KvCache::host_bytes() const {
  return (size_t)KV_LAYERS * max_pos_ * sizeof(KvPos);
}

void KvCache::restored(cudaStream_t stream, int n) {
  if (n < 0 || n > max_pos_) throw std::invalid_argument("restored: range outside the store");
  if (!summarized_.empty()) std::fill(summarized_.begin(), summarized_.end(), 0);
  for (int layer = 0; layer < KV_LAYERS; ++layer) {
    const KvPos* store = host_layer(layer);
    for (int pos0 = std::max(0, n - ring_size_); pos0 < n;) {
      const int slot_idx = pos0 % ring_size_;
      const int run = std::min(n - pos0, ring_size_ - slot_idx);  // contiguous until the ring wraps
      KV_CUDA_CHECK(
          cudaMemcpyAsync(ring_layer(layer) + slot_idx, store + pos0, (size_t)run * sizeof(KvPos), cudaMemcpyHostToDevice, stream));
      pos0 += run;
    }
  }
  KV_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void KvCache::write_through(cudaStream_t stream, int layer, int pos0, int n) {
  if (n > ring_size_ || pos0 < 0 || pos0 + n > max_pos_) throw std::invalid_argument("write_through: range outside the ring or store");
  KvPos* store = host_ + (size_t)layer * max_pos_;
  if (!summarized_.empty()) summarized_[layer] = std::min(summarized_[layer], pos0 / KV_PAGE);
  while (n > 0) {
    const int slot_idx = pos0 % ring_size_;
    const int run = std::min(n, ring_size_ - slot_idx);  // contiguous until the ring wraps
    KV_CUDA_CHECK(cudaMemcpyAsync(store + pos0, ring_layer(layer) + slot_idx, (size_t)run * sizeof(KvPos), cudaMemcpyDeviceToHost, stream));
    pos0 += run;
    n -= run;
  }
}

void KvCache::attend(cudaStream_t stream, int layer, int n, const int pos[], float* const d_qz[], float* const d_out[]) {
  if (n < 1 || n > N_SPEC_DRAFT) throw std::invalid_argument("attend: bad token count " + std::to_string(n));
  for (int t = 0; t < n; ++t) {
    if (pos[t] != pos[0] + t || pos[t] < 0 || pos[t] >= max_pos_)
      throw std::invalid_argument("attend: positions must be consecutive and in range");
  }
  write_through(stream, layer, pos[0], n);

  const int cold = std::max(0, pos[0] - window_ + 1);
  if (cold > 0) {
    for (int t = 0; t < n; ++t) {
      KV_CUDA_CHECK(cudaMemcpyAsync(h_q_ + (size_t)t * ATTN_QZ_DIM, d_qz[t], ATTN_QZ_DIM * sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
    KV_CUDA_CHECK(cudaEventRecord(q_ready_, stream));
  }

  const KvPos* ring_layer = ring_ + (size_t)layer * ring_size_;
  int n_hot[N_SPEC_DRAFT];
  for (int t = 0; t < n; ++t) {
    const int len = pos[t] - cold + 1;
    n_hot[t] = std::clamp((len + kPositionsPerHotSplit - 1) / kPositionsPerHotSplit, 1, KV_MAX_HOT_SPLITS);
    cuda_kv_attn_hot_kernel<<<dim3(ATTN_Q_HEADS, n_hot[t]), 256, 0, stream>>>(d_qz[t], ring_layer, ring_size_, cold, pos[t],
                                                                              d_part_ + (size_t)t * KV_PART_SLOTS * kPartFloats);
  }

  if (cold > 0) {
    KV_CUDA_CHECK(cudaEventSynchronize(q_ready_));
    CpuAttnJob job;
    job.store = host_layer(layer);
    job.q = h_q_;
    job.out = h_part_;
    job.ntok = n;
    job.cold_len = cold;
    if (budget_pages_ > 0 && cold / KV_PAGE > budget_pages_)
      attend_cold_sparse(job, layer);
    else
      run_cpu_(job);
    for (int t = 0; t < n; ++t) {
      KV_CUDA_CHECK(cudaMemcpyAsync(d_part_ + ((size_t)t * KV_PART_SLOTS + KV_MAX_HOT_SPLITS) * kPartFloats,
                                    h_part_ + (size_t)t * KV_CPU_PARTS * kPartFloats, (size_t)KV_CPU_PARTS * kPartFloats * sizeof(float),
                                    cudaMemcpyHostToDevice, stream));
    }
  }

  for (int t = 0; t < n; ++t) {
    cuda_kv_attn_merge_kernel<<<ATTN_Q_HEADS, ATTN_HEAD_DIM, 0, stream>>>(d_part_ + (size_t)t * KV_PART_SLOTS * kPartFloats, n_hot[t],
                                                                          cold > 0 ? 1 : 0, d_qz[t], d_out[t]);
  }
}

void KvCache::attend_cold_sparse(CpuAttnJob job, int layer) {
  const int full_pages = job.cold_len / KV_PAGE;
  job.pages = pages_.data() + (size_t)layer * page_stride_;
  job.page_stride = page_stride_;
  job.budget_pages = budget_pages_;
  job.bounds = bounds_.data();
  job.sel = sel_.data();
  job.sel_count = sel_count_.data();
  if (summarized_[layer] < full_pages) {
    job.phase = ColdPhase::Summarize;
    job.page_lo = summarized_[layer];
    job.page_hi = full_pages;
    run_cpu_(job);
    summarized_[layer] = full_pages;
  }
  job.page_lo = 1;  // page 0 is always attended
  job.page_hi = full_pages;
  for (ColdPhase phase : {ColdPhase::Bound, ColdPhase::Select, ColdPhase::Sparse}) {
    job.phase = phase;
    run_cpu_(job);
  }
}

}  // namespace qwen38
