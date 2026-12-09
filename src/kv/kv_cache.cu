#include <cuda_fp16.h>
#include <sys/mman.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "src/kv/attn_mma.cuh"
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
constexpr int kMinSplitLen = 64;  // positions per GPU attention split, at least
constexpr int kSplitAlign = 32;   // whole MMA tiles per split
constexpr int kGroup = ATTN_Q_HEADS / ATTN_KV_HEADS;

// The tokens of one attend() call: query+gate rows, last attended position, partials.
struct AttnTokens {
  const float* qz[N_SPEC_DRAFT];
  int hi[N_SPEC_DRAFT];  // ascending: the tokens are consecutive
  float* part[N_SPEC_DRAFT];
  int n;
};

namespace mma_attn {
using namespace attn_mma;
constexpr int kTile = 32;                     // positions per shared-memory tile
constexpr int kRows = kGroup * N_SPEC_DRAFT;  // query rows: token r / kGroup, head r % kGroup
constexpr int kMTiles = (kRows + 15) / 16;    // m16 tiles of rows
constexpr int kHalfDim = ATTN_HEAD_DIM / 2;
constexpr int kThreads = 64 * kMTiles;  // a warp pair per m-tile, splitting the head dims
constexpr int kTileBytes = kTile * kKvRow;
static_assert(kMTiles == 2 && kTile % 16 == 0, "the layout below assumes 2 m-tiles");
}  // namespace mma_attn

// Partial attention of every query of one KV head over positions [lo + split * per, ...), one
// block per (KV head, split), on tensor cores: the rows of S = Q K^T are the kGroup heads of the
// group for each token (fp16 Q, fp32 sums). Each 32-position tile of K and V is dequantized once
// into shared memory (int8 * fp16 scale rounded once to fp16, as prefill does), so each position is
// read from VRAM once for all heads and tokens. The warps of a pair split the 256 head dims and add
// their halves of S through shared memory, as in cuda_prefill_attn_kernel. Token t sees positions
// up to hi[t]; a row that sees none writes an empty partial (m = -inf).
__global__ void __launch_bounds__(mma_attn::kThreads)
    cuda_kv_attn_mma_kernel(AttnTokens tk, const KvPos* __restrict__ ring, int ring_size, int lo, int per) {
  using namespace mma_attn;
  __shared__ __align__(128) uint8_t s_k[kTileBytes];
  __shared__ __align__(128) uint8_t s_v[kTileBytes];
  __shared__ __align__(16) float s_x[2 * kMTiles][16 * 32];  // each warp's half of S

  const int kv_head = blockIdx.x;
  const int split = blockIdx.y;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int g = lane / 4, t4 = lane % 4;
  const int mt = warp / 2, half = warp % 2;
  const int begin = lo + split * per;
  const int end = min(tk.hi[tk.n - 1] + 1, begin + per);
  const int n_rows = tk.n * kGroup;
  const int row[2] = {mt * 16 + g, mt * 16 + g + 8};
  int row_hi[2];  // last position the row sees; begin - 1 for a padding row
#pragma unroll
  for (int h2 = 0; h2 < 2; ++h2) row_hi[h2] = row[h2] < n_rows ? tk.hi[row[h2] / kGroup] : begin - 1;

  // This warp's 128 dims of Q as A fragments, pre-scaled by head_dim^-1/2.
  uint32_t qa[kHalfDim / 16][4];
#pragma unroll
  for (int kc = 0; kc < kHalfDim / 16; ++kc) {
    const int d0 = half * kHalfDim + kc * 16 + 2 * t4;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = row[i % 2], d = d0 + (i / 2) * 8;
      float2 v = make_float2(0.0f, 0.0f);
      if (r < n_rows) v = *reinterpret_cast<const float2*>(tk.qz[r / kGroup] + (kv_head * kGroup + r % kGroup) * 512 + d);
      qa[kc][i] = pack_half2(v.x * 0.0625f, v.y * 0.0625f);
    }
  }

  float o[kHalfDim / 8][4];
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};  // rows g and g+8; l is this lane's partial
#pragma unroll
  for (int nd = 0; nd < kHalfDim / 8; ++nd) o[nd][0] = o[nd][1] = o[nd][2] = o[nd][3] = 0.0f;

  // Tile staging, software-pipelined: the raw int8 values and scales of the next tile are loaded
  // into registers (all loads in flight at once) while the current tile computes.
  constexpr int kChunks = 2 * kTile * 32 / kThreads;  // 8-value chunks per thread and tile
  static_assert(kChunks * kThreads == 2 * kTile * 32, "whole chunks per thread");
  uint2 raw[kChunks];
  uint16_t raw_sc[kChunks];
  const auto fetch = [&](int tile_base) {
    const int slot0 = tile_base % ring_size;
#pragma unroll
    for (int j = 0; j < kChunks; ++j) {
      const int i = threadIdx.x + j * kThreads;
      const int tensor = i / (kTile * 32), key = (i % (kTile * 32)) / 32, c = i % 32;
      raw[j] = make_uint2(0, 0);
      raw_sc[j] = 0;
      if (tile_base + key < end) {
        const int slot = slot0 + key < ring_size ? slot0 + key : slot0 + key - ring_size;
        const KvPos& kp = ring[slot];
        const int idx = kv_head * ATTN_HEAD_DIM + c * 8;
        raw[j] = *reinterpret_cast<const uint2*>((tensor ? kp.v_q : kp.k_q) + idx);
        raw_sc[j] = (tensor ? kp.v_s : kp.k_s)[idx / KV_QBLOCK];
      }
    }
  };
  if (begin < end) fetch(begin);
  for (int base = begin; base < end; base += kTile) {
    __syncthreads();  // every warp is done with the previous tile
                      // Positions past the range have zero values and scales, so they dequantize to zeros.
#pragma unroll
    for (int j = 0; j < kChunks; ++j) {
      const int i = threadIdx.x + j * kThreads;
      const int tensor = i / (kTile * 32), key = (i % (kTile * 32)) / 32, c = i % 32;
      *reinterpret_cast<uint4*>((tensor ? s_v : s_k) + swz(key, c * 16)) = dequant8(raw[j], __ushort_as_half(raw_sc[j]));
    }
    __syncthreads();
    if (base + kTile < end) fetch(base + kTile);  // lands while this tile computes

    // This half's part of S for 16 rows x kTile positions.
    float s[kTile / 8][4];
#pragma unroll
    for (int nt = 0; nt < kTile / 8; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
#pragma unroll
    for (int kc = 0; kc < kHalfDim / 16; ++kc) {
#pragma unroll
      for (int p = 0; p < kTile / 16; ++p) {
        uint32_t b[4];
        ldsm_x4(b, s_k + swz(p * 16 + lane % 8 + (lane / 16) * 8, (half * kHalfDim + kc * 16 + ((lane / 8) % 2) * 8) * 2));
        const uint32_t b0[2] = {b[0], b[1]}, b1[2] = {b[2], b[3]};
        mma16816(s[2 * p], qa[kc], b0);
        mma16816(s[2 * p + 1], qa[kc], b1);
      }
    }
    // Add the partner's half: both warps of the pair end with the same full S.
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
      reinterpret_cast<float4*>(s_x[warp])[nt * 32 + lane] = make_float4(s[nt][0], s[nt][1], s[nt][2], s[nt][3]);
    asm volatile("bar.sync %0, 64;\n" ::"r"(1 + mt));
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const float4 o4 = reinterpret_cast<const float4*>(s_x[warp ^ 1])[nt * 32 + lane];
      s[nt][0] += o4.x;
      s[nt][1] += o4.y;
      s[nt][2] += o4.z;
      s[nt][3] += o4.w;
    }

    // Mask, then update the running max and rescale.
    float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int nt = 0; nt < kTile / 8; ++nt) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int p = base + nt * 8 + t4 * 2 + (i & 1);
        if (p >= end || p > row_hi[i >> 1]) s[nt][i] = -INFINITY;
        mx[i >> 1] = fmaxf(mx[i >> 1], s[nt][i]);
      }
    }
    float scale[2];
#pragma unroll
    for (int h2 = 0; h2 < 2; ++h2) {
      mx[h2] = fmaxf(mx[h2], __shfl_xor_sync(0xffffffff, mx[h2], 1));
      mx[h2] = fmaxf(mx[h2], __shfl_xor_sync(0xffffffff, mx[h2], 2));
      const float m_new = fmaxf(m[h2], mx[h2]);
      scale[h2] = (m_new == -INFINITY || m_new == m[h2]) ? 1.0f : __expf(m[h2] - m_new);  // m == -inf gives 0 below
      m[h2] = m_new;
      l[h2] *= scale[h2];
    }
    if (!__all_sync(0xffffffff, scale[0] == 1.0f && scale[1] == 1.0f)) {
#pragma unroll
      for (int nd = 0; nd < kHalfDim / 8; ++nd) {
        o[nd][0] *= scale[0];
        o[nd][1] *= scale[0];
        o[nd][2] *= scale[1];
        o[nd][3] *= scale[1];
      }
    }
#pragma unroll
    for (int nt = 0; nt < kTile / 8; ++nt) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float mrow = m[i >> 1];
        const float pr = (mrow == -INFINITY || s[nt][i] == -INFINITY) ? 0.0f : __expf(s[nt][i] - mrow);
        s[nt][i] = pr;
        l[i >> 1] += pr;
      }
    }

    // This half's O += P V.
#pragma unroll
    for (int kc = 0; kc < kTile / 16; ++kc) {
      uint32_t a[4];
      a[0] = pack_half2(s[2 * kc][0], s[2 * kc][1]);
      a[1] = pack_half2(s[2 * kc][2], s[2 * kc][3]);
      a[2] = pack_half2(s[2 * kc + 1][0], s[2 * kc + 1][1]);
      a[3] = pack_half2(s[2 * kc + 1][2], s[2 * kc + 1][3]);
#pragma unroll
      for (int q = 0; q < kHalfDim / 16; ++q) {
        uint32_t b[4];
        ldsm_x4_trans(b, s_v + swz(kc * 16 + lane % 8 + ((lane / 8) % 2) * 8, (half * kHalfDim + q * 16 + (lane / 16) * 8) * 2));
        const uint32_t b0[2] = {b[0], b[1]}, b1[2] = {b[2], b[3]};
        mma16816(o[2 * q], a, b0);
        mma16816(o[2 * q + 1], a, b1);
      }
    }
  }

  // The partials: l is summed over the 4 lanes that share a row; both warps of a pair hold the
  // same m and l, the first writes them.
#pragma unroll
  for (int h2 = 0; h2 < 2; ++h2) {
    l[h2] += __shfl_xor_sync(0xffffffff, l[h2], 1);
    l[h2] += __shfl_xor_sync(0xffffffff, l[h2], 2);
    const int r = row[h2];
    if (r >= n_rows) continue;
    float* dst = tk.part[r / kGroup] + ((size_t)split * ATTN_Q_HEADS + kv_head * kGroup + r % kGroup) * ATTN_PART_STRIDE;
    if (t4 == 0 && half == 0) {
      dst[ATTN_PART_M] = m[h2];
      dst[ATTN_PART_L] = l[h2];
    }
#pragma unroll
    for (int nd = 0; nd < kHalfDim / 8; ++nd)
      *reinterpret_cast<float2*>(dst + half * kHalfDim + nd * 8 + t4 * 2) = make_float2(o[nd][h2 * 2], o[nd][h2 * 2 + 1]);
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
    : window_(config.window),
      max_pos_(config.max_pos),
      device_(config.device),
      n_layers_(config.n_layers),
      lazy_host_(config.lazy_host),
      run_cpu_(std::move(run_cpu)) {
  if (window_ < 2 * N_SPEC_DRAFT) throw std::invalid_argument("kv window too small: " + std::to_string(window_));
  if (n_layers_ < 1) throw std::invalid_argument("kv n_layers must be >= 1");
  if (max_pos_ < window_) window_ = max_pos_;
  ring_size_ = std::min(max_pos_, window_ + N_SPEC_DRAFT);
  split_len_ = (ring_size_ + KV_MAX_HOT_SPLITS - 1) / KV_MAX_HOT_SPLITS;
  split_len_ = std::max(kMinSplitLen, (split_len_ + kSplitAlign - 1) / kSplitAlign * kSplitAlign);
  if (config.sparse_budget < 0 || (config.sparse_budget > 0 && config.sparse_budget < 2 * KV_PAGE))
    throw std::invalid_argument("kv sparse budget must be 0 or at least " + std::to_string(2 * KV_PAGE));
  if (config.sparse_budget > 0) {
    budget_pages_ = config.sparse_budget / KV_PAGE;
    page_stride_ = (max_pos_ + KV_PAGE - 1) / KV_PAGE;
    pages_.resize((size_t)n_layers_ * page_stride_);
    summarized_.assign(n_layers_, 0);
    bounds_.resize((size_t)N_SPEC_DRAFT * ATTN_KV_HEADS * page_stride_);
    sel_.resize(bounds_.size());
    sel_count_.resize(N_SPEC_DRAFT * ATTN_KV_HEADS);
  }

  KV_CUDA_CHECK(cudaSetDevice(device_));
  KV_CUDA_CHECK(cudaMalloc(&ring_, (size_t)n_layers_ * ring_size_ * sizeof(KvPos)));
  KV_CUDA_CHECK(cudaMalloc(&d_part_, (size_t)N_SPEC_DRAFT * KV_PART_SLOTS * kPartFloats * sizeof(float)));
  const size_t hbytes = (size_t)n_layers_ * max_pos_ * sizeof(KvPos);
  if (lazy_host_) {
    void* p = mmap(nullptr, hbytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) throw std::runtime_error("KvCache: mmap failed for lazy host store");
    madvise(p, hbytes, MADV_HUGEPAGE);
    host_ = static_cast<KvPos*>(p);
    h_wt_cap_ = 2048;
    KV_CUDA_CHECK(cudaHostAlloc(&h_wt_, (size_t)h_wt_cap_ * sizeof(KvPos), cudaHostAllocPortable));
    KV_CUDA_CHECK(cudaStreamCreateWithFlags(&wt_stream_, cudaStreamNonBlocking));
    KV_CUDA_CHECK(cudaEventCreateWithFlags(&wt_ready_, cudaEventDisableTiming));
  } else {
    KV_CUDA_CHECK(cudaHostAlloc(&host_, hbytes, cudaHostAllocPortable));
  }
  KV_CUDA_CHECK(cudaHostAlloc(&h_q_, (size_t)N_SPEC_DRAFT * ATTN_QZ_DIM * sizeof(float), cudaHostAllocPortable));
  KV_CUDA_CHECK(cudaHostAlloc(&h_part_, (size_t)N_SPEC_DRAFT * KV_CPU_PARTS * kPartFloats * sizeof(float), cudaHostAllocPortable));
  KV_CUDA_CHECK(cudaEventCreateWithFlags(&q_ready_, cudaEventDisableTiming));
}

KvCache::~KvCache() {
  cudaSetDevice(device_);
  if (wt_stream_) {
    cudaStreamSynchronize(wt_stream_);
    cudaStreamDestroy(wt_stream_);
  }
  if (wt_ready_) cudaEventDestroy(wt_ready_);
  if (h_wt_) cudaFreeHost(h_wt_);
  cudaFree(ring_);
  cudaFree(d_part_);
  if (lazy_host_) {
    if (host_) munmap(host_, (size_t)n_layers_ * max_pos_ * sizeof(KvPos));
  } else {
    cudaFreeHost(host_);
  }
  cudaFreeHost(h_q_);
  cudaFreeHost(h_part_);
  cudaEventDestroy(q_ready_);
}

void KvCache::flush_write_through() const {
  if (wt_stream_) {
    KV_CUDA_CHECK(cudaSetDevice(device_));
    KV_CUDA_CHECK(cudaStreamSynchronize(wt_stream_));
  }
}

void KvCache::flush_write_through_to(int layer, int end_pos) const {
  if (!wt_stream_ || end_pos <= 0) return;
  if (wt_flushed_pos_[layer].load(std::memory_order_acquire) >= end_pos) return;
  flush_write_through();
}

size_t KvCache::device_bytes() const {
  return (size_t)n_layers_ * ring_size_ * sizeof(KvPos) + (size_t)N_SPEC_DRAFT * KV_PART_SLOTS * kPartFloats * sizeof(float);
}

size_t KvCache::host_bytes() const {
  return (size_t)n_layers_ * max_pos_ * sizeof(KvPos);
}

void KvCache::restored(cudaStream_t stream, int n) {
  if (n < 0 || n > max_pos_) throw std::invalid_argument("restored: range outside the store");
  KV_CUDA_CHECK(cudaSetDevice(device_));
  if (!summarized_.empty()) std::fill(summarized_.begin(), summarized_.end(), 0);
  for (int layer = 0; layer < n_layers_; ++layer) {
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

struct WtCopyArgs {
  KvPos* dst;
  const KvPos* src;
  size_t bytes;
  std::atomic<int>* flushed_pos;
  int end_pos;
};

static void CUDART_CB wt_copy_host_cb(void* user_data) {
  auto* args = static_cast<WtCopyArgs*>(user_data);
  std::memcpy(args->dst, args->src, args->bytes);
  args->flushed_pos->store(args->end_pos, std::memory_order_release);
  delete args;
}

void KvCache::write_through(cudaStream_t stream, int layer, int pos0, int n) {
  if (n > ring_size_ || pos0 < 0 || pos0 + n > max_pos_) throw std::invalid_argument("write_through: range outside the ring or store");
  KvPos* store = host_ + (size_t)layer * max_pos_;
  if (!summarized_.empty()) summarized_[layer] = std::min(summarized_[layer], pos0 / KV_PAGE);
  if (!lazy_host_) {
    while (n > 0) {
      const int slot_idx = pos0 % ring_size_;
      const int run = std::min(n, ring_size_ - slot_idx);  // contiguous until the ring wraps
      KV_CUDA_CHECK(
          cudaMemcpyAsync(store + pos0, ring_layer(layer) + slot_idx, (size_t)run * sizeof(KvPos), cudaMemcpyDeviceToHost, stream));
      pos0 += run;
      n -= run;
    }
    return;
  }
  // Lazy mmap host store: copy D2H into pinned h_wt_ on wt_stream_ (zero stall on `stream`),
  // then memcpy from pinned h_wt_ into mmap store on the driver callback thread.
  KV_CUDA_CHECK(cudaEventRecord(wt_ready_, stream));
  KV_CUDA_CHECK(cudaStreamWaitEvent(wt_stream_, wt_ready_));
  while (n > 0) {
    const int slot_idx = pos0 % ring_size_;
    const int run = std::min({n, ring_size_ - slot_idx, h_wt_cap_});
    const size_t bytes = (size_t)run * sizeof(KvPos);
    KV_CUDA_CHECK(cudaMemcpyAsync(h_wt_, ring_layer(layer) + slot_idx, bytes, cudaMemcpyDeviceToHost, wt_stream_));
    auto* args = new WtCopyArgs{store + pos0, h_wt_, bytes, &wt_flushed_pos_[layer], pos0 + run};
    KV_CUDA_CHECK(cudaLaunchHostFunc(wt_stream_, wt_copy_host_cb, args));
    pos0 += run;
    n -= run;
  }
}

KvCache::AttendState KvCache::attend_begin_gpu(cudaStream_t stream, int layer, int n, const int pos[], float* const d_qz[]) {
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
  const int len = pos[n - 1] - cold + 1;
  const int splits = (len + split_len_ - 1) / split_len_;
  const int per = split_len_;
  AttnTokens tk{};
  tk.n = n;
  for (int t = 0; t < n; ++t) {
    tk.qz[t] = d_qz[t];
    tk.hi[t] = pos[t];
    tk.part[t] = d_part_ + (size_t)t * KV_PART_SLOTS * kPartFloats;
  }
  cuda_kv_attn_mma_kernel<<<dim3(ATTN_KV_HEADS, splits), mma_attn::kThreads, 0, stream>>>(tk, ring_layer, ring_size_, cold, per);
  return {layer, n, cold, splits};
}

void KvCache::attend_finish_cpu_merge(cudaStream_t stream, const AttendState& st, float* const d_qz[], float* const d_out[]) {
  if (st.cold > 0) {
    if (lazy_host_) flush_write_through_to(st.layer, st.cold);
    KV_CUDA_CHECK(cudaEventSynchronize(q_ready_));
    CpuAttnJob job;
    job.store = host_layer(st.layer);
    job.q = h_q_;
    job.out = h_part_;
    job.ntok = st.n;
    job.cold_len = st.cold;
    if (budget_pages_ > 0 && st.cold / KV_PAGE > budget_pages_)
      attend_cold_sparse(job, st.layer);
    else
      run_cpu_(job);
    for (int t = 0; t < st.n; ++t) {
      KV_CUDA_CHECK(cudaMemcpyAsync(d_part_ + ((size_t)t * KV_PART_SLOTS + KV_MAX_HOT_SPLITS) * kPartFloats,
                                    h_part_ + (size_t)t * KV_CPU_PARTS * kPartFloats, (size_t)KV_CPU_PARTS * kPartFloats * sizeof(float),
                                    cudaMemcpyHostToDevice, stream));
    }
  }

  for (int t = 0; t < st.n; ++t) {
    cuda_kv_attn_merge_kernel<<<ATTN_Q_HEADS, ATTN_HEAD_DIM, 0, stream>>>(d_part_ + (size_t)t * KV_PART_SLOTS * kPartFloats, st.splits,
                                                                          st.cold > 0 ? 1 : 0, d_qz[t], d_out[t]);
  }
}

void KvCache::attend(cudaStream_t stream, int layer, int n, const int pos[], float* const d_qz[], float* const d_out[]) {
  const AttendState st = attend_begin_gpu(stream, layer, n, pos, d_qz);
  attend_finish_cpu_merge(stream, st, d_qz, d_out);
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
