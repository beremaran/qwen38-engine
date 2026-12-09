#include <fcntl.h>
#include <immintrin.h>
#include <omp.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <thread>
#include <unordered_set>

#include "include/qwen38_common.hpp"
#include "include/qwen38_mtp_kernels.cuh"
#include "include/zen4_kernels.hpp"
#include "src/engine/engine.hpp"
#include "src/kv/disk_checkpoints.hpp"
#include "src/kv/kv_cache.hpp"
#include "src/prefill/prefill.hpp"

#define CUDA_CHECK(call)                                                                                     \
  do {                                                                                                       \
    cudaError_t err = call;                                                                                  \
    if (err != cudaSuccess) {                                                                                \
      fprintf(stderr, "\n[FATAL CUDA ERROR] at %s:%d -> %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
      fflush(stderr);                                                                                        \
      exit(1);                                                                                               \
    }                                                                                                        \
  } while (0)

namespace qwen38 {

// Block-wide arg-max over the first `limit` logits. Ties go to the lowest id.
__device__ inline void block_argmax(const float* d_logits, int limit, float* s_val, int* s_idx, float& out_v, int& out_i) {
  const int tid = threadIdx.x;
  float best_v = -INFINITY;
  int best_i = 0;
  for (int i = tid; i < limit; i += 256) {
    const float v = d_logits[i];
    if (v > best_v) {
      best_v = v;
      best_i = i;
    }
  }
  s_val[tid] = best_v;
  s_idx[tid] = best_i;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      if (s_val[tid + stride] > s_val[tid] || (s_val[tid + stride] == s_val[tid] && s_idx[tid + stride] < s_idx[tid])) {
        s_val[tid] = s_val[tid + stride];
        s_idx[tid] = s_idx[tid + stride];
      }
    }
    __syncthreads();
  }
  out_v = s_val[0];
  out_i = s_idx[0];
  __syncthreads();
}

static __global__ void cuda_argmax_kernel(const float* __restrict__ d_logits, int limit, int* __restrict__ d_best_id) {
  __shared__ float s_val[256];
  __shared__ int s_idx[256];
  float v;
  int i;
  block_argmax(d_logits, limit, s_val, s_idx, v, i);
  if (threadIdx.x == 0) *d_best_id = i;
}

// Top-k of the logits in two passes, best first, ties to the lowest id (as block_argmax).
// Pass 1: each of kTopkSlices blocks takes the k best of its slice, in shared memory.
// Pass 2: one block takes the k best of those candidates. The global k best are among them.
constexpr int kTopkSlices = 64;  // the merge's candidates fit in 32 KiB of shared memory
constexpr int kTopkSliceMax = (VOCAB_SIZE + kTopkSlices - 1) / kTopkSlices;

// k rounds of block argmax over s_v[0, n) (ids s_id), masking each winner; writes vals/ids.
__device__ inline void block_topk_smem(float* s_v, const int* s_id, int n, int k, float* vals, int* ids) {
  __shared__ float r_val[256];
  __shared__ int r_pos[256];
  const int tid = threadIdx.x;
  for (int r = 0; r < k; ++r) {
    float best_v = -INFINITY;
    int best_p = -1;
    for (int p = tid; p < n; p += 256) {
      const float v = s_v[p];
      if (best_p < 0 || v > best_v || (v == best_v && s_id[p] < s_id[best_p])) {
        best_v = v;
        best_p = p;
      }
    }
    r_val[tid] = best_v;
    r_pos[tid] = best_p;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
      if (tid < stride) {
        const int pa = r_pos[tid], pb = r_pos[tid + stride];
        const bool take =
            pb >= 0 && (pa < 0 || r_val[tid + stride] > r_val[tid] || (r_val[tid + stride] == r_val[tid] && s_id[pb] < s_id[pa]));
        if (take) {
          r_val[tid] = r_val[tid + stride];
          r_pos[tid] = pb;
        }
      }
      __syncthreads();
    }
    if (tid == 0) {
      const int p = r_pos[0];
      vals[r] = p >= 0 ? r_val[0] : -INFINITY;
      ids[r] = p >= 0 ? s_id[p] : 0;
      if (p >= 0) s_v[p] = -INFINITY;
    }
    __syncthreads();
  }
}

static __global__ void __launch_bounds__(256)
    cuda_topk_slices_kernel(const float* __restrict__ d_logits, int limit, int k, float* __restrict__ c_vals, int* __restrict__ c_ids) {
  __shared__ float s_v[kTopkSliceMax];
  __shared__ int s_id[kTopkSliceMax];
  const int slice = (limit + kTopkSlices - 1) / kTopkSlices;
  const int lo = blockIdx.x * slice, n = max(0, min(limit - lo, slice));
  for (int p = threadIdx.x; p < n; p += 256) {
    s_v[p] = d_logits[lo + p];
    s_id[p] = lo + p;
  }
  __syncthreads();
  block_topk_smem(s_v, s_id, n, min(k, n), c_vals + blockIdx.x * k, c_ids + blockIdx.x * k);
  if (threadIdx.x == 0)
    for (int r = min(k, n); r < k; ++r) {  // a short slice pads with entries that never win
      c_vals[blockIdx.x * k + r] = -INFINITY;
      c_ids[blockIdx.x * k + r] = INT_MAX;
    }
}

static __global__ void __launch_bounds__(256) cuda_topk_merge_kernel(const float* __restrict__ c_vals, const int* __restrict__ c_ids, int k,
                                                                     float* __restrict__ d_vals, int* __restrict__ d_ids) {
  __shared__ float s_v[kTopkSlices * SamplingParams::kMaxTopK];
  __shared__ int s_id[kTopkSlices * SamplingParams::kMaxTopK];
  const int n = kTopkSlices * k;
  for (int p = threadIdx.x; p < n; p += 256) {
    s_v[p] = c_vals[p];
    s_id[p] = c_ids[p];
  }
  __syncthreads();
  block_topk_smem(s_v, s_id, n, k, d_vals, d_ids);
}

// mode 0: repetition penalty (divide positive logits, multiply negative ones).
// mode 1: presence penalty (subtract a constant). Ids must be unique.
static __global__ void cuda_penalty_kernel(float* d_logits, const int* __restrict__ d_ids, int n, int mode, float amount) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  float& logit = d_logits[d_ids[t]];
  if (mode == 0) {
    logit = logit > 0.0f ? logit / amount : logit * amount;
  } else {
    logit -= amount;
  }
}

}  // namespace qwen38

namespace qwen38 {

namespace {

struct FileCloser {
  void operator()(FILE* f) const {
    if (f) fclose(f);
  }
};
using FilePtr = std::unique_ptr<FILE, FileCloser>;

// A size mismatch means the file was packed for other layout constants (another quant or hot-slice width).
FilePtr open_file(const std::string& path, size_t expected_bytes) {
  FilePtr f(fopen(path.c_str(), "rb"));
  if (!f) throw std::runtime_error("cannot open " + path);
  struct stat st;
  if (fstat(fileno(f.get()), &st) != 0 || (size_t)st.st_size != expected_bytes)
    throw std::runtime_error(path + " has " + std::to_string(st.st_size) + " bytes, expected " + std::to_string(expected_bytes) +
                             "; repack the model (make repack)");
  return f;
}

void read_exact(FILE* f, void* dst, size_t elem_size, size_t count, const std::string& path) {
  if (fread(dst, elem_size, count, f) != count) throw std::runtime_error("short read from " + path);
}

constexpr size_t kDeltaNetStateFloats = (size_t)DELTANET_LAYERS * DELTANET_V_HEADS * DELTANET_HEAD_DIM * DELTANET_HEAD_DIM;
constexpr size_t kDeltaNetHistFloats = (size_t)DELTANET_LAYERS * DELTANET_QKV_DIM * (CONV_KERNEL - 1);

// Where decode's stream kernel reads the streamed cold packets of a layer (the last
// D_FFN_STREAM_SLICE of its cold slice) from:
// - resident: all 64 layers' packets sit in the tail of the KV ring (the slots that only positions
//   >= tail_pos() use), loaded once; no copies and no host-DRAM reads while the context is short;
// - staged: kBuffers VRAM buffers that a copy engine fills from pinned host RAM, two layers ahead.
// Layers are staged in decode order; a new layer takes the buffer of the oldest staged one, so the
// caller must not stage more than kBuffers - 1 layers ahead of a stream kernel that is not done.
// Both read the same packets with the same kernel, so the results are the same.
struct StreamStage {
  static constexpr int kBuffers = 3;
  static constexpr size_t kBytes = (size_t)D_FFN_STREAM_SLICE * sizeof(NeuronPacket);
  static constexpr int kPerKvLayer = 4;  // layers' packets in one KV layer's tail
  static_assert(N_LAYERS % kPerKvLayer == 0 && N_LAYERS / kPerKvLayer <= KV_LAYERS, "the tails hold every layer");
  static constexpr int kTailSlots = (int)((kPerKvLayer * kBytes + sizeof(KvPos) - 1) / sizeof(KvPos));

  struct Source {
    const NeuronPacket* packets;
    cudaEvent_t ready;
  };

  NeuronPacket* buf[kBuffers] = {};
  const NeuronPacket* host = nullptr;  // all layers' cold packets
  cudaStream_t stream = nullptr;
  cudaEvent_t ready[kBuffers] = {};
  int layer[kBuffers] = {-1, -1, -1};
  int next = 0;  // the buffer the next new layer takes
  const KvCache* kv = nullptr;
  bool enabled = false;  // the tails may be used at all
  bool resident = false;
  cudaEvent_t resident_ready = nullptr;

  void init(const NeuronPacket* ram_cpu_neurons) {
    host = ram_cpu_neurons;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (int b = 0; b < kBuffers; ++b) {
      CUDA_CHECK(cudaMalloc(&buf[b], kBytes));
      CUDA_CHECK(cudaEventCreateWithFlags(&ready[b], cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventCreateWithFlags(&resident_ready, cudaEventDisableTiming));
  }
  void attach(const KvCache* cache, bool use_tail) {
    kv = cache;
    enabled = use_tail;
  }

  // Positions at and after this one write KV into the tails; INT_MIN when the ring is too small.
  int tail_pos() const { return kv->ring_size() > 2 * kTailSlots ? kv->ring_size() - kTailSlots : INT_MIN; }

  // KV positions [0, end) are about to be live: release the tails if the KV needs them, or
  // load the packets into them if it does not and they are not there yet. Only between steps:
  // a KV write inside a step would destroy packets that later layers of the step still read.
  void prepare_for(int end) {
    if (!enabled || end > tail_pos()) {
      resident = false;
      return;
    }
    if (resident) return;
    for (int l = 0; l < N_LAYERS; ++l) CUDA_CHECK(cudaMemcpyAsync(tail_packets(l), layer_src(l), kBytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaEventRecord(resident_ready, stream));
    resident = true;
  }

  // The packets of layer l, starting their copy unless they are resident or staged.
  Source ensure(int l) {
    if (resident) return {tail_packets(l), resident_ready};
    for (int b = 0; b < kBuffers; ++b)
      if (layer[b] == l) return {buf[b], ready[b]};
    const int b = next;
    next = (next + 1) % kBuffers;
    CUDA_CHECK(cudaMemcpyAsync(buf[b], layer_src(l), kBytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaEventRecord(ready[b], stream));
    layer[b] = l;
    return {buf[b], ready[b]};
  }

 private:
  const NeuronPacket* layer_src(int l) const { return host + (size_t)l * D_FFN_CPU_SLICE + (D_FFN_CPU_SLICE - D_FFN_STREAM_SLICE); }
  NeuronPacket* tail_packets(int l) const {
    char* tail = reinterpret_cast<char*>(kv->ring_layer(l / kPerKvLayer) + tail_pos());
    return reinterpret_cast<NeuronPacket*>(tail + (size_t)(l % kPerKvLayer) * kBytes);
  }
};

}  // namespace

struct Engine::Impl {
  EngineOptions options;
  int num_gpus = 1;
  int max_sessions = 1;
  int split_layer = N_LAYERS;
  int dn_split = DELTANET_LAYERS;
  int fa_split = FULL_ATTN_LAYERS;
  int head_dev = 0;

  std::mt19937_64 rng{std::random_device{}()};
  float* d_topk_vals = nullptr;
  float* d_topk_cand_vals = nullptr;  // [kTopkSlices][k]
  int* d_topk_cand_ids = nullptr;
  int* d_topk_ids = nullptr;
  int* d_penalty_ids = nullptr;

  // Host weights (1-GPU hybrid mode keeps ram_cpu_neurons and ram_cold_down)
  NeuronPacket* ram_cpu_neurons = nullptr;
  block_qw* ram_cold_down = nullptr;  // prefill's copy of the cold down_proj, quantized along K
  std::vector<uint16_t> embed_tokens_bf16;

  // Device weights
  std::vector<GPUDeltaNetWeights*> d_deltanet_layers = std::vector<GPUDeltaNetWeights*>(N_LAYERS, nullptr);
  std::vector<GPUFullAttnWeights*> d_fullattn_layers = std::vector<GPUFullAttnWeights*>(N_LAYERS, nullptr);
  std::vector<GPUFFNWeights*> d_ffn_layers = std::vector<GPUFFNWeights*>(N_LAYERS, nullptr);
  std::vector<GPUFullFFNWeights*> d_full_ffn_layers = std::vector<GPUFullFFNWeights*>(N_LAYERS, nullptr);
  // Optional Q8_32 high-precision overlay (loaded when qwen38_high_prec.bin exists).
  std::vector<const block_q8_32*> d_hp_qkv = std::vector<const block_q8_32*>(N_LAYERS, nullptr);
  std::vector<const block_q8_32*> d_hp_v = std::vector<const block_q8_32*>(N_LAYERS, nullptr);
  std::vector<const block_q8_32*> d_hp_down = std::vector<const block_q8_32*>(N_LAYERS, nullptr);
  block_qw* d_lm_head_qw = nullptr;
  block_q8_32* d_lm_head_q8 = nullptr;
  float* d_final_norm_1pw = nullptr;
  float* d_mtp_norm_1pw = nullptr;
  MTPHeadWeights* d_mtp = nullptr;

  // Main-model scratch and recurrent state
  float *d_x = nullptr, *d_x_norm = nullptr, *d_gate_vals = nullptr;
  DeltaNetState deltanet{};
  DeltaNetState deltanet_g1{};
  float* d_logits = nullptr;
  SlotPtrs<float> slot_logits{};  // [N_SPEC_DRAFT][VOCAB_SIZE]: the batch's slots after one LM-head pass
  std::unique_ptr<KvCache> kv;
  std::unique_ptr<KvCache> kv_g1;
  std::unique_ptr<Prefiller> prefiller;
  std::unique_ptr<Prefiller> prefiller_g1;
  std::unique_ptr<DiskCheckpoints> disk;  // null when disk checkpoints are off
  int* d_best_id = nullptr;
  block_q8_K* d_x_q8 = nullptr;
  block_q8_K* d_spec_x_q8 = nullptr;  // [N_SPEC_DRAFT][BLOCKS_PER_COL], behind spec.x_q8
  block_q8_K* d_spec_x_q8_g1 = nullptr;

  SpecBuffers spec{};
  SpecBuffers spec_g1{};
  float* d_spec_x_g0 = nullptr;
  float* d_spec_x_g1 = nullptr;
  float* d_cpu_partials_spec = nullptr;
  float* d_stream_partials = nullptr;  // [kColdStreamGroups][N_SPEC_DRAFT][D_MODEL]

  // Multi-session state & batched decode scratch (used when max_sessions > 1 on 2 GPUs)
  struct SessionSlot {
    KvCache* kv0 = nullptr;
    KvCache* kv1 = nullptr;
    DeltaNetState* dn0 = nullptr;
    DeltaNetState* dn1 = nullptr;
    float* d_x = nullptr;
    std::vector<int> committed;
    bool has_anchor = false;
    int anchor = 0;
    bool busy = false;
  };
  std::vector<SessionSlot> sessions;
  std::vector<std::unique_ptr<KvCache>> extra_kv0;
  std::vector<std::unique_ptr<KvCache>> extra_kv1;
  std::vector<DeltaNetState> extra_dn0;
  std::vector<DeltaNetState> extra_dn1;
  std::vector<float*> extra_d_x;

  MultiSpecBuffers mspec0{};
  MultiSpecBuffers mspec1{};
  float* d_mspec_x_g0 = nullptr;
  float* d_mspec_x_g1 = nullptr;
  block_q8_K* d_mspec_x_q8_g0 = nullptr;
  block_q8_K* d_mspec_x_q8_g1 = nullptr;
  BatchPtrs<float> mslot_logits{};
  std::vector<float> h_mspec_embed;
  // Batched MTP draft scratch (GPU 1, <0.5 MiB)
  float* d_mtp_embed_b_raw = nullptr;
  SlotPtrs<float> d_mtp_embed_b{};
  SlotPtrs<float> d_mtp_concat_b{};
  SlotPtrs<float> d_mtp_chain_b[2]{};
  SlotPtrs<block_q8_K> d_mtp_concat_q8_b{};
  SlotPtrs<block_q8_K> d_mtp_scratch_q8_b{};

  struct PendingJob {
    const std::vector<int>* prompt = nullptr;
    int max_new_tokens = 0;
    SamplingParams sampling;
    const ConcurrentCallbacks* cb = nullptr;
    ConcurrentOutcome outcome;
    std::exception_ptr err;
    std::mutex mtx;
    std::condition_variable cv;
    bool done = false;
  };
  std::mutex sched_mtx;
  std::condition_variable sched_cv;
  std::deque<PendingJob*> job_queue;
  bool sched_stop = false;
  std::thread sched_thread;

  // 2-GPU prefill pipeline staging buffers
  float* d_pipe_stage_g0 = nullptr;
  float* d_pipe_in_g1[2] = {nullptr, nullptr};
  cudaStream_t stream_g1 = nullptr;
  cudaStream_t stream_xfer = nullptr;
  cudaEvent_t ev_g0_stage_ready = nullptr;
  cudaEvent_t ev_xfer_src_free = nullptr;
  cudaEvent_t ev_xfer_done[2] = {nullptr, nullptr};
  cudaEvent_t ev_g1_chunk_done[2] = {nullptr, nullptr};

  // MTP head scratch (lives on head_dev)
  float *d_mtp_concat = nullptr, *d_mtp_cur = nullptr, *d_mtp_cur_norm = nullptr, *d_mtp_qz = nullptr, *d_mtp_kv = nullptr,
        *d_mtp_attn_out = nullptr, *d_mtp_mid = nullptr;
  float* d_mtp_hidden_chain[2] = {nullptr, nullptr};  // ping-pong: draft i reads chain[i % 2] and writes chain[(i + 1) % 2]
  float* d_mtp_embed_in = nullptr;
  block_q8_K *d_mtp_concat_q8 = nullptr, *d_mtp_scratch_q8_5120 = nullptr, *d_mtp_cur_q8 = nullptr, *d_mtp_attn_q8 = nullptr,
             *d_mtp_mid_q8 = nullptr;

  // CPU co-execution
  CpuSpinControl* ctrl = nullptr;
  PinnedDmaData* dma = nullptr;
  std::vector<std::thread> workers;
  cudaStream_t stream_main = nullptr;
  cudaStream_t stream_cold = nullptr;  // decode's streamed cold neurons, beside the hot FFN
  cudaEvent_t ev_stream_done = nullptr;
  cudaStream_t stream_copy = nullptr;  // CPU partials to the GPU, one core at a time
  cudaEvent_t ev_partials_on_gpu = nullptr;
  cudaEvent_t ev_x_on_host = nullptr, ev_gate_on_host = nullptr;
  // Decode's streamed cold neurons, staged in VRAM by a copy engine two layers ahead, so the
  // stream kernel does not hold SMs while it waits on PCIe.
  StreamStage stage;
  int global_step = 0;

  std::vector<float> h_x_stage = std::vector<float>(D_MODEL);

  // Sequence state. `committed` tokens are inside the model state; `anchor` is
  // the one token that is known but not yet fed. MTP KV is filled for every
  // committed position except the last, and d_x holds the hidden state of the
  // last committed position.
  std::vector<int> committed;
  bool has_anchor = false;
  int anchor = 0;

  EngineStats stats;

  int layer_dev(int l) const { return (num_gpus == 2 && l >= split_layer) ? 1 : 0; }
  cudaStream_t head_stream() const { return num_gpus == 2 ? stream_g1 : stream_main; }
  KvCache& head_kv() const { return num_gpus == 2 ? *kv_g1 : *kv; }
  int mtp_kv_layer() const { return num_gpus == 2 ? (FULL_ATTN_LAYERS - fa_split) : FULL_ATTN_LAYERS; }
  const SpecBuffers& head_spec() const { return num_gpus == 2 ? spec_g1 : spec; }

  ~Impl();
  void load_weights(const std::string& dir);
  void allocate_state();
  void start_workers();
  void reset_sequence();
  std::vector<char*> kv_layer_bases();
  void save_checkpoint();
  bool restore_checkpoint(const std::vector<int>& prompt, int c);

  void embed_to_device(int token_id, float* d_target, int dev);
  void compute_draft_logits(float* d_hidden, const float* d_norm_w);
  void compute_slot_logits();
  int argmax_logits(const float* d_l, int limit);
  struct History;
  Distribution draft_distribution(float* d_hidden, const float* d_norm_w, const SamplingParams& params);
  Distribution distribution_from_logits(float* d_l, int limit, const SamplingParams& params, const History* history);
  void mtp_draft_at_pos(const float* d_hidden_prev, int next_token_id, int mtp_pos, float* d_hidden_out, KvCache* kv_override = nullptr);
  void run_speculative_batch(const int pos[N_SPEC_DRAFT], const int tok_ids[N_SPEC_DRAFT]);
  void run_speculative_multi(int n_sessions, const int slot_ids[], const int pos[][N_SPEC_DRAFT], const int tok_ids[][N_SPEC_DRAFT]);
  void restore_deltanet_snapshot(int slot);
  void restore_deltanet_snapshot_slot(int sid, int slot);
  void reset_slot(int sid);
  PrefixMatch match_prefix_slot(int sid, const std::vector<int>& prompt) const;
  PrepareResult prepare_slot(int sid, const std::vector<int>& prompt, const PrefillProgress& progress);
  void scheduler_loop();
  ConcurrentOutcome run_concurrent(const std::vector<int>& prompt, int max_new_tokens, const SamplingParams& sampling,
                                   const ConcurrentCallbacks& cb);
  void commit_step(const int fed[N_SPEC_DRAFT], int accepted, int next_anchor);
  std::vector<TokenScore> score(const std::vector<int>& continuation, const std::vector<std::vector<int>>& probes);
  void run_cpu_attention(const CpuAttnJob& job);
  int max_prompt_tokens() const { return kv->max_pos() - (N_SPEC_DRAFT - 1); }

  PrefixMatch match_prefix(const std::vector<int>& prompt) const;
  DecodeStats decode_stats() const { return {stats.steps, options.mtp ? stats.steps * (N_SPEC_DRAFT - 1) : 0, stats.drafts_accepted}; }
  PrepareResult prepare(const std::vector<int>& prompt, const PrefillProgress& progress);
  EndReason generate(int max_new_tokens, const SamplingParams& sampling, const TokenSink& sink);
};

Engine::Impl::~Impl() {
  if (sched_thread.joinable()) {
    {
      std::lock_guard<std::mutex> lock(sched_mtx);
      sched_stop = true;
    }
    sched_cv.notify_all();
    sched_thread.join();
  }
  if (ctrl) {
    ctrl->shutdown_flag.store(1, std::memory_order_relaxed);
    ctrl->cpu_start_layer.store(global_step + 100, std::memory_order_release);
    for (auto& th : workers) th.join();
  }
  prefiller_g1.reset();
  prefiller.reset();
  extra_kv1.clear();
  extra_kv0.clear();
  kv_g1.reset();
  kv.reset();
  if (num_gpus == 2) {
    cudaSetDevice(0);
    if (d_pipe_stage_g0) cudaFree(d_pipe_stage_g0);
    if (stream_xfer) cudaStreamDestroy(stream_xfer);
    if (ev_g0_stage_ready) cudaEventDestroy(ev_g0_stage_ready);
    if (ev_xfer_src_free) cudaEventDestroy(ev_xfer_src_free);
    for (int i = 0; i < 2; ++i)
      if (ev_xfer_done[i]) cudaEventDestroy(ev_xfer_done[i]);
    cudaSetDevice(1);
    for (int i = 0; i < 2; ++i) {
      if (d_pipe_in_g1[i]) cudaFree(d_pipe_in_g1[i]);
      if (ev_g1_chunk_done[i]) cudaEventDestroy(ev_g1_chunk_done[i]);
    }
    if (stream_g1) cudaStreamDestroy(stream_g1);
  }
  if (ram_cpu_neurons) cudaHostUnregister(ram_cpu_neurons);
  if (ram_cold_down) cudaHostUnregister(ram_cold_down);
  if (!embed_tokens_bf16.empty()) cudaHostUnregister(embed_tokens_bf16.data());
  if (dma) {
    cudaHostUnregister(dma);
    free(dma);
  }
  delete ctrl;
  free(ram_cpu_neurons);
  free(ram_cold_down);
}

void Engine::Impl::load_weights(const std::string& dir) {
  const auto t_ram0 = std::chrono::high_resolution_clock::now();
  if (num_gpus == 1) {
    {
      const std::string path = dir + "/qwen38_cpu_neurons.bin";
      const size_t total_bytes = (size_t)N_LAYERS * D_FFN_CPU_SLICE * sizeof(NeuronPacket);
      FilePtr f = open_file(path, total_bytes);
      ram_cpu_neurons = (NeuronPacket*)aligned_alloc(2 * 1024 * 1024, total_bytes);
      if (!ram_cpu_neurons) throw std::runtime_error("cannot allocate CPU neuron memory");
      madvise(ram_cpu_neurons, total_bytes, MADV_HUGEPAGE);
      for (int l = 0; l < N_LAYERS; ++l) {
        read_exact(f.get(), ram_cpu_neurons + (size_t)l * D_FFN_CPU_SLICE, sizeof(NeuronPacket), D_FFN_CPU_SLICE, path);
      }
      int direct = 0;
      CUDA_CHECK(cudaDeviceGetAttribute(&direct, cudaDevAttrCanUseHostPointerForRegisteredMem, 0));
      if (!direct) throw std::runtime_error("the GPU cannot read registered host memory through its host pointer");
      CUDA_CHECK(cudaHostRegister(ram_cpu_neurons, total_bytes, cudaHostRegisterMapped));
    }
    {
      const std::string path = dir + "/qwen38_cold_down.bin";
      const size_t count = (size_t)N_LAYERS * D_MODEL * BLOCKS_CPU_SLICE;
      FilePtr f = open_file(path, count * sizeof(block_qw));
      ram_cold_down = (block_qw*)aligned_alloc(2 * 1024 * 1024, count * sizeof(block_qw));
      if (!ram_cold_down) throw std::runtime_error("cannot allocate the cold down_proj memory");
      madvise(ram_cold_down, count * sizeof(block_qw), MADV_HUGEPAGE);
      read_exact(f.get(), ram_cold_down, sizeof(block_qw), count, path);
      CUDA_CHECK(cudaHostRegister(ram_cold_down, count * sizeof(block_qw), cudaHostRegisterDefault));
    }
    const auto t_ram1 = std::chrono::high_resolution_clock::now();
    fprintf(stderr, "[engine 1/3] CPU neurons into DDR5 hugepages: %.2f s\n", std::chrono::duration<double>(t_ram1 - t_ram0).count());

    {
      const std::string path = dir + "/qwen38_gpu_weights.bin";
      FilePtr f =
          open_file(path, (N_LAYERS / 4) * (3 * sizeof(GPUDeltaNetWeights) + sizeof(GPUFullAttnWeights)) + N_LAYERS * sizeof(GPUFFNWeights));
      auto tmp_dn = std::make_unique<GPUDeltaNetWeights>();
      auto tmp_fa = std::make_unique<GPUFullAttnWeights>();
      auto tmp_ffn = std::make_unique<GPUFFNWeights>();
      for (int l = 0; l < N_LAYERS; ++l) {
        const bool is_full_attn = ((l + 1) % 4 == 0);
        if (!is_full_attn) {
          read_exact(f.get(), tmp_dn.get(), sizeof(GPUDeltaNetWeights), 1, path);
          CUDA_CHECK(cudaMalloc(&d_deltanet_layers[l], sizeof(GPUDeltaNetWeights)));
          CUDA_CHECK(cudaMemcpy(d_deltanet_layers[l], tmp_dn.get(), sizeof(GPUDeltaNetWeights), cudaMemcpyHostToDevice));
        } else {
          read_exact(f.get(), tmp_fa.get(), sizeof(GPUFullAttnWeights), 1, path);
          CUDA_CHECK(cudaMalloc(&d_fullattn_layers[l], sizeof(GPUFullAttnWeights)));
          CUDA_CHECK(cudaMemcpy(d_fullattn_layers[l], tmp_fa.get(), sizeof(GPUFullAttnWeights), cudaMemcpyHostToDevice));
        }
        read_exact(f.get(), tmp_ffn.get(), sizeof(GPUFFNWeights), 1, path);
        CUDA_CHECK(cudaMalloc(&d_ffn_layers[l], sizeof(GPUFFNWeights)));
        CUDA_CHECK(cudaMemcpy(d_ffn_layers[l], tmp_ffn.get(), sizeof(GPUFFNWeights), cudaMemcpyHostToDevice));
      }
    }
    const auto t_load1 = std::chrono::high_resolution_clock::now();
    fprintf(stderr, "[engine 2/3] 64-layer GPU weights into VRAM: %.2f s\n", std::chrono::duration<double>(t_load1 - t_ram1).count());
  } else {
    // 2-GPU pipeline parallel: assemble full 17,408-neuron FFN directly into GPU0 (0..split-1)
    // and GPU1 (split..63) VRAM with zero cold FFN in host RAM.
    const std::string gpu_path = dir + "/qwen38_gpu_weights.bin";
    const std::string cpu_path = dir + "/qwen38_cpu_neurons.bin";
    const std::string cd_path = dir + "/qwen38_cold_down.bin";
    const std::string hp_path = dir + "/qwen38_high_prec.bin";
    FilePtr f_gpu = open_file(
        gpu_path, (N_LAYERS / 4) * (3 * sizeof(GPUDeltaNetWeights) + sizeof(GPUFullAttnWeights)) + N_LAYERS * sizeof(GPUFFNWeights));
    FilePtr f_cpu = open_file(cpu_path, (size_t)N_LAYERS * D_FFN_CPU_SLICE * sizeof(NeuronPacket));
    FilePtr f_cd = open_file(cd_path, (size_t)N_LAYERS * D_MODEL * BLOCKS_CPU_SLICE * sizeof(block_qw));
    FilePtr f_hp(fopen(hp_path.c_str(), "rb"));
    size_t hp_loaded_bytes = 0;

    auto tmp_dn = std::make_unique<GPUDeltaNetWeights>();
    auto tmp_fa = std::make_unique<GPUFullAttnWeights>();
    auto tmp_ffn = std::make_unique<GPUFFNWeights>();
    auto tmp_full = std::make_unique<GPUFullFFNWeights>();
    std::vector<NeuronPacket> tmp_packets(D_FFN_CPU_SLICE);
    std::vector<block_qw> tmp_cd((size_t)D_MODEL * BLOCKS_CPU_SLICE);

    for (int l = 0; l < N_LAYERS; ++l) {
      const int dev = layer_dev(l);
      CUDA_CHECK(cudaSetDevice(dev));
      const bool is_full_attn = ((l + 1) % 4 == 0);
      if (!is_full_attn) {
        read_exact(f_gpu.get(), tmp_dn.get(), sizeof(GPUDeltaNetWeights), 1, gpu_path);
        CUDA_CHECK(cudaMalloc(&d_deltanet_layers[l], sizeof(GPUDeltaNetWeights)));
        CUDA_CHECK(cudaMemcpy(d_deltanet_layers[l], tmp_dn.get(), sizeof(GPUDeltaNetWeights), cudaMemcpyHostToDevice));
        if (f_hp && (l % 2 == 0)) {
          const size_t n = (size_t)DELTANET_QKV_DIM * BLOCKS_PER_COL;
          std::vector<block_q8_32> buf(n);
          read_exact(f_hp.get(), buf.data(), sizeof(block_q8_32), n, hp_path);
          block_q8_32* d_p = nullptr;
          CUDA_CHECK(cudaMalloc(&d_p, n * sizeof(block_q8_32)));
          CUDA_CHECK(cudaMemcpy(d_p, buf.data(), n * sizeof(block_q8_32), cudaMemcpyHostToDevice));
          d_hp_qkv[l] = d_p;
          hp_loaded_bytes += n * sizeof(block_q8_32);
        }
      } else {
        read_exact(f_gpu.get(), tmp_fa.get(), sizeof(GPUFullAttnWeights), 1, gpu_path);
        CUDA_CHECK(cudaMalloc(&d_fullattn_layers[l], sizeof(GPUFullAttnWeights)));
        CUDA_CHECK(cudaMemcpy(d_fullattn_layers[l], tmp_fa.get(), sizeof(GPUFullAttnWeights), cudaMemcpyHostToDevice));
        if (f_hp) {
          const size_t n = (size_t)ATTN_KV_DIM * BLOCKS_PER_COL;
          std::vector<block_q8_32> buf(n);
          read_exact(f_hp.get(), buf.data(), sizeof(block_q8_32), n, hp_path);
          block_q8_32* d_p = nullptr;
          CUDA_CHECK(cudaMalloc(&d_p, n * sizeof(block_q8_32)));
          CUDA_CHECK(cudaMemcpy(d_p, buf.data(), n * sizeof(block_q8_32), cudaMemcpyHostToDevice));
          d_hp_v[l] = d_p;
          hp_loaded_bytes += n * sizeof(block_q8_32);
        }
      }
      read_exact(f_gpu.get(), tmp_ffn.get(), sizeof(GPUFFNWeights), 1, gpu_path);
      read_exact(f_cpu.get(), tmp_packets.data(), sizeof(NeuronPacket), D_FFN_CPU_SLICE, cpu_path);
      read_exact(f_cd.get(), tmp_cd.data(), sizeof(block_qw), (size_t)D_MODEL * BLOCKS_CPU_SLICE, cd_path);

      // Assemble full 17,408-neuron FFN: [hot (12800); cold (4608)].
      std::memcpy(tmp_full->w_gate, tmp_ffn->w_gate_gpu, sizeof(tmp_ffn->w_gate_gpu));
      std::memcpy(tmp_full->w_gate + (size_t)D_FFN_GPU_SLICE * BLOCKS_PER_COL, tmp_ffn->w_gate_cpu, sizeof(tmp_ffn->w_gate_cpu));
      std::memcpy(tmp_full->w_up, tmp_ffn->w_up_gpu, sizeof(tmp_ffn->w_up_gpu));
      for (int j = 0; j < D_FFN_CPU_SLICE; ++j) {
        std::memcpy(tmp_full->w_up + (size_t)(D_FFN_GPU_SLICE + j) * BLOCKS_PER_COL, tmp_packets[j].w_up_row,
                    BLOCKS_PER_COL * sizeof(block_qw));
      }
      for (int r = 0; r < D_MODEL; ++r) {
        block_qw* dst = tmp_full->w_down + (size_t)r * BLOCKS_FULL_FFN;
        std::memcpy(dst, tmp_ffn->w_down_gpu + (size_t)r * BLOCKS_GPU_SLICE, BLOCKS_GPU_SLICE * sizeof(block_qw));
        std::memcpy(dst + BLOCKS_GPU_SLICE, tmp_cd.data() + (size_t)r * BLOCKS_CPU_SLICE, BLOCKS_CPU_SLICE * sizeof(block_qw));
      }
      CUDA_CHECK(cudaMalloc(&d_full_ffn_layers[l], sizeof(GPUFullFFNWeights)));
      CUDA_CHECK(cudaMemcpy(d_full_ffn_layers[l], tmp_full.get(), sizeof(GPUFullFFNWeights), cudaMemcpyHostToDevice));
      if (f_hp && (l % 2 == 0)) {
        const size_t n = (size_t)D_MODEL * BLOCKS_FULL_FFN;
        std::vector<block_q8_32> buf(n);
        read_exact(f_hp.get(), buf.data(), sizeof(block_q8_32), n, hp_path);
        block_q8_32* d_p = nullptr;
        CUDA_CHECK(cudaMalloc(&d_p, n * sizeof(block_q8_32)));
        CUDA_CHECK(cudaMemcpy(d_p, buf.data(), n * sizeof(block_q8_32), cudaMemcpyHostToDevice));
        d_hp_down[l] = d_p;
        hp_loaded_bytes += n * sizeof(block_q8_32);
      }
    }
    const auto t_load1 = std::chrono::high_resolution_clock::now();
    fprintf(stderr, "[engine 1/2] 64-layer %s full-VRAM weights into 2 GPUs (split %d/%d%s): %.2f s\n", QWEN38_QUANT_NAME, split_layer,
            N_LAYERS - split_layer, hp_loaded_bytes ? ", +Q8_32 overlay" : "",
            std::chrono::duration<double>(t_load1 - t_ram0).count());
  }

  const auto t_head0 = std::chrono::high_resolution_clock::now();
  CUDA_CHECK(cudaSetDevice(head_dev));
  {
    const std::string path = dir + "/qwen38_lm_head.bin";
    const size_t n_blocks = (size_t)VOCAB_SIZE * BLOCKS_PER_COL;
    struct stat st{};
    if (stat(path.c_str(), &st) != 0) throw std::runtime_error("cannot stat " + path);
    if ((size_t)st.st_size == n_blocks * sizeof(block_q8_32)) {
      FilePtr f = open_file(path, n_blocks * sizeof(block_q8_32));
      std::vector<block_q8_32> lm_head(n_blocks);
      read_exact(f.get(), lm_head.data(), sizeof(block_q8_32), n_blocks, path);
      CUDA_CHECK(cudaMalloc(&d_lm_head_q8, n_blocks * sizeof(block_q8_32)));
      CUDA_CHECK(cudaMemcpy(d_lm_head_q8, lm_head.data(), n_blocks * sizeof(block_q8_32), cudaMemcpyHostToDevice));
      fprintf(stderr, "[engine head] lm_head loaded as Q8_32 (%.2f GiB)\n", n_blocks * sizeof(block_q8_32) / (1024.0 * 1024.0 * 1024.0));
    } else {
      FilePtr f = open_file(path, n_blocks * sizeof(block_qw));
      std::vector<block_qw> lm_head(n_blocks);
      read_exact(f.get(), lm_head.data(), sizeof(block_qw), n_blocks, path);
      CUDA_CHECK(cudaMalloc(&d_lm_head_qw, n_blocks * sizeof(block_qw)));
      CUDA_CHECK(cudaMemcpy(d_lm_head_qw, lm_head.data(), n_blocks * sizeof(block_qw), cudaMemcpyHostToDevice));
    }
  }
  {
    const std::string path = dir + "/qwen38_embed_tokens.bin";
    FilePtr f = open_file(path, (size_t)VOCAB_SIZE * D_MODEL * sizeof(uint16_t));
    embed_tokens_bf16.resize((size_t)VOCAB_SIZE * D_MODEL);
    read_exact(f.get(), embed_tokens_bf16.data(), sizeof(uint16_t), embed_tokens_bf16.size(), path);
    // Portable + mapped so both GPUs can gather embedding rows directly during prefill.
    CUDA_CHECK(cudaHostRegister(embed_tokens_bf16.data(), embed_tokens_bf16.size() * sizeof(uint16_t),
                                cudaHostRegisterMapped | cudaHostRegisterPortable));
  }
  CUDA_CHECK(cudaMalloc(&d_final_norm_1pw, D_MODEL * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_mtp_norm_1pw, D_MODEL * sizeof(float)));
  {
    const std::string path = dir + "/qwen38_final_norm.bin";
    FilePtr f = open_file(path, D_MODEL * sizeof(float));
    std::vector<float> final_norm(D_MODEL);
    read_exact(f.get(), final_norm.data(), sizeof(float), D_MODEL, path);
    CUDA_CHECK(cudaMemcpy(d_final_norm_1pw, final_norm.data(), D_MODEL * sizeof(float), cudaMemcpyHostToDevice));
  }
  {
    const std::string path = dir + "/qwen38_mtp_head.bin";
    FilePtr f = open_file(path, sizeof(MTPHeadWeights));
    auto tmp_mtp = std::make_unique<MTPHeadWeights>();
    read_exact(f.get(), tmp_mtp.get(), sizeof(MTPHeadWeights), 1, path);
    CUDA_CHECK(cudaMemcpy(d_mtp_norm_1pw, tmp_mtp->norm_weight, D_MODEL * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_mtp, sizeof(MTPHeadWeights)));
    CUDA_CHECK(cudaMemcpy(d_mtp, tmp_mtp.get(), sizeof(MTPHeadWeights), cudaMemcpyHostToDevice));
  }
  const auto t_head1 = std::chrono::high_resolution_clock::now();
  fprintf(stderr, "[engine head] lm_head + embeddings + MTP head (GPU %d): %.2f s\n", head_dev,
          std::chrono::duration<double>(t_head1 - t_head0).count());
}

void Engine::Impl::allocate_state() {
  auto alloc_deltanet = [](int dev, int n_layers, DeltaNetState& dn) {
    CUDA_CHECK(cudaSetDevice(dev));
    const size_t state_f = (size_t)n_layers * DELTANET_V_HEADS * DELTANET_HEAD_DIM * DELTANET_HEAD_DIM;
    const size_t hist_f = (size_t)n_layers * DELTANET_QKV_DIM * (CONV_KERNEL - 1);
    CUDA_CHECK(cudaMalloc(&dn.state, state_f * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dn.hist, hist_f * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dn.state_prev, state_f * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dn.log, (size_t)n_layers * sizeof(DeltaNetStepLog)));
    for (int t = 0; t < N_SPEC_DRAFT - 1; ++t) {
      CUDA_CHECK(cudaMalloc(&dn.hist_snap[t], hist_f * sizeof(float)));
    }
  };
  auto alloc_spec = [](int dev, int mid_dim, int mid_blocks, SpecBuffers& sb, float*& x_buf, block_q8_K*& x_q8_buf) {
    CUDA_CHECK(cudaSetDevice(dev));
    CUDA_CHECK(cudaMalloc(&x_buf, (size_t)N_SPEC_DRAFT * D_MODEL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&x_q8_buf, (size_t)N_SPEC_DRAFT * BLOCKS_PER_COL * sizeof(block_q8_K)));
    for (int t = 0; t < N_SPEC_DRAFT; ++t) {
      sb.x.p[t] = x_buf + (size_t)t * D_MODEL;
      sb.x_q8.p[t] = x_q8_buf + (size_t)t * BLOCKS_PER_COL;
      CUDA_CHECK(cudaMalloc(&sb.x_norm.p[t], D_MODEL * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&sb.qkv.p[t], ATTN_QZ_DIM * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&sb.z.p[t], DELTANET_Z_DIM * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&sb.attn_out.p[t], ATTN_Q_DIM * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&sb.attn_q8.p[t], BLOCKS_ATTN_OUT * sizeof(block_q8_K)));
      CUDA_CHECK(cudaMalloc(&sb.mid.p[t], (size_t)mid_dim * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&sb.mid_q8.p[t], (size_t)mid_blocks * sizeof(block_q8_K)));
    }
  };

  // GPU 0 state
  alloc_deltanet(0, dn_split, deltanet);
  alloc_spec(0, num_gpus == 2 ? D_FFN : D_FFN_GPU_SLICE, num_gpus == 2 ? BLOCKS_FULL_FFN : BLOCKS_GPU_SLICE, spec, d_spec_x_g0,
             d_spec_x_q8);
  static_assert(sizeof(PinnedDmaData::x_q8) == N_SPEC_DRAFT * BLOCKS_PER_COL * sizeof(block_q8_K), "same layout as dma->x_q8");

  CUDA_CHECK(cudaSetDevice(0));
  int prio_low = 0, prio_high = 0;
  CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&prio_low, &prio_high));
  CUDA_CHECK(cudaStreamCreateWithPriority(&stream_main, cudaStreamDefault, prio_high));
  if (num_gpus == 1) {
    CUDA_CHECK(cudaMalloc(&d_gate_vals, N_SPEC_DRAFT * D_FFN_CPU_SLICE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cpu_partials_spec, 8 * N_SPEC_DRAFT * D_MODEL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_stream_partials, (size_t)kColdStreamGroups * N_SPEC_DRAFT * D_MODEL * sizeof(float)));
    CUDA_CHECK(cudaStreamCreateWithPriority(&stream_cold, cudaStreamNonBlocking, prio_low));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_stream_done, cudaEventDisableTiming));
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream_copy, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_partials_on_gpu, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_x_on_host, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_gate_on_host, cudaEventDisableTiming));
    stage.init(ram_cpu_neurons);
  } else {
    // GPU 1 state + pipeline streams/events
    alloc_deltanet(1, DELTANET_LAYERS - dn_split, deltanet_g1);
    alloc_spec(1, D_FFN, BLOCKS_FULL_FFN, spec_g1, d_spec_x_g1, d_spec_x_q8_g1);
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream_xfer, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_g0_stage_ready, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_xfer_src_free, cudaEventDisableTiming));
    for (int i = 0; i < 2; ++i) CUDA_CHECK(cudaEventCreateWithFlags(&ev_xfer_done[i], cudaEventDisableTiming));
    CUDA_CHECK(cudaSetDevice(1));
    int p1_low = 0, p1_high = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&p1_low, &p1_high));
    CUDA_CHECK(cudaStreamCreateWithPriority(&stream_g1, cudaStreamDefault, p1_high));
    for (int i = 0; i < 2; ++i) CUDA_CHECK(cudaEventCreateWithFlags(&ev_g1_chunk_done[i], cudaEventDisableTiming));
  }

  // Head-device state (LM head, MTP head, sampler): GPU 0 in 1-GPU mode, GPU 1 in 2-GPU mode.
  CUDA_CHECK(cudaSetDevice(head_dev));
  CUDA_CHECK(cudaMalloc(&d_x, D_MODEL * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_x_norm, D_MODEL * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_logits, VOCAB_SIZE * sizeof(float)));
  for (int t = 0; t < N_SPEC_DRAFT; ++t) CUDA_CHECK(cudaMalloc(&slot_logits.p[t], VOCAB_SIZE * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_best_id, sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_x_q8, BLOCKS_PER_COL * sizeof(block_q8_K)));

  CUDA_CHECK(cudaMalloc(&d_mtp_concat, MTP_FC_IN_DIM * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_mtp_cur, D_MODEL * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_mtp_cur_norm, D_MODEL * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_mtp_qz, ATTN_QZ_DIM * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_mtp_kv, 2 * ATTN_KV_DIM * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_mtp_attn_out, ATTN_Q_DIM * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_mtp_mid, D_FFN * sizeof(float)));
  for (float*& h : d_mtp_hidden_chain) CUDA_CHECK(cudaMalloc(&h, D_MODEL * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_mtp_embed_in, D_MODEL * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_mtp_concat_q8, BLOCKS_MTP_FC_IN * sizeof(block_q8_K)));
  CUDA_CHECK(cudaMalloc(&d_mtp_scratch_q8_5120, BLOCKS_PER_COL * sizeof(block_q8_K)));
  CUDA_CHECK(cudaMalloc(&d_mtp_cur_q8, BLOCKS_PER_COL * sizeof(block_q8_K)));
  CUDA_CHECK(cudaMalloc(&d_mtp_attn_q8, BLOCKS_ATTN_OUT * sizeof(block_q8_K)));
  CUDA_CHECK(cudaMalloc(&d_mtp_mid_q8, (D_FFN / QK_K) * sizeof(block_q8_K)));

  CUDA_CHECK(cudaMalloc(&d_topk_vals, SamplingParams::kMaxTopK * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_topk_cand_vals, kTopkSlices * SamplingParams::kMaxTopK * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_topk_cand_ids, kTopkSlices * SamplingParams::kMaxTopK * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_topk_ids, SamplingParams::kMaxTopK * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_penalty_ids, (size_t)VOCAB_SIZE * sizeof(int)));

  if (max_sessions > 1 && num_gpus == 2) {
    auto alloc_mspec = [](int dev, MultiSpecBuffers& mb, float*& x_buf, block_q8_K*& x_q8_buf) {
      CUDA_CHECK(cudaSetDevice(dev));
      CUDA_CHECK(cudaMalloc(&x_buf, (size_t)MAX_BATCH_TOKENS * D_MODEL * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&x_q8_buf, (size_t)MAX_BATCH_TOKENS * BLOCKS_PER_COL * sizeof(block_q8_K)));
      for (int k = 0; k < MAX_BATCH_TOKENS; ++k) {
        mb.x.p[k] = x_buf + (size_t)k * D_MODEL;
        mb.x_q8.p[k] = x_q8_buf + (size_t)k * BLOCKS_PER_COL;
        CUDA_CHECK(cudaMalloc(&mb.x_norm.p[k], D_MODEL * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&mb.qkv.p[k], ATTN_QZ_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&mb.z.p[k], DELTANET_Z_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&mb.attn_out.p[k], ATTN_Q_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&mb.attn_q8.p[k], BLOCKS_ATTN_OUT * sizeof(block_q8_K)));
        CUDA_CHECK(cudaMalloc(&mb.mid.p[k], (size_t)D_FFN * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&mb.mid_q8.p[k], (size_t)BLOCKS_FULL_FFN * sizeof(block_q8_K)));
      }
    };
    alloc_mspec(0, mspec0, d_mspec_x_g0, d_mspec_x_q8_g0);
    alloc_mspec(1, mspec1, d_mspec_x_g1, d_mspec_x_q8_g1);
    CUDA_CHECK(cudaSetDevice(1));
    for (int k = 0; k < MAX_BATCH_TOKENS; ++k) CUDA_CHECK(cudaMalloc(&mslot_logits.p[k], VOCAB_SIZE * sizeof(float)));
    h_mspec_embed.resize((size_t)MAX_BATCH_TOKENS * D_MODEL);
    CUDA_CHECK(cudaMalloc(&d_mtp_embed_b_raw, (size_t)N_SPEC_DRAFT * D_MODEL * sizeof(float)));
    for (int i = 0; i < N_SPEC_DRAFT; ++i) {
      d_mtp_embed_b.p[i] = d_mtp_embed_b_raw + (size_t)i * D_MODEL;
      CUDA_CHECK(cudaMalloc(&d_mtp_concat_b.p[i], MTP_FC_IN_DIM * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&d_mtp_chain_b[0].p[i], D_MODEL * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&d_mtp_chain_b[1].p[i], D_MODEL * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&d_mtp_concat_q8_b.p[i], BLOCKS_MTP_FC_IN * sizeof(block_q8_K)));
      CUDA_CHECK(cudaMalloc(&d_mtp_scratch_q8_b.p[i], BLOCKS_PER_COL * sizeof(block_q8_K)));
    }

    extra_dn0.resize(max_sessions - 1);
    extra_dn1.resize(max_sessions - 1);
    extra_d_x.resize(max_sessions - 1, nullptr);
    for (int i = 0; i < max_sessions - 1; ++i) {
      alloc_deltanet(0, dn_split, extra_dn0[i]);
      alloc_deltanet(1, DELTANET_LAYERS - dn_split, extra_dn1[i]);
      CUDA_CHECK(cudaSetDevice(1));
      CUDA_CHECK(cudaMalloc(&extra_d_x[i], D_MODEL * sizeof(float)));
    }
  }
}

void Engine::Impl::run_cpu_attention(const CpuAttnJob& job) {
  ctrl->attn = job;
  ctrl->job = CpuJob::ColdAttention;
  ctrl->cpu_done_count.store(0, std::memory_order_relaxed);
  ctrl->cpu_start_layer.store(global_step++, std::memory_order_release);
  while (ctrl->cpu_done_count.load(std::memory_order_acquire) < 8) _mm_pause();
}

void Engine::Impl::start_workers() {
  ctrl = new CpuSpinControl();
  const size_t dma_aligned_size = (sizeof(PinnedDmaData) + 4095) & ~size_t(4095);
  dma = (PinnedDmaData*)aligned_alloc(4096, dma_aligned_size);
  std::memset(dma, 0, dma_aligned_size);
  CUDA_CHECK(cudaHostRegister(dma, dma_aligned_size, cudaHostRegisterDefault));
  for (int c = 0; c < 8; ++c) workers.emplace_back(zen4_full_engine_worker, c, ctrl, dma, ram_cpu_neurons);
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
}

void Engine::Impl::reset_sequence() {
  committed.clear();
  has_anchor = false;
  CUDA_CHECK(cudaSetDevice(0));
  const size_t dn0_state = (size_t)dn_split * DELTANET_V_HEADS * DELTANET_HEAD_DIM * DELTANET_HEAD_DIM;
  const size_t dn0_hist = (size_t)dn_split * DELTANET_QKV_DIM * (CONV_KERNEL - 1);
  CUDA_CHECK(cudaMemsetAsync(deltanet.state, 0, dn0_state * sizeof(float), stream_main));
  CUDA_CHECK(cudaMemsetAsync(deltanet.hist, 0, dn0_hist * sizeof(float), stream_main));
  if (num_gpus == 2) {
    CUDA_CHECK(cudaSetDevice(1));
    const size_t dn1_state = (size_t)(DELTANET_LAYERS - dn_split) * DELTANET_V_HEADS * DELTANET_HEAD_DIM * DELTANET_HEAD_DIM;
    const size_t dn1_hist = (size_t)(DELTANET_LAYERS - dn_split) * DELTANET_QKV_DIM * (CONV_KERNEL - 1);
    CUDA_CHECK(cudaMemsetAsync(deltanet_g1.state, 0, dn1_state * sizeof(float), stream_g1));
    CUDA_CHECK(cudaMemsetAsync(deltanet_g1.hist, 0, dn1_hist * sizeof(float), stream_g1));
    CUDA_CHECK(cudaStreamSynchronize(stream_g1));
    CUDA_CHECK(cudaSetDevice(0));
  }
  CUDA_CHECK(cudaStreamSynchronize(stream_main));
}

std::vector<char*> Engine::Impl::kv_layer_bases() {
  std::vector<char*> bases(KV_LAYERS);
  if (num_gpus == 1) {
    for (int l = 0; l < KV_LAYERS; ++l) bases[l] = reinterpret_cast<char*>(kv->host_layer(l));
  } else {
    for (int l = 0; l < fa_split; ++l) bases[l] = reinterpret_cast<char*>(kv->host_layer(l));
    for (int l = fa_split; l < KV_LAYERS; ++l) bases[l] = reinterpret_cast<char*>(kv_g1->host_layer(l - fa_split));
  }
  return bases;
}

// The recurrent part of a checkpoint, in this order: DeltaNet state, conv history, d_x.
constexpr size_t kCheckpointRecurrentBytes = (kDeltaNetStateFloats + kDeltaNetHistFloats + D_MODEL) * sizeof(float);

// Stores the committed tokens as a disk checkpoint. The KV of every committed position is in the host store.
void Engine::Impl::save_checkpoint() {
  std::vector<char> recurrent(kCheckpointRecurrentBytes);
  char* at = recurrent.data();
  CUDA_CHECK(cudaSetDevice(0));
  CUDA_CHECK(cudaStreamSynchronize(stream_main));
  const size_t dn0_state = (size_t)dn_split * DELTANET_V_HEADS * DELTANET_HEAD_DIM * DELTANET_HEAD_DIM;
  const size_t dn0_hist = (size_t)dn_split * DELTANET_QKV_DIM * (CONV_KERNEL - 1);
  CUDA_CHECK(cudaMemcpy(at, deltanet.state, dn0_state * sizeof(float), cudaMemcpyDeviceToHost));
  at += dn0_state * sizeof(float);
  if (num_gpus == 2) {
    CUDA_CHECK(cudaSetDevice(1));
    CUDA_CHECK(cudaStreamSynchronize(stream_g1));
    const size_t dn1_state = (size_t)(DELTANET_LAYERS - dn_split) * DELTANET_V_HEADS * DELTANET_HEAD_DIM * DELTANET_HEAD_DIM;
    CUDA_CHECK(cudaMemcpy(at, deltanet_g1.state, dn1_state * sizeof(float), cudaMemcpyDeviceToHost));
    at += dn1_state * sizeof(float);
  }
  CUDA_CHECK(cudaSetDevice(0));
  CUDA_CHECK(cudaMemcpy(at, deltanet.hist, dn0_hist * sizeof(float), cudaMemcpyDeviceToHost));
  at += dn0_hist * sizeof(float);
  if (num_gpus == 2) {
    CUDA_CHECK(cudaSetDevice(1));
    const size_t dn1_hist = (size_t)(DELTANET_LAYERS - dn_split) * DELTANET_QKV_DIM * (CONV_KERNEL - 1);
    CUDA_CHECK(cudaMemcpy(at, deltanet_g1.hist, dn1_hist * sizeof(float), cudaMemcpyDeviceToHost));
    at += dn1_hist * sizeof(float);
  }
  CUDA_CHECK(cudaSetDevice(head_dev));
  CUDA_CHECK(cudaMemcpy(at, d_x, D_MODEL * sizeof(float), cudaMemcpyDeviceToHost));
  const auto bases = kv_layer_bases();
  disk->save(committed, static_cast<int>(committed.size()), bases.data(), std::move(recurrent));
}

// Puts the model in the state of prompt[0..c) committed, prompt[c] pending. False when the
// checkpoint could not be read; the host KV store is then overwritten and the caller resets.
bool Engine::Impl::restore_checkpoint(const std::vector<int>& prompt, int c) {
  std::vector<char> recurrent;
  const auto bases = kv_layer_bases();
  CUDA_CHECK(cudaSetDevice(0));
  CUDA_CHECK(cudaStreamSynchronize(stream_main));
  if (num_gpus == 2) {
    CUDA_CHECK(cudaSetDevice(1));
    CUDA_CHECK(cudaStreamSynchronize(stream_g1));
  }
  if (!disk->load(prompt, c, bases.data(), recurrent)) return false;
  const char* at = recurrent.data();
  const size_t dn0_state = (size_t)dn_split * DELTANET_V_HEADS * DELTANET_HEAD_DIM * DELTANET_HEAD_DIM;
  const size_t dn0_hist = (size_t)dn_split * DELTANET_QKV_DIM * (CONV_KERNEL - 1);
  CUDA_CHECK(cudaSetDevice(0));
  CUDA_CHECK(cudaMemcpy(deltanet.state, at, dn0_state * sizeof(float), cudaMemcpyHostToDevice));
  at += dn0_state * sizeof(float);
  if (num_gpus == 2) {
    CUDA_CHECK(cudaSetDevice(1));
    const size_t dn1_state = (size_t)(DELTANET_LAYERS - dn_split) * DELTANET_V_HEADS * DELTANET_HEAD_DIM * DELTANET_HEAD_DIM;
    CUDA_CHECK(cudaMemcpy(deltanet_g1.state, at, dn1_state * sizeof(float), cudaMemcpyHostToDevice));
    at += dn1_state * sizeof(float);
  }
  CUDA_CHECK(cudaSetDevice(0));
  CUDA_CHECK(cudaMemcpy(deltanet.hist, at, dn0_hist * sizeof(float), cudaMemcpyHostToDevice));
  at += dn0_hist * sizeof(float);
  if (num_gpus == 2) {
    CUDA_CHECK(cudaSetDevice(1));
    const size_t dn1_hist = (size_t)(DELTANET_LAYERS - dn_split) * DELTANET_QKV_DIM * (CONV_KERNEL - 1);
    CUDA_CHECK(cudaMemcpy(deltanet_g1.hist, at, dn1_hist * sizeof(float), cudaMemcpyHostToDevice));
    at += dn1_hist * sizeof(float);
  }
  CUDA_CHECK(cudaSetDevice(head_dev));
  CUDA_CHECK(cudaMemcpy(d_x, at, D_MODEL * sizeof(float), cudaMemcpyHostToDevice));
  kv->restored(stream_main, c);
  if (num_gpus == 2) kv_g1->restored(stream_g1, c);
  committed.assign(prompt.begin(), prompt.begin() + c);
  has_anchor = true;
  anchor = prompt[c];
  return true;
}

void Engine::Impl::embed_to_device(int token_id, float* d_target, int dev) {
  CUDA_CHECK(cudaSetDevice(dev));
  for (int i = 0; i < D_MODEL; ++i) h_x_stage[i] = bf16_to_fp32(embed_tokens_bf16[(size_t)token_id * D_MODEL + i]);
  CUDA_CHECK(cudaMemcpy(d_target, h_x_stage.data(), D_MODEL * sizeof(float), cudaMemcpyHostToDevice));
}

// The MTP draft's logits over the first kDraftVocab token ids only. Any proposal keeps the
// output exact (verify_draft); BPE ids are in merge order, so this prefix holds the frequent
// tokens: ids below 98304 are 99.1 to 99.4% of the tokens of model outputs, wiki text and code
// (2026-11-13 count), for 40% of the LM head reads.
constexpr int kDraftVocab = 98304;
static_assert(kDraftVocab % 8 == 0 && kDraftVocab <= VOCAB_SIZE, "whole blocks of 8 rows");

void Engine::Impl::compute_draft_logits(float* d_hidden, const float* d_norm_w) {
  CUDA_CHECK(cudaSetDevice(head_dev));
  cudaStream_t hs = head_stream();
  cuda_rmsnorm_and_quant_q8K_kernel<<<1, 256, 0, hs>>>(d_hidden, d_norm_w, d_x_norm, d_x_q8);
  if (d_lm_head_q8)
    cuda_matvec_qw_kernel<BLOCKS_PER_COL><<<kDraftVocab / 8, 256, 0, hs>>>(d_lm_head_q8, d_x_q8, d_logits, kDraftVocab, false);
  else
    cuda_matvec_qw_kernel<BLOCKS_PER_COL><<<kDraftVocab / 8, 256, 0, hs>>>(d_lm_head_qw, d_x_q8, d_logits, kDraftVocab, false);
}

// Logits of every slot of the batch just run, reading the LM head once. Each slot's values are
// the same as compute_logits gives (the batched dot sums each token the same way).
void Engine::Impl::compute_slot_logits() {
  CUDA_CHECK(cudaSetDevice(head_dev));
  cudaStream_t hs = head_stream();
  const SpecBuffers& sb = head_spec();
  cuda_rmsnorm_and_quant_q8K_batch_kernel<<<N_SPEC_DRAFT, 256, 0, hs>>>(sb.x, d_final_norm_1pw, SlotPtrs<float>{}, sb.x_q8);
  if (d_lm_head_q8)
    launch_matvec_qw_batch<BLOCKS_PER_COL>(hs, d_lm_head_q8, sb.x_q8, slot_logits, VOCAB_SIZE);
  else
    launch_matvec_qw_batch<BLOCKS_PER_COL>(hs, d_lm_head_qw, sb.x_q8, slot_logits, VOCAB_SIZE);
}

int Engine::Impl::argmax_logits(const float* d_l, int limit) {
  CUDA_CHECK(cudaSetDevice(head_dev));
  cudaStream_t hs = head_stream();
  cuda_argmax_kernel<<<1, 256, 0, hs>>>(d_l, limit, d_best_id);
  int best_id = 0;
  CUDA_CHECK(cudaMemcpyAsync(&best_id, d_best_id, sizeof(int), cudaMemcpyDeviceToHost, hs));
  CUDA_CHECK(cudaStreamSynchronize(hs));
  return best_id;
}

// Token history one generate() call samples against. `all` is prompt plus output
// (repetition penalty); `output` is this call's output only (presence penalty).
struct Engine::Impl::History {
  std::unordered_set<int> all;
  std::unordered_set<int> output;
};

// The MTP head's proposal for the next draft: its distribution under the same sampling
// parameters, over the draft vocabulary, with no penalties.
Distribution Engine::Impl::draft_distribution(float* d_hidden, const float* d_norm_w, const SamplingParams& params) {
  compute_draft_logits(d_hidden, d_norm_w);
  return distribution_from_logits(d_logits, std::min(kDraftVocab, options.vocab_limit), params, nullptr);
}

// The distribution the next token is drawn from, from logits [0, limit) already on the GPU.
// Penalties apply only with a history (they change the logits in place).
Distribution Engine::Impl::distribution_from_logits(float* d_l, int limit, const SamplingParams& params, const History* history) {
  CUDA_CHECK(cudaSetDevice(head_dev));
  cudaStream_t hs = head_stream();
  auto penalize = [&](const std::unordered_set<int>& ids, int mode, float amount) {
    if (ids.empty()) return;
    const std::vector<int> flat(ids.begin(), ids.end());
    CUDA_CHECK(cudaMemcpyAsync(d_penalty_ids, flat.data(), flat.size() * sizeof(int), cudaMemcpyHostToDevice, hs));
    const int n = static_cast<int>(flat.size());
    cuda_penalty_kernel<<<(n + 255) / 256, 256, 0, hs>>>(d_l, d_penalty_ids, n, mode, amount);
    CUDA_CHECK(cudaStreamSynchronize(hs));  // `flat` dies at the end of this lambda
  };
  if (history && params.repetition_penalty != 1.0f) penalize(history->all, 0, params.repetition_penalty);
  if (history && params.presence_penalty != 0.0f) penalize(history->output, 1, params.presence_penalty);

  if (params.greedy()) return {{argmax_logits(d_l, limit), 1.0}};

  if (params.uses_fast_topk()) {
    const int k = params.top_k;
    cuda_topk_slices_kernel<<<kTopkSlices, 256, 0, hs>>>(d_l, limit, k, d_topk_cand_vals, d_topk_cand_ids);
    cuda_topk_merge_kernel<<<1, 256, 0, hs>>>(d_topk_cand_vals, d_topk_cand_ids, k, d_topk_vals, d_topk_ids);
    std::vector<float> vals(k);
    std::vector<int> ids(k);
    CUDA_CHECK(cudaMemcpyAsync(vals.data(), d_topk_vals, k * sizeof(float), cudaMemcpyDeviceToHost, hs));
    CUDA_CHECK(cudaMemcpyAsync(ids.data(), d_topk_ids, k * sizeof(int), cudaMemcpyDeviceToHost, hs));
    CUDA_CHECK(cudaStreamSynchronize(hs));
    std::vector<Candidate> candidates(k);
    for (int i = 0; i < k; ++i) candidates[i] = {ids[i], vals[i]};
    return warp(candidates, params);
  }

  // Unrestricted top_k (top_k == 0 or top_k > 64): exact full-vocab selection on host.
  std::vector<float> host_logits(limit);
  CUDA_CHECK(cudaMemcpyAsync(host_logits.data(), d_l, (size_t)limit * sizeof(float), cudaMemcpyDeviceToHost, hs));
  CUDA_CHECK(cudaStreamSynchronize(hs));
  std::vector<Candidate> candidates(limit);
  for (int i = 0; i < limit; ++i) candidates[i] = {i, host_logits[i]};
  const int k = (params.top_k == 0 || params.top_k > limit) ? limit : params.top_k;
  auto cmp = [](const Candidate& a, const Candidate& b) { return a.logit > b.logit; };
  if (k < limit) {
    std::nth_element(candidates.begin(), candidates.begin() + k, candidates.end(), cmp);
    candidates.resize(k);
  }
  std::sort(candidates.begin(), candidates.end(), cmp);
  return warp(candidates, params);
}

void Engine::Impl::mtp_draft_at_pos(const float* d_hidden_prev, int next_token_id, int mtp_pos, float* d_hidden_out,
                                    KvCache* kv_override) {
  CUDA_CHECK(cudaSetDevice(head_dev));
  cudaStream_t hs = head_stream();
  embed_to_device(next_token_id, d_mtp_embed_in, head_dev);
  KvCache& target_kv = kv_override ? *kv_override : head_kv();
  launch_mtp_draft_step(hs, d_mtp, d_hidden_prev, d_mtp_embed_in, d_mtp_concat, d_mtp_concat_q8, d_mtp_scratch_q8_5120, d_mtp_cur,
                        d_mtp_cur_norm, d_mtp_cur_q8, d_mtp_qz, d_mtp_kv, d_mtp_attn_out, d_mtp_attn_q8, d_mtp_mid, d_mtp_mid_q8, target_kv,
                        mtp_pos, d_hidden_out, mtp_kv_layer());
  CUDA_CHECK(cudaStreamSynchronize(hs));  // the next embed_to_device overwrites d_mtp_embed_in
}

// Every weight matrix in VRAM (DeltaNet, FullAttn, Gate, Hot-FFN) and DDR5
// (Cold-FFN) is read once per layer for all N_SPEC_DRAFT candidate tokens.
void Engine::Impl::run_speculative_batch(const int pos[N_SPEC_DRAFT], const int tok_ids[N_SPEC_DRAFT]) {
  for (int t = 0; t < N_SPEC_DRAFT; ++t) embed_to_device(tok_ids[t], spec.x[t], 0);

  if (num_gpus == 2) {
    // Stage 0 on GPU 0: layers 0..split_layer-1, 100% GPU-resident FFN, zero host syncs.
    CUDA_CHECK(cudaSetDevice(0));
    int dn_idx = 0, fa_idx = 0;
    for (int l = 0; l < split_layer; ++l) {
      const bool is_full_attn = ((l + 1) % 4 == 0);
      if (!is_full_attn) {
        launch_deltanet_layer_batch(stream_main, d_deltanet_layers[l], spec, deltanet, dn_idx++, d_hp_qkv[l]);
      } else {
        launch_full_attn_layer_batch(stream_main, d_fullattn_layers[l], spec, *kv, fa_idx++, pos, d_hp_v[l]);
      }
      const GPUFullFFNWeights* wf = d_full_ffn_layers[l];
      const float* post_norm_w = is_full_attn ? d_fullattn_layers[l]->post_attn_layernorm : d_deltanet_layers[l]->post_attn_layernorm;
      cuda_rmsnorm_and_quant_q8K_batch_kernel<<<N_SPEC_DRAFT, 256, 0, stream_main>>>(spec.x, post_norm_w, SlotPtrs<float>{}, spec.x_q8);
      launch_ffn_gpu_full_batch_kernel(stream_main, wf->w_gate, wf->w_up, spec.x_q8, spec.mid);
      cuda_quantize_vec_to_q8K_batch_kernel<<<dim3(BLOCKS_FULL_FFN, N_SPEC_DRAFT), 32, 0, stream_main>>>(spec.mid, spec.mid_q8);
      if (d_hp_down[l])
        launch_matvec_qw_batch<BLOCKS_FULL_FFN>(stream_main, d_hp_down[l], spec.mid_q8, spec.x, D_MODEL, true);
      else
        launch_matvec_qw_batch<BLOCKS_FULL_FFN>(stream_main, wf->w_down, spec.mid_q8, spec.x, D_MODEL, true);
      stats.layer_dispatches++;
    }
    // Single 80 KB activation transfer GPU 0 -> GPU 1.
    CUDA_CHECK(cudaMemcpyPeerAsync(d_spec_x_g1, 1, d_spec_x_g0, 0, (size_t)N_SPEC_DRAFT * D_MODEL * sizeof(float), stream_main));
    CUDA_CHECK(cudaEventRecord(ev_xfer_done[0], stream_main));

    // Stage 1 on GPU 1: layers split_layer..N_LAYERS-1, 100% GPU-resident FFN.
    CUDA_CHECK(cudaSetDevice(1));
    CUDA_CHECK(cudaStreamWaitEvent(stream_g1, ev_xfer_done[0]));
    dn_idx = 0;
    fa_idx = 0;
    for (int l = split_layer; l < N_LAYERS; ++l) {
      const bool is_full_attn = ((l + 1) % 4 == 0);
      if (!is_full_attn) {
        launch_deltanet_layer_batch(stream_g1, d_deltanet_layers[l], spec_g1, deltanet_g1, dn_idx++, d_hp_qkv[l]);
      } else {
        launch_full_attn_layer_batch(stream_g1, d_fullattn_layers[l], spec_g1, *kv_g1, fa_idx++, pos, d_hp_v[l]);
      }
      const GPUFullFFNWeights* wf = d_full_ffn_layers[l];
      const float* post_norm_w = is_full_attn ? d_fullattn_layers[l]->post_attn_layernorm : d_deltanet_layers[l]->post_attn_layernorm;
      cuda_rmsnorm_and_quant_q8K_batch_kernel<<<N_SPEC_DRAFT, 256, 0, stream_g1>>>(spec_g1.x, post_norm_w, SlotPtrs<float>{},
                                                                                   spec_g1.x_q8);
      launch_ffn_gpu_full_batch_kernel(stream_g1, wf->w_gate, wf->w_up, spec_g1.x_q8, spec_g1.mid);
      cuda_quantize_vec_to_q8K_batch_kernel<<<dim3(BLOCKS_FULL_FFN, N_SPEC_DRAFT), 32, 0, stream_g1>>>(spec_g1.mid, spec_g1.mid_q8);
      if (d_hp_down[l])
        launch_matvec_qw_batch<BLOCKS_FULL_FFN>(stream_g1, d_hp_down[l], spec_g1.mid_q8, spec_g1.x, D_MODEL, true);
      else
        launch_matvec_qw_batch<BLOCKS_FULL_FFN>(stream_g1, wf->w_down, spec_g1.mid_q8, spec_g1.x, D_MODEL, true);
      stats.layer_dispatches++;
    }
    return;
  }

  CUDA_CHECK(cudaSetDevice(0));
  int dn_idx = 0, fa_idx = 0;
  for (int l = 0; l < N_LAYERS; ++l) {
    const bool is_full_attn = ((l + 1) % 4 == 0);

    if (!is_full_attn) {
      launch_deltanet_layer_batch(stream_main, d_deltanet_layers[l], spec, deltanet, dn_idx);
      dn_idx++;
    } else {
      launch_full_attn_layer_batch(stream_main, d_fullattn_layers[l], spec, *kv, fa_idx, pos);
      fa_idx++;
    }

    GPUFFNWeights* w_ffn = d_ffn_layers[l];
    const float* post_norm_w = is_full_attn ? d_fullattn_layers[l]->post_attn_layernorm : d_deltanet_layers[l]->post_attn_layernorm;

    cuda_rmsnorm_and_quant_q8K_batch_kernel<<<N_SPEC_DRAFT, 256, 0, stream_main>>>(spec.x, post_norm_w, SlotPtrs<float>{}, spec.x_q8);
    CUDA_CHECK(cudaMemcpyAsync(dma->x_q8, d_spec_x_q8, sizeof(dma->x_q8), cudaMemcpyDeviceToHost, stream_main));
    CUDA_CHECK(cudaEventRecord(ev_x_on_host, stream_main));
    // The streamed cold neurons need only x: they start first and run beside everything below.
    CUDA_CHECK(cudaStreamWaitEvent(stream_cold, ev_x_on_host));
    const StreamStage::Source src = stage.ensure(l);
    CUDA_CHECK(cudaStreamWaitEvent(stream_cold, src.ready));
    launch_cold_stream_ffn(stream_cold, src.packets, w_ffn->w_gate_cpu, spec.x_q8, d_stream_partials);
    CUDA_CHECK(cudaEventRecord(ev_stream_done, stream_cold));

    // The CPU starts its up pass as soon as x is on the host; the gate follows while it runs.
    launch_ffn_gate_batch_kernel(stream_main, w_ffn->w_gate_cpu, spec.x_q8, d_gate_vals);
    CUDA_CHECK(cudaMemcpyAsync(dma->gate_vals, d_gate_vals, sizeof(dma->gate_vals), cudaMemcpyDeviceToHost, stream_main));
    CUDA_CHECK(cudaEventRecord(ev_gate_on_host, stream_main));

    CUDA_CHECK(cudaEventSynchronize(ev_x_on_host));
    const int ffn_step = global_step++;
    ctrl->job = CpuJob::Ffn;
    ctrl->ffn_layer = l;
    ctrl->cpu_done_count.store(0, std::memory_order_relaxed);
    ctrl->cpu_start_layer.store(ffn_step, std::memory_order_release);

    // Queued before the gate wait, so the GPU goes from the gate straight into the hot FFN.
    launch_ffn_gpu_hot_batch_kernel(stream_main, w_ffn->w_gate_gpu, w_ffn->w_up_gpu, spec.x_q8, spec.mid);
    cuda_quantize_vec_to_q8K_batch_kernel<<<dim3(BLOCKS_GPU_SLICE, N_SPEC_DRAFT), 32, 0, stream_main>>>(spec.mid, spec.mid_q8);
    launch_matvec_qw_batch<BLOCKS_GPU_SLICE>(stream_main, w_ffn->w_down_gpu, spec.mid_q8, spec.x, D_MODEL, true);

    CUDA_CHECK(cudaEventSynchronize(ev_gate_on_host));
    ctrl->gate_ready.store(ffn_step, std::memory_order_release);

    // Each core's partial goes to the GPU as soon as that core is done, on its own stream, so only
    // the last core's copy follows the CPU's critical path.
    for (unsigned pending = 0xFFu; pending;) {
      for (int c = 0; c < 8; ++c) {
        if (!(pending & (1u << c)) || ctrl->core_done_step[c].load(std::memory_order_acquire) != ffn_step) continue;
        CUDA_CHECK(cudaMemcpyAsync(d_cpu_partials_spec + (size_t)c * N_SPEC_DRAFT * D_MODEL, dma->y_cpu_partials[c],
                                   sizeof(dma->y_cpu_partials[c]), cudaMemcpyHostToDevice, stream_copy));
        pending &= ~(1u << c);
      }
      if (pending) _mm_pause();
    }
    CUDA_CHECK(cudaEventRecord(ev_partials_on_gpu, stream_copy));
    CUDA_CHECK(cudaStreamWaitEvent(stream_main, ev_partials_on_gpu));
    CUDA_CHECK(cudaStreamWaitEvent(stream_main, ev_stream_done));
    cuda_add_cold_partials_batch_kernel<<<D_MODEL / 256, 256, 0, stream_main>>>(spec.x, d_cpu_partials_spec, d_stream_partials);
    CUDA_CHECK(cudaStreamSynchronize(stream_main));
    // The sync above waited for this layer's stream kernel, so its buffer is free for layer l + 2.
    stage.ensure((l + 1) % N_LAYERS);
    stage.ensure((l + 2) % N_LAYERS);

    stats.layer_dispatches++;
  }
}

// Rewinds the DeltaNet state to just after batch slot `slot` (< N_SPEC_DRAFT - 1).
void Engine::Impl::restore_deltanet_snapshot(int slot) {
  CUDA_CHECK(cudaSetDevice(0));
  const size_t dn0_hist = (size_t)dn_split * DELTANET_QKV_DIM * (CONV_KERNEL - 1);
  launch_deltanet_replay(stream_main, deltanet, slot, dn_split);
  CUDA_CHECK(cudaMemcpyAsync(deltanet.hist, deltanet.hist_snap[slot], dn0_hist * sizeof(float), cudaMemcpyDeviceToDevice, stream_main));
  if (num_gpus == 2) {
    CUDA_CHECK(cudaSetDevice(1));
    const int dn1 = DELTANET_LAYERS - dn_split;
    const size_t dn1_hist = (size_t)dn1 * DELTANET_QKV_DIM * (CONV_KERNEL - 1);
    launch_deltanet_replay(stream_g1, deltanet_g1, slot, dn1);
    CUDA_CHECK(cudaMemcpyAsync(deltanet_g1.hist, deltanet_g1.hist_snap[slot], dn1_hist * sizeof(float), cudaMemcpyDeviceToDevice, stream_g1));
    CUDA_CHECK(cudaStreamSynchronize(stream_g1));
    CUDA_CHECK(cudaSetDevice(0));
  }
  CUDA_CHECK(cudaStreamSynchronize(stream_main));
}

void Engine::Impl::reset_slot(int sid) {
  SessionSlot& s = sessions[sid];
  s.committed.clear();
  s.has_anchor = false;
  CUDA_CHECK(cudaSetDevice(0));
  const size_t dn0_state = (size_t)dn_split * DELTANET_V_HEADS * DELTANET_HEAD_DIM * DELTANET_HEAD_DIM;
  const size_t dn0_hist = (size_t)dn_split * DELTANET_QKV_DIM * (CONV_KERNEL - 1);
  CUDA_CHECK(cudaMemsetAsync(s.dn0->state, 0, dn0_state * sizeof(float), stream_main));
  CUDA_CHECK(cudaMemsetAsync(s.dn0->hist, 0, dn0_hist * sizeof(float), stream_main));
  CUDA_CHECK(cudaSetDevice(1));
  const size_t dn1_state = (size_t)(DELTANET_LAYERS - dn_split) * DELTANET_V_HEADS * DELTANET_HEAD_DIM * DELTANET_HEAD_DIM;
  const size_t dn1_hist = (size_t)(DELTANET_LAYERS - dn_split) * DELTANET_QKV_DIM * (CONV_KERNEL - 1);
  CUDA_CHECK(cudaMemsetAsync(s.dn1->state, 0, dn1_state * sizeof(float), stream_g1));
  CUDA_CHECK(cudaMemsetAsync(s.dn1->hist, 0, dn1_hist * sizeof(float), stream_g1));
  CUDA_CHECK(cudaStreamSynchronize(stream_g1));
  CUDA_CHECK(cudaSetDevice(0));
  CUDA_CHECK(cudaStreamSynchronize(stream_main));
}

void Engine::Impl::restore_deltanet_snapshot_slot(int sid, int slot) {
  SessionSlot& s = sessions[sid];
  CUDA_CHECK(cudaSetDevice(0));
  const size_t dn0_hist = (size_t)dn_split * DELTANET_QKV_DIM * (CONV_KERNEL - 1);
  launch_deltanet_replay(stream_main, *s.dn0, slot, dn_split);
  CUDA_CHECK(cudaMemcpyAsync(s.dn0->hist, s.dn0->hist_snap[slot], dn0_hist * sizeof(float), cudaMemcpyDeviceToDevice, stream_main));
  CUDA_CHECK(cudaSetDevice(1));
  const int dn1 = DELTANET_LAYERS - dn_split;
  const size_t dn1_hist = (size_t)dn1 * DELTANET_QKV_DIM * (CONV_KERNEL - 1);
  launch_deltanet_replay(stream_g1, *s.dn1, slot, dn1);
  CUDA_CHECK(cudaMemcpyAsync(s.dn1->hist, s.dn1->hist_snap[slot], dn1_hist * sizeof(float), cudaMemcpyDeviceToDevice, stream_g1));
}

PrefixMatch Engine::Impl::match_prefix_slot(int sid, const std::vector<int>& prompt) const {
  const SessionSlot& s = sessions[sid];
  PrefixMatch match;
  if (!s.has_anchor) return match;
  match.state_tokens = static_cast<int>(s.committed.size()) + 1;
  const size_t limit = std::min(s.committed.size(), prompt.size());
  const size_t common = std::mismatch(s.committed.begin(), s.committed.begin() + limit, prompt.begin()).first - s.committed.begin();
  match.common_tokens = static_cast<int>(common);
  if (common == s.committed.size() && s.committed.size() < prompt.size() && prompt[s.committed.size()] == s.anchor) {
    match.common_tokens = match.state_tokens;
    match.reusable = true;
  }
  return match;
}

PrepareResult Engine::Impl::prepare_slot(int sid, const std::vector<int>& prompt, const PrefillProgress& progress) {
  SessionSlot& s = sessions[sid];
  const int n = static_cast<int>(prompt.size());
  const PrefixMatch match = match_prefix_slot(sid, prompt);
  if (!match.reusable) {
    reset_slot(sid);
    s.has_anchor = true;
    s.anchor = prompt[0];
  }

  PrepareResult result;
  result.reused_tokens = static_cast<int>(s.committed.size());
  const int total = n - 1 - result.reused_tokens;

  prefiller->set_session_state(*s.kv0, s.dn0->state, s.dn0->hist);
  prefiller_g1->set_session_state(*s.kv1, s.dn1->state, s.dn1->hist);

  struct Chunk {
    int p;
    int count;
  };
  std::vector<Chunk> chunks;
  for (int p = static_cast<int>(s.committed.size()); p < n - 1;) {
    const int count = std::min(prefiller->max_batch(), n - 1 - p);
    chunks.push_back({p, count});
    p += count;
  }

  bool in_flight = false;
  int prev_idx = -1;
  auto finish_prev = [&](bool gpu0_ahead) -> bool {
    if (!in_flight) return true;
    const Chunk& prev = chunks[prev_idx];
    CUDA_CHECK(cudaSetDevice(1));
    CUDA_CHECK(cudaEventSynchronize(ev_g1_chunk_done[prev_idx % 2]));
    s.committed.insert(s.committed.end(), prompt.begin() + prev.p, prompt.begin() + prev.p + prev.count);
    s.anchor = prompt[prev.p + prev.count];
    result.prefilled_tokens += prev.count;
    in_flight = false;
    if (progress && !progress(result.prefilled_tokens, total)) {
      if (gpu0_ahead) {
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaStreamSynchronize(stream_main));
        CUDA_CHECK(cudaStreamSynchronize(stream_xfer));
        reset_slot(sid);
      }
      return false;
    }
    return true;
  };

  for (int ci = 0; ci < static_cast<int>(chunks.size()); ++ci) {
    const Chunk& ch = chunks[ci];
    const int buf = ci % 2;

    CUDA_CHECK(cudaSetDevice(0));
    if (ci > 0) CUDA_CHECK(cudaStreamWaitEvent(stream_main, ev_xfer_src_free));
    prefiller->run_stage(stream_main, prompt.data() + ch.p, ch.count, ch.p, nullptr, nullptr, d_pipe_stage_g0, /*sync=*/false);
    CUDA_CHECK(cudaEventRecord(ev_g0_stage_ready, stream_main));

    CUDA_CHECK(cudaStreamWaitEvent(stream_xfer, ev_g0_stage_ready));
    if (ci >= 2) CUDA_CHECK(cudaStreamWaitEvent(stream_xfer, ev_g1_chunk_done[buf]));
    CUDA_CHECK(
        cudaMemcpyPeerAsync(d_pipe_in_g1[buf], 1, d_pipe_stage_g0, 0, (size_t)ch.count * D_MODEL * sizeof(float), stream_xfer));
    CUDA_CHECK(cudaEventRecord(ev_xfer_src_free, stream_xfer));
    CUDA_CHECK(cudaEventRecord(ev_xfer_done[buf], stream_xfer));

    if (in_flight) {
      if (!finish_prev(true)) return result;
    }

    CUDA_CHECK(cudaSetDevice(1));
    CUDA_CHECK(cudaStreamWaitEvent(stream_g1, ev_xfer_done[buf]));
    prefiller_g1->run_stage(stream_g1, prompt.data() + ch.p, ch.count, ch.p, d_pipe_in_g1[buf], ch.p == 0 ? nullptr : s.d_x, s.d_x,
                            /*sync=*/false);
    CUDA_CHECK(cudaEventRecord(ev_g1_chunk_done[buf], stream_g1));
    in_flight = true;
    prev_idx = ci;
  }
  if (!finish_prev(false)) return result;
  result.completed = true;
  return result;
}

// Batched multi-session decode over 2 GPUs: reads every weight matrix ONCE for all S * N_SPEC_DRAFT tokens!
void Engine::Impl::run_speculative_multi(int S, const int slot_ids[], const int pos[][N_SPEC_DRAFT],
                                         const int tok_ids[][N_SPEC_DRAFT]) {
  const int n_tok = S * N_SPEC_DRAFT;
  for (int i = 0; i < S; ++i) {
    for (int t = 0; t < N_SPEC_DRAFT; ++t) {
      const int tok = tok_ids[i][t];
      float* dst = h_mspec_embed.data() + (size_t)(i * N_SPEC_DRAFT + t) * D_MODEL;
      const uint16_t* src = embed_tokens_bf16.data() + (size_t)tok * D_MODEL;
      for (int d = 0; d < D_MODEL; ++d) dst[d] = bf16_to_fp32(src[d]);
    }
  }
  CUDA_CHECK(cudaSetDevice(0));
  CUDA_CHECK(cudaMemcpyAsync(d_mspec_x_g0, h_mspec_embed.data(), (size_t)n_tok * D_MODEL * sizeof(float), cudaMemcpyHostToDevice,
                             stream_main));

  const DeltaNetState* dn0_ptrs[MAX_CONCURRENT_SESSIONS];
  KvCache* kv0_ptrs[MAX_CONCURRENT_SESSIONS];
  const DeltaNetState* dn1_ptrs[MAX_CONCURRENT_SESSIONS];
  KvCache* kv1_ptrs[MAX_CONCURRENT_SESSIONS];
  for (int i = 0; i < S; ++i) {
    dn0_ptrs[i] = sessions[slot_ids[i]].dn0;
    kv0_ptrs[i] = sessions[slot_ids[i]].kv0;
    dn1_ptrs[i] = sessions[slot_ids[i]].dn1;
    kv1_ptrs[i] = sessions[slot_ids[i]].kv1;
  }

  // Stage 0 on GPU 0: layers 0..split_layer-1
  int dn_idx = 0, fa_idx = 0;
  for (int l = 0; l < split_layer; ++l) {
    const bool is_full_attn = ((l + 1) % 4 == 0);
    if (!is_full_attn) {
      launch_deltanet_layer_multi(stream_main, d_deltanet_layers[l], mspec0, dn0_ptrs, S, dn_idx++, d_hp_qkv[l]);
    } else {
      launch_full_attn_layer_multi(stream_main, d_fullattn_layers[l], mspec0, kv0_ptrs, S, fa_idx++, pos, d_hp_v[l]);
    }
    const GPUFullFFNWeights* wf = d_full_ffn_layers[l];
    const float* post_norm_w = is_full_attn ? d_fullattn_layers[l]->post_attn_layernorm : d_deltanet_layers[l]->post_attn_layernorm;
    cuda_rmsnorm_and_quant_q8K_multi_kernel<<<n_tok, 256, 0, stream_main>>>(mspec0.x, post_norm_w, BatchPtrs<float>{}, mspec0.x_q8);
    launch_ffn_gpu_full_multi_kernel(stream_main, wf->w_gate, wf->w_up, mspec0.x_q8, mspec0.mid, S);
    cuda_quantize_vec_to_q8K_multi_kernel<<<dim3(BLOCKS_FULL_FFN, n_tok), 32, 0, stream_main>>>(mspec0.mid, mspec0.mid_q8);
    if (d_hp_down[l])
      launch_matvec_qw_multi<BLOCKS_FULL_FFN>(stream_main, d_hp_down[l], mspec0.mid_q8, mspec0.x, D_MODEL, S, true);
    else
      launch_matvec_qw_multi<BLOCKS_FULL_FFN>(stream_main, wf->w_down, mspec0.mid_q8, mspec0.x, D_MODEL, S, true);
    stats.layer_dispatches++;
  }
  CUDA_CHECK(cudaMemcpyPeerAsync(d_mspec_x_g1, 1, d_mspec_x_g0, 0, (size_t)n_tok * D_MODEL * sizeof(float), stream_main));
  CUDA_CHECK(cudaEventRecord(ev_xfer_done[0], stream_main));

  // Stage 1 on GPU 1: layers split_layer..N_LAYERS-1 + LM head
  CUDA_CHECK(cudaSetDevice(1));
  CUDA_CHECK(cudaStreamWaitEvent(stream_g1, ev_xfer_done[0]));
  dn_idx = 0;
  fa_idx = 0;
  for (int l = split_layer; l < N_LAYERS; ++l) {
    const bool is_full_attn = ((l + 1) % 4 == 0);
    if (!is_full_attn) {
      launch_deltanet_layer_multi(stream_g1, d_deltanet_layers[l], mspec1, dn1_ptrs, S, dn_idx++, d_hp_qkv[l]);
    } else {
      launch_full_attn_layer_multi(stream_g1, d_fullattn_layers[l], mspec1, kv1_ptrs, S, fa_idx++, pos, d_hp_v[l]);
    }
    const GPUFullFFNWeights* wf = d_full_ffn_layers[l];
    const float* post_norm_w = is_full_attn ? d_fullattn_layers[l]->post_attn_layernorm : d_deltanet_layers[l]->post_attn_layernorm;
    cuda_rmsnorm_and_quant_q8K_multi_kernel<<<n_tok, 256, 0, stream_g1>>>(mspec1.x, post_norm_w, BatchPtrs<float>{}, mspec1.x_q8);
    launch_ffn_gpu_full_multi_kernel(stream_g1, wf->w_gate, wf->w_up, mspec1.x_q8, mspec1.mid, S);
    cuda_quantize_vec_to_q8K_multi_kernel<<<dim3(BLOCKS_FULL_FFN, n_tok), 32, 0, stream_g1>>>(mspec1.mid, mspec1.mid_q8);
    if (d_hp_down[l])
      launch_matvec_qw_multi<BLOCKS_FULL_FFN>(stream_g1, d_hp_down[l], mspec1.mid_q8, mspec1.x, D_MODEL, S, true);
    else
      launch_matvec_qw_multi<BLOCKS_FULL_FFN>(stream_g1, wf->w_down, mspec1.mid_q8, mspec1.x, D_MODEL, S, true);
    stats.layer_dispatches++;
  }
  cuda_rmsnorm_and_quant_q8K_multi_kernel<<<n_tok, 256, 0, stream_g1>>>(mspec1.x, d_final_norm_1pw, BatchPtrs<float>{}, mspec1.x_q8);
  if (d_lm_head_q8)
    launch_matvec_qw_multi<BLOCKS_PER_COL>(stream_g1, d_lm_head_q8, mspec1.x_q8, mslot_logits, VOCAB_SIZE, S);
  else
    launch_matvec_qw_multi<BLOCKS_PER_COL>(stream_g1, d_lm_head_qw, mspec1.x_q8, mslot_logits, VOCAB_SIZE, S);
}

void Engine::Impl::scheduler_loop() {
  using Clock = std::chrono::steady_clock;
  struct ActiveReq {
    int sid = -1;
    PendingJob* job = nullptr;
    bool prefilled = false;
    std::mt19937_64 rng{std::random_device{}()};
    History history;
    int emitted = 0;
    Clock::time_point decode_started;
    DecodeStats local_stats;
  };
  std::vector<ActiveReq> active;

  auto finish_req = [&](ActiveReq& req, EndReason end, std::exception_ptr err = nullptr) {
    if (req.prefilled) {
      req.job->outcome.end = end;
      req.job->outcome.decode_stats = req.local_stats;
      req.job->outcome.decode_seconds = std::chrono::duration<double>(Clock::now() - req.decode_started).count();
    }
    req.job->err = err;
    sessions[req.sid].busy = false;
    {
      std::lock_guard<std::mutex> lock(req.job->mtx);
      req.job->done = true;
    }
    req.job->cv.notify_one();
  };

  auto admit = [&]() -> bool {
    std::unique_lock<std::mutex> lock(sched_mtx);
    if (active.empty() && job_queue.empty()) {
      sched_cv.wait(lock, [&] { return sched_stop || !job_queue.empty(); });
    }
    if (sched_stop && active.empty() && job_queue.empty()) return false;
    while (static_cast<int>(active.size()) < max_sessions && !job_queue.empty()) {
      PendingJob* job = job_queue.front();
      job_queue.pop_front();
      // Pick the free slot with the longest reusable prefix match.
      int best_sid = -1;
      int best_reused = -1;
      PrefixMatch best_match;
      for (int sid = 0; sid < max_sessions; ++sid) {
        if (sessions[sid].busy) continue;
        const PrefixMatch m = match_prefix_slot(sid, *job->prompt);
        const int score = m.reusable ? m.held_tokens() : -1;
        if (best_sid < 0 || score > best_reused) {
          best_sid = sid;
          best_reused = score;
          best_match = m;
        }
      }
      sessions[best_sid].busy = true;
      ActiveReq req;
      req.sid = best_sid;
      req.job = job;
      if (job->sampling.seed) req.rng.seed(*job->sampling.seed);
      if (job->cb && job->cb->on_match) job->cb->on_match(best_match);
      active.push_back(std::move(req));
    }
    return true;
  };

  while (admit()) {
    // 1. Prefill any newly admitted sessions so concurrent arrivals enter decode together.
    bool did_prefill = false;
    for (size_t i = 0; i < active.size();) {
      if (active[i].prefilled) {
        ++i;
        continue;
      }
      did_prefill = true;
      ActiveReq& req = active[i];
      try {
        const auto t0 = Clock::now();
        const PrefillProgress prog = req.job->cb ? req.job->cb->on_prefill : PrefillProgress{};
        const PrepareResult prep = prepare_slot(req.sid, *req.job->prompt, prog);
        const double pf_s = std::chrono::duration<double>(Clock::now() - t0).count();
        req.job->outcome.prepared = prep;
        req.job->outcome.prefill_seconds = pf_s;
        if (req.job->cb && req.job->cb->on_prepared) req.job->cb->on_prepared(prep, pf_s);
        if (!prep.completed) {
          finish_req(req, EndReason::SinkStopped);
          active.erase(active.begin() + i);
          continue;
        }
        if (req.job->sampling.repetition_penalty != 1.0f) {
          req.history.all.insert(sessions[req.sid].committed.begin(), sessions[req.sid].committed.end());
          req.history.all.insert(sessions[req.sid].anchor);
        }
        req.prefilled = true;
        req.decode_started = Clock::now();
        ++i;
      } catch (...) {
        finish_req(req, EndReason::SinkStopped, std::current_exception());
        active.erase(active.begin() + i);
      }
      // Check if more concurrent requests arrived while we prefilled this one.
      break;
    }
    if (did_prefill) continue;

    // 2. All active sessions are ready to decode: run ONE batched decode step across all of them!
    // First remove any session that hit context limit or 0 max_new_tokens.
    for (size_t i = 0; i < active.size();) {
      ActiveReq& req = active[i];
      const int cur_pos = static_cast<int>(sessions[req.sid].committed.size());
      if (req.emitted >= req.job->max_new_tokens) {
        finish_req(req, EndReason::MaxTokens);
        active.erase(active.begin() + i);
      } else if (cur_pos + N_SPEC_DRAFT > sessions[req.sid].kv0->max_pos()) {
        finish_req(req, EndReason::ContextFull);
        active.erase(active.begin() + i);
      } else {
        ++i;
      }
    }
    if (active.empty()) continue;

    const bool prof = std::getenv("QWEN38_PROFILE") != nullptr;
    const auto tp0 = Clock::now();
    const int S = static_cast<int>(active.size());
    int slot_ids[MAX_CONCURRENT_SESSIONS];
    int pos[MAX_CONCURRENT_SESSIONS][N_SPEC_DRAFT];
    int fed[MAX_CONCURRENT_SESSIONS][N_SPEC_DRAFT];
    std::array<std::array<Distribution, N_SPEC_DRAFT>, MAX_CONCURRENT_SESSIONS> proposal;

    for (int i = 0; i < S; ++i) {
      ActiveReq& req = active[i];
      SessionSlot& s = sessions[req.sid];
      slot_ids[i] = req.sid;
      const int cur_pos = static_cast<int>(s.committed.size());
      for (int t = 0; t < N_SPEC_DRAFT; ++t) {
        pos[i][t] = cur_pos + t;
        fed[i][t] = s.anchor;
      }
    }
    if (options.mtp) {
      if (S == 1) {
        ActiveReq& req = active[0];
        SessionSlot& s = sessions[req.sid];
        const int cur_pos = static_cast<int>(s.committed.size());
        for (int t = 1; t < N_SPEC_DRAFT; ++t) {
          float* d_hidden_out = d_mtp_hidden_chain[(t + 1) % 2];
          mtp_draft_at_pos(t == 1 ? s.d_x : d_mtp_hidden_chain[t % 2], fed[0][t - 1], cur_pos + t - 2, d_hidden_out, s.kv1);
          proposal[0][t] = draft_distribution(d_hidden_out, d_mtp_norm_1pw, req.job->sampling);
          fed[0][t] = draw(proposal[0][t], req.rng);
        }
      } else {
        // Batched MTP drafting: 3 rounds reading MTP weights + kDraftVocab lm_head ONCE for all S sessions!
        KvCache* kvs[N_SPEC_DRAFT];
        for (int i = 0; i < S; ++i) kvs[i] = sessions[slot_ids[i]].kv1;
        for (int t = 1; t < N_SPEC_DRAFT; ++t) {
          SlotPtrs<float> h_in{};
          SlotPtrs<float> h_out = d_mtp_chain_b[(t + 1) % 2];
          int mtp_pos[N_SPEC_DRAFT];
          for (int i = 0; i < N_SPEC_DRAFT; ++i) {
            const int src_i = i < S ? i : 0;
            const int tok = fed[src_i][t - 1];
            float* dst = h_mspec_embed.data() + (size_t)i * D_MODEL;
            const uint16_t* src = embed_tokens_bf16.data() + (size_t)tok * D_MODEL;
            for (int d = 0; d < D_MODEL; ++d) dst[d] = bf16_to_fp32(src[d]);
            h_in.p[i] = (t == 1) ? sessions[slot_ids[src_i]].d_x : d_mtp_chain_b[t % 2].p[src_i];
            mtp_pos[i] = pos[src_i][0] + t - 2;
          }
          CUDA_CHECK(cudaSetDevice(1));
          CUDA_CHECK(cudaMemcpyAsync(d_mtp_embed_b_raw, h_mspec_embed.data(), (size_t)N_SPEC_DRAFT * D_MODEL * sizeof(float),
                                     cudaMemcpyHostToDevice, stream_g1));
          launch_mtp_draft_batch(stream_g1, d_mtp, S, h_in, d_mtp_embed_b, d_mtp_concat_b, d_mtp_concat_q8_b, d_mtp_scratch_q8_b,
                                 mspec1.slice(0), kvs, mtp_pos, h_out, mtp_kv_layer());
          cuda_rmsnorm_and_quant_q8K_batch_kernel<<<N_SPEC_DRAFT, 256, 0, stream_g1>>>(h_out, d_mtp_norm_1pw, SlotPtrs<float>{},
                                                                                       mspec1.x_q8.slice(0));
          if (d_lm_head_q8)
            launch_matvec_qw_batch<BLOCKS_PER_COL>(stream_g1, d_lm_head_q8, mspec1.x_q8.slice(0), mslot_logits.slice(0), kDraftVocab, false);
          else
            launch_matvec_qw_batch<BLOCKS_PER_COL>(stream_g1, d_lm_head_qw, mspec1.x_q8.slice(0), mslot_logits.slice(0), kDraftVocab, false);
          const int draft_lim = std::min(kDraftVocab, options.vocab_limit);
          for (int i = 0; i < S; ++i) {
            proposal[i][t] = distribution_from_logits(mslot_logits[i], draft_lim, active[i].job->sampling, nullptr);
            fed[i][t] = draw(proposal[i][t], active[i].rng);
          }
        }
      }
    }
    const auto tp1 = Clock::now();

    run_speculative_multi(S, slot_ids, pos, fed);
    if (prof) {
      CUDA_CHECK(cudaSetDevice(1));
      CUDA_CHECK(cudaStreamSynchronize(stream_g1));
    }
    const auto tp2 = Clock::now();

    // Verify, emit tokens, and commit per session.
    std::vector<size_t> to_remove;
    for (int i = 0; i < S; ++i) {
      ActiveReq& req = active[i];
      SessionSlot& s = sessions[req.sid];
      std::array<int, N_SPEC_DRAFT> real_next{};
      int verified = 0;
      for (int slot = 0; slot < N_SPEC_DRAFT; ++slot) {
        const Distribution target =
            distribution_from_logits(mslot_logits[i * N_SPEC_DRAFT + slot], options.vocab_limit, req.job->sampling, &req.history);
        const bool last = !options.mtp || slot + 1 == N_SPEC_DRAFT;
        const Verdict verdict =
            last ? Verdict{draw(target, req.rng), false} : verify_draft(target, proposal[i][slot + 1], fed[i][slot + 1], req.rng);
        real_next[slot] = verdict.token;
        req.history.output.insert(real_next[slot]);
        if (req.job->sampling.repetition_penalty != 1.0f) req.history.all.insert(real_next[slot]);
        verified = slot;
        if (!verdict.accepted) break;
      }

      int accepted = verified;
      std::optional<EndReason> end;
      for (int t = 0; t <= verified; ++t) {
        ++req.emitted;
        if (req.job->cb && req.job->cb->on_token && req.job->cb->on_token(real_next[t]) == Flow::Stop) {
          accepted = t;
          end = EndReason::SinkStopped;
          break;
        }
        if (req.emitted == req.job->max_new_tokens) {
          accepted = t;
          end = EndReason::MaxTokens;
          break;
        }
      }

      req.local_stats.steps++;
      req.local_stats.drafts_proposed += options.mtp ? (N_SPEC_DRAFT - 1) : 0;
      req.local_stats.drafts_accepted += verified;
      stats.steps++;
      stats.tokens += accepted + 1;
      stats.drafts_accepted += verified;

      const int cur_pos = static_cast<int>(s.committed.size());
      if (accepted < N_SPEC_DRAFT - 1) restore_deltanet_snapshot_slot(req.sid, accepted);
      CUDA_CHECK(cudaSetDevice(1));
      CUDA_CHECK(cudaMemcpyAsync(s.d_x, mspec1.x[i * N_SPEC_DRAFT + accepted], D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, stream_g1));
      for (int t = 1; t <= accepted; ++t) {
        mtp_draft_at_pos(mspec1.x[i * N_SPEC_DRAFT + t - 1], fed[i][t], cur_pos + t - 1, d_mtp_hidden_chain[0], s.kv1);
      }
      for (int t = 0; t <= accepted; ++t) s.committed.push_back(fed[i][t]);
      s.anchor = real_next[accepted];

      if (end) {
        finish_req(req, *end);
        to_remove.push_back(i);
      }
    }
    // Sync GPU 0 / GPU 1 after any DeltaNet snapshot replays before next step.
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaStreamSynchronize(stream_main));
    CUDA_CHECK(cudaSetDevice(1));
    CUDA_CHECK(cudaStreamSynchronize(stream_g1));
    if (prof) {
      const auto tp3 = Clock::now();
      static int pcount = 0;
      if (++pcount <= 10 || pcount % 20 == 0) {
        fprintf(stderr, "[prof S=%d] draft=%.1f ms | forward+lm=%.1f ms | verify+commit=%.1f ms | total=%.1f ms\n", S,
                std::chrono::duration<double, std::milli>(tp1 - tp0).count(),
                std::chrono::duration<double, std::milli>(tp2 - tp1).count(),
                std::chrono::duration<double, std::milli>(tp3 - tp2).count(),
                std::chrono::duration<double, std::milli>(tp3 - tp0).count());
      }
    }

    for (auto it = to_remove.rbegin(); it != to_remove.rend(); ++it) active.erase(active.begin() + *it);
  }
}

ConcurrentOutcome Engine::Impl::run_concurrent(const std::vector<int>& prompt, int max_new_tokens, const SamplingParams& sampling,
                                               const ConcurrentCallbacks& cb) {
  const int n = static_cast<int>(prompt.size());
  if (n < 2 || n > max_prompt_tokens()) {
    throw std::invalid_argument("prompt must hold between 2 and " + std::to_string(max_prompt_tokens()) + " tokens, got " +
                                std::to_string(n));
  }
  for (int id : prompt) {
    if (id < 0 || id >= VOCAB_SIZE) throw std::invalid_argument("token id out of range: " + std::to_string(id));
  }
  if (const auto problem = sampling.validate()) throw std::invalid_argument(*problem);

  PendingJob job;
  job.prompt = &prompt;
  job.max_new_tokens = max_new_tokens;
  job.sampling = sampling;
  job.cb = &cb;
  {
    std::lock_guard<std::mutex> lock(sched_mtx);
    job_queue.push_back(&job);
  }
  sched_cv.notify_one();
  {
    std::unique_lock<std::mutex> lock(job.mtx);
    job.cv.wait(lock, [&] { return job.done; });
  }
  if (job.err) std::rethrow_exception(job.err);
  return job.outcome;
}

// The held state is committed + anchor.
PrefixMatch Engine::Impl::match_prefix(const std::vector<int>& prompt) const {
  PrefixMatch match;
  if (disk) {
    match.disk_tokens = disk->longest_prefix(prompt, static_cast<int>(prompt.size()) - 1);
    if (match.disk_tokens > 0) match.disk_ram = disk->resident(prompt, match.disk_tokens);
  }
  if (!has_anchor) return match;
  match.state_tokens = static_cast<int>(committed.size()) + 1;
  const size_t limit = std::min(committed.size(), prompt.size());
  const size_t common = std::mismatch(committed.begin(), committed.begin() + limit, prompt.begin()).first - committed.begin();
  match.common_tokens = static_cast<int>(common);
  if (common == committed.size() && committed.size() < prompt.size() && prompt[committed.size()] == anchor) {
    match.common_tokens = match.state_tokens;
    match.reusable = true;
  }
  return match;
}

PrepareResult Engine::Impl::prepare(const std::vector<int>& prompt, const PrefillProgress& progress) {
  const int n = static_cast<int>(prompt.size());
  if (n < 2 || n > max_prompt_tokens()) {
    throw std::invalid_argument("prompt must hold between 2 and " + std::to_string(max_prompt_tokens()) + " tokens, got " +
                                std::to_string(n));
  }
  for (int id : prompt) {
    if (id < 0 || id >= VOCAB_SIZE) throw std::invalid_argument("token id out of range: " + std::to_string(id));
  }

  if (num_gpus == 1) stage.prepare_for(n);  // before any KV write of this prompt, the restore's included

  // DeltaNet state cannot be rewound, so any state that is not a prefix of the prompt resets.
  // A longer disk checkpoint replaces the held state.
  const PrefixMatch match = match_prefix(prompt);
  long long restore_ns = 0;
  const bool restored = match.from_disk() && [&] {
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = restore_checkpoint(prompt, match.disk_tokens);
    restore_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
    return ok;
  }();
  if (!restored && (!match.reusable || match.from_disk())) {  // a failed restore has overwritten the held KV
    reset_sequence();
    has_anchor = true;
    anchor = prompt[0];
  }

  PrepareResult result;
  result.reused_tokens = static_cast<int>(committed.size());
  result.restored = restored;
  result.restore_ns = restored ? restore_ns : 0;
  const int total = n - 1 - result.reused_tokens;
  const std::vector<int> stops = disk ? checkpoint_plan(prompt, result.reused_tokens, n - 1, options.disk_checkpoints->boundary_token,
                                                        options.disk_checkpoints->interval)
                                      : std::vector<int>{};
  auto next_stop = stops.begin();

  if (num_gpus == 1) {
    for (int p = static_cast<int>(committed.size()); p < n - 1;) {
      // Batches end at checkpoint positions; batch boundaries do not change the result.
      const int count = std::min({prefiller->max_batch(), n - 1 - p, next_stop == stops.end() ? n : *next_stop - p});
      prefiller->run(stream_main, prompt.data() + p, count, p, p == 0 ? nullptr : d_x, d_x);
      committed.insert(committed.end(), prompt.begin() + p, prompt.begin() + p + count);
      p += count;
      anchor = prompt[p];
      result.prefilled_tokens += count;
      if (next_stop != stops.end() && p == *next_stop) {
        save_checkpoint();
        ++next_stop;
      }
      if (progress && !progress(result.prefilled_tokens, total)) return result;
    }
    result.completed = true;
    return result;
  }

  // 2-GPU pipelined prefill: GPU 0 runs chunk c (layers 0..split-1) while GPU 1 runs chunk c-1 (layers split..63 + MTP KV).
  struct Chunk {
    int p;
    int count;
    bool checkpoint;
  };
  std::vector<Chunk> chunks;
  for (int p = static_cast<int>(committed.size()); p < n - 1;) {
    const int count = std::min({prefiller->max_batch(), n - 1 - p, next_stop == stops.end() ? n : *next_stop - p});
    const bool ckpt = (next_stop != stops.end() && p + count == *next_stop);
    if (ckpt) ++next_stop;
    chunks.push_back({p, count, ckpt});
    p += count;
  }

  bool in_flight = false;
  int prev_idx = -1;
  auto finish_prev = [&](bool gpu0_ahead) -> bool {
    if (!in_flight) return true;
    const Chunk& prev = chunks[prev_idx];
    CUDA_CHECK(cudaSetDevice(1));
    CUDA_CHECK(cudaEventSynchronize(ev_g1_chunk_done[prev_idx % 2]));
    committed.insert(committed.end(), prompt.begin() + prev.p, prompt.begin() + prev.p + prev.count);
    anchor = prompt[prev.p + prev.count];
    result.prefilled_tokens += prev.count;
    in_flight = false;
    if (prev.checkpoint) save_checkpoint();
    if (progress && !progress(result.prefilled_tokens, total)) {
      if (gpu0_ahead) {
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaStreamSynchronize(stream_main));
        CUDA_CHECK(cudaStreamSynchronize(stream_xfer));
        reset_sequence();
      }
      return false;
    }
    return true;
  };

  for (int ci = 0; ci < static_cast<int>(chunks.size()); ++ci) {
    // Checkpoint chunks must flush before GPU 0 advances its DeltaNet state to the next chunk.
    if (in_flight && chunks[prev_idx].checkpoint) {
      if (!finish_prev(false)) return result;
    }
    const Chunk& ch = chunks[ci];
    const int buf = ci % 2;

    // Stage 0 on GPU 0
    CUDA_CHECK(cudaSetDevice(0));
    if (ci > 0) CUDA_CHECK(cudaStreamWaitEvent(stream_main, ev_xfer_src_free));
    prefiller->run_stage(stream_main, prompt.data() + ch.p, ch.count, ch.p, nullptr, nullptr, d_pipe_stage_g0, /*sync=*/false);
    CUDA_CHECK(cudaEventRecord(ev_g0_stage_ready, stream_main));

    // Async GPU 0 -> GPU 1 transfer
    CUDA_CHECK(cudaStreamWaitEvent(stream_xfer, ev_g0_stage_ready));
    if (ci >= 2) CUDA_CHECK(cudaStreamWaitEvent(stream_xfer, ev_g1_chunk_done[buf]));
    CUDA_CHECK(
        cudaMemcpyPeerAsync(d_pipe_in_g1[buf], 1, d_pipe_stage_g0, 0, (size_t)ch.count * D_MODEL * sizeof(float), stream_xfer));
    CUDA_CHECK(cudaEventRecord(ev_xfer_src_free, stream_xfer));
    CUDA_CHECK(cudaEventRecord(ev_xfer_done[buf], stream_xfer));

    // Wait for the previous chunk on GPU 1 while GPU 0 computes this chunk!
    if (in_flight) {
      if (!finish_prev(true)) return result;
    }

    // Stage 1 on GPU 1
    CUDA_CHECK(cudaSetDevice(1));
    CUDA_CHECK(cudaStreamWaitEvent(stream_g1, ev_xfer_done[buf]));
    prefiller_g1->run_stage(stream_g1, prompt.data() + ch.p, ch.count, ch.p, d_pipe_in_g1[buf], ch.p == 0 ? nullptr : d_x, d_x,
                            /*sync=*/false);
    CUDA_CHECK(cudaEventRecord(ev_g1_chunk_done[buf], stream_g1));
    in_flight = true;
    prev_idx = ci;
  }
  if (!finish_prev(false)) return result;
  result.completed = true;
  return result;
}

EndReason Engine::Impl::generate(int max_new_tokens, const SamplingParams& sampling, const TokenSink& sink) {
  if (!has_anchor || committed.empty()) throw std::logic_error("generate() needs a completed prepare()");
  if (const auto problem = sampling.validate()) throw std::invalid_argument(*problem);
  if (sampling.seed) rng.seed(*sampling.seed);

  History history;
  if (sampling.repetition_penalty != 1.0f) {
    history.all.insert(committed.begin(), committed.end());
    history.all.insert(anchor);
  }

  int emitted = 0;
  while (emitted < max_new_tokens) {
    const int cur_pos = static_cast<int>(committed.size());
    if (cur_pos + N_SPEC_DRAFT > kv->max_pos()) return EndReason::ContextFull;
    if (num_gpus == 1) stage.prepare_for(cur_pos + N_SPEC_DRAFT);  // the drafts and the batch write up to here

    // fed[0] is the anchor, fed[i] the MTP draft for the position after fed[i - 1]. Without
    // MTP the trailing slots carry the anchor as filler. They are never verified, and the
    // snapshot restore below discards their model state.
    // fed[i] is drawn from proposal[i], the MTP head's distribution under the same sampling
    // parameters (no penalties: any proposal keeps the output exact, see verify_draft).
    int fed[N_SPEC_DRAFT];
    int pos[N_SPEC_DRAFT];
    std::array<Distribution, N_SPEC_DRAFT> proposal;
    for (int i = 0; i < N_SPEC_DRAFT; ++i) {
      pos[i] = cur_pos + i;
      fed[i] = anchor;
      if (options.mtp && i > 0) {
        float* d_hidden_out = d_mtp_hidden_chain[(i + 1) % 2];
        mtp_draft_at_pos(i == 1 ? d_x : d_mtp_hidden_chain[i % 2], fed[i - 1], cur_pos + i - 2, d_hidden_out);
        proposal[i] = draft_distribution(d_hidden_out, d_mtp_norm_1pw, sampling);
        fed[i] = draw(proposal[i], rng);
      }
    }
    run_speculative_batch(pos, fed);
    compute_slot_logits();

    // Slot s holds the target's distribution for the token after fed[s]. verify_draft
    // keeps fed[s + 1] or replaces it with a token that has the target's exact
    // distribution. Later slots are only used while every earlier draft was kept.
    std::array<int, N_SPEC_DRAFT> real_next{};
    int verified = 0;
    for (int slot = 0; slot < N_SPEC_DRAFT; ++slot) {
      const Distribution target = distribution_from_logits(slot_logits[slot], options.vocab_limit, sampling, &history);
      const bool last = !options.mtp || slot + 1 == N_SPEC_DRAFT;
      const Verdict verdict = last ? Verdict{draw(target, rng), false} : verify_draft(target, proposal[slot + 1], fed[slot + 1], rng);
      real_next[slot] = verdict.token;
      history.output.insert(real_next[slot]);
      if (sampling.repetition_penalty != 1.0f) history.all.insert(real_next[slot]);
      verified = slot;
      if (!verdict.accepted) break;
    }

    // A stop request or the token budget may land inside the step. Then only
    // the tokens up to that point are committed, so model state never runs
    // ahead of what the caller saw.
    int accepted = verified;
    std::optional<EndReason> end;
    for (int i = 0; i <= verified; ++i) {
      ++emitted;
      if (sink(real_next[i]) == Flow::Stop) {
        accepted = i;
        end = EndReason::SinkStopped;
        break;
      }
      if (emitted == max_new_tokens) {
        accepted = i;
        end = EndReason::MaxTokens;
        break;
      }
    }

    stats.steps++;
    stats.tokens += accepted + 1;
    stats.drafts_accepted += verified;

    commit_step(fed, accepted, real_next[accepted]);
    if (end) return *end;
  }
  return EndReason::MaxTokens;
}

// Keeps slots 0..accepted of the batch just run and makes `next_anchor` the anchor.
void Engine::Impl::commit_step(const int fed[N_SPEC_DRAFT], int accepted, int next_anchor) {
  const int cur_pos = static_cast<int>(committed.size());
  if (accepted < N_SPEC_DRAFT - 1) restore_deltanet_snapshot(accepted);
  CUDA_CHECK(cudaSetDevice(head_dev));
  const SpecBuffers& sb = head_spec();
  CUDA_CHECK(cudaMemcpy(d_x, sb.x[accepted], D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice));
  // Drafting filled MTP KV for positions after cur_pos - 1 from MTP's own hidden states.
  // Rewrite the accepted ones from the target model's hidden states.
  for (int i = 1; i <= accepted; ++i) mtp_draft_at_pos(sb.x[i - 1], fed[i], cur_pos + i - 1, d_mtp_hidden_chain[0]);
  for (int i = 0; i <= accepted; ++i) committed.push_back(fed[i]);
  anchor = next_anchor;
}

std::vector<TokenScore> Engine::Impl::score(const std::vector<int>& continuation, const std::vector<std::vector<int>>& probes) {
  if (!has_anchor || committed.empty()) throw std::logic_error("score() needs a completed prepare()");
  if (!probes.empty() && probes.size() != continuation.size())
    throw std::invalid_argument("score(): " + std::to_string(probes.size()) + " probe lists for " + std::to_string(continuation.size()) +
                                " tokens");
  const auto check_id = [&](int t) {
    if (t < 0 || t >= options.vocab_limit)
      throw std::invalid_argument("score(): token id " + std::to_string(t) + " is outside the vocabulary");
  };
  for (int t : continuation) check_id(t);
  for (const auto& list : probes)
    for (int t : list) check_id(t);
  std::vector<TokenScore> out;
  out.reserve(continuation.size());
  std::vector<float> logits(options.vocab_limit);
  const int n = static_cast<int>(continuation.size());
  for (int i = 0; i < n;) {
    const int cur_pos = static_cast<int>(committed.size());
    if (cur_pos + N_SPEC_DRAFT > kv->max_pos()) throw std::length_error("score(): continuation exceeds the context");
    if (num_gpus == 1) stage.prepare_for(cur_pos + N_SPEC_DRAFT);
    // Slot s predicts continuation[i + s]; the true tokens stand in for the drafts.
    const int valid = std::min(N_SPEC_DRAFT, n - i);
    int fed[N_SPEC_DRAFT];
    int pos[N_SPEC_DRAFT];
    for (int s = 0; s < N_SPEC_DRAFT; ++s) {
      pos[s] = cur_pos + s;
      fed[s] = s == 0 ? anchor : s < valid ? continuation[i + s - 1] : anchor;
    }
    run_speculative_batch(pos, fed);
    compute_slot_logits();
    CUDA_CHECK(cudaSetDevice(head_dev));
    CUDA_CHECK(cudaStreamSynchronize(head_stream()));
    for (int s = 0; s < valid; ++s) {
      CUDA_CHECK(cudaMemcpy(logits.data(), slot_logits[s], logits.size() * sizeof(float), cudaMemcpyDeviceToHost));
      int best = 0;
      double max_logit = logits[0];
      for (int v = 1; v < options.vocab_limit; ++v)
        if (logits[v] > max_logit) max_logit = logits[best = v];
      double sum = 0;
      for (float l : logits) sum += std::exp(double(l) - max_logit);
      const double log_norm = max_logit + std::log(sum);
      TokenScore& sc = out.emplace_back();
      sc.logprob = static_cast<float>(double(logits[continuation[i + s]]) - log_norm);
      sc.argmax = best;
      sc.argmax_logprob = static_cast<float>(max_logit - log_norm);
      if (!probes.empty())
        for (int id : probes[i + s]) sc.probe_logprobs.push_back(static_cast<float>(double(logits[id]) - log_norm));
    }
    commit_step(fed, valid - 1, continuation[i + valid - 1]);
    i += valid;
  }
  return out;
}

Engine::Engine(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Engine::~Engine() = default;

std::unique_ptr<Engine> Engine::load(const std::string& repacked_dir, const EngineOptions& options) {
  auto impl = std::make_unique<Impl>();
  impl->options = options;
  int dev_count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&dev_count));
  if (options.gpus == 0) {
    impl->num_gpus = dev_count >= 2 ? 2 : 1;
  } else if (options.gpus == 1 || options.gpus == 2) {
    if (options.gpus > dev_count)
      throw std::runtime_error("requested " + std::to_string(options.gpus) + " GPUs, only " + std::to_string(dev_count) + " available");
    impl->num_gpus = options.gpus;
  } else {
    throw std::invalid_argument("--gpus must be 0 (auto), 1 or 2");
  }
  if (impl->num_gpus == 2) {
    impl->split_layer = 36;  // 27 DeltaNet + 9 FullAttn on GPU0; 21 DeltaNet + 7 FullAttn + lm_head + MTP on GPU1
    impl->dn_split = 27;
    impl->fa_split = 9;
    impl->head_dev = 1;
    impl->max_sessions = options.max_sessions == 0 ? MAX_CONCURRENT_SESSIONS : options.max_sessions;
    if (impl->max_sessions < 1 || impl->max_sessions > MAX_CONCURRENT_SESSIONS)
      throw std::invalid_argument("--max-sessions must be in 1.." + std::to_string(MAX_CONCURRENT_SESSIONS));
    // Enable P2P if supported (no-op if CanAccessPeer == 0)
    int can01 = 0, can10 = 0;
    cudaDeviceCanAccessPeer(&can01, 0, 1);
    cudaDeviceCanAccessPeer(&can10, 1, 0);
    if (can01) {
      cudaSetDevice(0);
      cudaDeviceEnablePeerAccess(1, 0);
    }
    if (can10) {
      cudaSetDevice(1);
      cudaDeviceEnablePeerAccess(0, 0);
    }
    cudaSetDevice(0);
  } else {
    impl->max_sessions = 1;
  }

  impl->load_weights(repacked_dir);
  impl->allocate_state();
  impl->start_workers();

  // Compute effective KV window: 0 auto-sizes to the maximum safe window for free VRAM & max_sessions.
  int effective_kv_window = options.kv_window;
  if (effective_kv_window < 0) throw std::invalid_argument("--kv-window must be >= 0");
  if (effective_kv_window == 0) {
    constexpr size_t kKvPartBytes = (size_t)N_SPEC_DRAFT * KV_PART_SLOTS * ATTN_Q_HEADS * ATTN_PART_STRIDE * sizeof(float);
    constexpr int kXqMaxK = std::max(D_FFN, MTP_FC_IN_DIM);
    auto est_prefill_bytes = [&](int B, bool is_full_ffn, bool has_mtp) -> size_t {
      const size_t emb_b = has_mtp ? (size_t)B * D_MODEL * 2 : 0;
      const size_t cold_b =
          is_full_ffn ? 0
                      : 2 * ((size_t)D_FFN_CPU_SLICE * BLOCKS_PER_COL * sizeof(block_qw) +
                             (size_t)D_MODEL * BLOCKS_CPU_SLICE * sizeof(block_qw));
      const size_t conv_b = (size_t)((B + 63) / 64) * DELTANET_QKV_DIM * (CONV_KERNEL - 1) * sizeof(float);
      const size_t attn_b = (size_t)B * ATTN_Q_HEADS * 2 * sizeof(float) + 2 * (size_t)4096 * sizeof(KvPos);
      return (size_t)B * (D_MODEL * 4 + (kXqMaxK + kXqMaxK / QK_K * 4 + kXqMaxK / 32 * 4) + ATTN_QZ_DIM * 4 + DELTANET_Z_DIM * 4 +
                          D_FFN * 2 + DELTANET_V_HEADS * 8) +
             emb_b + conv_b + cold_b + attn_b;
    };
    const int pf_est_b = std::min(options.prefill_batch, options.max_context);
    auto max_window_on = [&](int dev, int n_kv_layers, size_t pf_bytes, size_t pipe_bytes, size_t headroom) -> int {
      size_t free_b = 0, total_b = 0;
      CUDA_CHECK(cudaSetDevice(dev));
      CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
      const size_t reserve = pf_bytes + pipe_bytes + (size_t)impl->max_sessions * kKvPartBytes + headroom;
      if (free_b <= reserve) return 2 * N_SPEC_DRAFT;
      const size_t bytes_per_pos = (size_t)impl->max_sessions * n_kv_layers * sizeof(KvPos);
      const size_t raw_slots = (free_b - reserve) / bytes_per_pos;
      if (raw_slots >= (size_t)options.max_context) return options.max_context;
      int w = raw_slots > (size_t)N_SPEC_DRAFT ? static_cast<int>(raw_slots - N_SPEC_DRAFT) : 2 * N_SPEC_DRAFT;
      if (w >= 1024) w = (w / 1024) * 1024;
      return std::clamp(w, 2 * N_SPEC_DRAFT, options.max_context);
    };
    if (impl->num_gpus == 1) {
      const size_t pf0 = est_prefill_bytes(pf_est_b, false, true);
      effective_kv_window = max_window_on(0, KV_LAYERS, pf0, 0, 256ull << 20);
    } else {
      const size_t pf0 = est_prefill_bytes(pf_est_b, true, false);
      const size_t pf1 = est_prefill_bytes(pf_est_b, true, true);
      const size_t pipe0 = (size_t)pf_est_b * D_MODEL * sizeof(float);
      const size_t pipe1 = 2 * (size_t)pf_est_b * D_MODEL * sizeof(float);
      const int w0 = max_window_on(0, impl->fa_split, pf0, pipe0, 512ull << 20);
      const int w1 = max_window_on(1, KV_LAYERS - impl->fa_split, pf1, pipe1, 512ull << 20);
      effective_kv_window = std::min(w0, w1);
    }
    fprintf(stderr, "[engine] auto-sized --kv-window to %d positions/session (%d sessions, max-context %d)\n", effective_kv_window,
            impl->max_sessions, options.max_context);
  }

  Engine::Impl* raw = impl.get();
  if (impl->num_gpus == 1) {
    KvConfig kv_config;
    kv_config.max_pos = options.max_context;
    kv_config.window = effective_kv_window;
    kv_config.sparse_budget = options.kv_sparse_budget;
    kv_config.device = 0;
    kv_config.n_layers = KV_LAYERS;
    impl->kv = std::make_unique<KvCache>(kv_config, [raw](const CpuAttnJob& job) { raw->run_cpu_attention(job); });
    impl->stage.attach(impl->kv.get(), options.stream_cache);
    PrefillModel pm{impl->d_deltanet_layers.data(),
                    impl->d_fullattn_layers.data(),
                    impl->d_ffn_layers.data(),
                    impl->d_mtp,
                    impl->ram_cpu_neurons,
                    impl->ram_cold_down,
                    impl->embed_tokens_bf16.data(),
                    impl->deltanet.state,
                    impl->deltanet.hist};
    impl->prefiller = std::make_unique<Prefiller>(pm, *impl->kv, std::min(options.prefill_batch, impl->kv->window()));
  } else {
    KvConfig kv0_cfg;
    kv0_cfg.max_pos = options.max_context;
    kv0_cfg.window = effective_kv_window;
    kv0_cfg.sparse_budget = options.kv_sparse_budget;
    kv0_cfg.device = 0;
    kv0_cfg.n_layers = impl->fa_split;
    kv0_cfg.lazy_host = (impl->max_sessions > 1);
    impl->kv = std::make_unique<KvCache>(kv0_cfg, [raw](const CpuAttnJob& job) { raw->run_cpu_attention(job); });

    KvConfig kv1_cfg = kv0_cfg;
    kv1_cfg.device = 1;
    kv1_cfg.n_layers = KV_LAYERS - impl->fa_split;
    impl->kv_g1 = std::make_unique<KvCache>(kv1_cfg, [raw](const CpuAttnJob& job) { raw->run_cpu_attention(job); });

    // Set up multi-session slots when max_sessions > 1.
    impl->sessions.resize(impl->max_sessions);
    impl->sessions[0].kv0 = impl->kv.get();
    impl->sessions[0].kv1 = impl->kv_g1.get();
    impl->sessions[0].dn0 = &impl->deltanet;
    impl->sessions[0].dn1 = &impl->deltanet_g1;
    impl->sessions[0].d_x = impl->d_x;
    for (int s = 1; s < impl->max_sessions; ++s) {
      impl->extra_kv0.push_back(std::make_unique<KvCache>(kv0_cfg, [raw](const CpuAttnJob& job) { raw->run_cpu_attention(job); }));
      impl->extra_kv1.push_back(std::make_unique<KvCache>(kv1_cfg, [raw](const CpuAttnJob& job) { raw->run_cpu_attention(job); }));
      impl->sessions[s].kv0 = impl->extra_kv0.back().get();
      impl->sessions[s].kv1 = impl->extra_kv1.back().get();
      impl->sessions[s].dn0 = &impl->extra_dn0[s - 1];
      impl->sessions[s].dn1 = &impl->extra_dn1[s - 1];
      impl->sessions[s].d_x = impl->extra_d_x[s - 1];
    }

    const int pf_batch = std::min(options.prefill_batch, impl->kv->window());
    PrefillModel pm0{impl->d_deltanet_layers.data(),
                     impl->d_fullattn_layers.data(),
                     nullptr,
                     nullptr,
                     nullptr,
                     nullptr,
                     impl->embed_tokens_bf16.data(),
                     impl->deltanet.state,
                     impl->deltanet.hist,
                     impl->d_full_ffn_layers.data(),
                     impl->d_hp_qkv.data(),
                     impl->d_hp_v.data(),
                     impl->d_hp_down.data(),
                     /*device=*/0,
                     /*layer_lo=*/0,
                     /*layer_hi=*/impl->split_layer,
                     /*has_mtp=*/false,
                     /*mtp_kv_layer=*/0};
    impl->prefiller = std::make_unique<Prefiller>(pm0, *impl->kv, pf_batch);

    PrefillModel pm1{impl->d_deltanet_layers.data(),
                     impl->d_fullattn_layers.data(),
                     nullptr,
                     impl->d_mtp,
                     nullptr,
                     nullptr,
                     impl->embed_tokens_bf16.data(),
                     impl->deltanet_g1.state,
                     impl->deltanet_g1.hist,
                     impl->d_full_ffn_layers.data(),
                     impl->d_hp_qkv.data(),
                     impl->d_hp_v.data(),
                     impl->d_hp_down.data(),
                     /*device=*/1,
                     /*layer_lo=*/impl->split_layer,
                     /*layer_hi=*/N_LAYERS,
                     /*has_mtp=*/true,
                     /*mtp_kv_layer=*/impl->mtp_kv_layer()};
    impl->prefiller_g1 = std::make_unique<Prefiller>(pm1, *impl->kv_g1, pf_batch);

    // Inter-GPU prefill pipeline staging buffers
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaMalloc(&impl->d_pipe_stage_g0, (size_t)pf_batch * D_MODEL * sizeof(float)));
    CUDA_CHECK(cudaSetDevice(1));
    for (int i = 0; i < 2; ++i) CUDA_CHECK(cudaMalloc(&impl->d_pipe_in_g1[i], (size_t)pf_batch * D_MODEL * sizeof(float)));
  }

  if (const auto& dc = options.disk_checkpoints) {
    impl->disk = std::make_unique<DiskCheckpoints>(dc->dir, dc->max_bytes,
                                                   CheckpointLayout{KV_LAYERS, sizeof(KvPos), kCheckpointRecurrentBytes}, dc->ram_bytes);
    fprintf(stderr, "[engine] disk KV checkpoints: %s, %zu checkpoints, %.1f of %.1f GiB on disk, RAM tier %.1f GiB\n", dc->dir.c_str(),
            impl->disk->checkpoints(), impl->disk->bytes() / 1073741824.0, dc->max_bytes / 1073741824.0, dc->ram_bytes / 1073741824.0);
  }
  if (impl->num_gpus == 1) {
    size_t free_b = 0, total_b = 0;
    cudaSetDevice(0);
    cudaMemGetInfo(&free_b, &total_b);
    fprintf(stderr,
            "[engine] KV cache: window %d of %d positions, VRAM %.0f MiB, pinned host %.2f GiB; prefill batch %d, VRAM %.0f MiB; VRAM free "
            "%.0f MiB\n",
            impl->kv->window(), impl->kv->max_pos(), impl->kv->device_bytes() / 1048576.0, impl->kv->host_bytes() / 1073741824.0,
            impl->prefiller->max_batch(), impl->prefiller->device_bytes() / 1048576.0, free_b / 1048576.0);
  } else {
    size_t free0 = 0, tot0 = 0, free1 = 0, tot1 = 0;
    cudaSetDevice(0);
    cudaMemGetInfo(&free0, &tot0);
    cudaSetDevice(1);
    cudaMemGetInfo(&free1, &tot1);
    cudaSetDevice(0);
    fprintf(stderr,
            "[engine] 2-GPU PP (split %d/%d, 100%% VRAM FFN, %d sessions): KV window %d of %d (%s host %.2f GiB/sess); prefill batch %d; "
            "VRAM free GPU0 %.0f MiB, GPU1 %.0f MiB\n",
            impl->split_layer, N_LAYERS - impl->split_layer, impl->max_sessions, impl->kv->window(), impl->kv->max_pos(),
            impl->max_sessions > 1 ? "lazy" : "pinned", (impl->kv->host_bytes() + impl->kv_g1->host_bytes()) / 1073741824.0,
            impl->prefiller->max_batch(), free0 / 1048576.0, free1 / 1048576.0);
  }
  impl->reset_sequence();
  if (impl->num_gpus == 2 && impl->max_sessions > 1) {
    for (int s = 1; s < impl->max_sessions; ++s) impl->reset_slot(s);
    impl->sched_thread = std::thread([raw] { raw->scheduler_loop(); });
  }
  return std::unique_ptr<Engine>(new Engine(std::move(impl)));
}

int Engine::max_prompt_tokens() const {
  return impl_->max_prompt_tokens();
}
DecodeStats Engine::decode_stats() const {
  return impl_->decode_stats();
}
PrefixMatch Engine::match_prefix(const std::vector<int>& prompt) const {
  return impl_->match_prefix(prompt);
}
PrepareResult Engine::prepare(const std::vector<int>& prompt, const PrefillProgress& progress) {
  return impl_->prepare(prompt, progress);
}
EndReason Engine::generate(int max_new_tokens, const SamplingParams& sampling, const TokenSink& sink) {
  return impl_->generate(max_new_tokens, sampling, sink);
}
bool Engine::supports_concurrent() const {
  return impl_->num_gpus == 2 && impl_->max_sessions > 1;
}
ConcurrentOutcome Engine::run_concurrent(const std::vector<int>& prompt, int max_new_tokens, const SamplingParams& sampling,
                                         const ConcurrentCallbacks& cb) {
  return impl_->run_concurrent(prompt, max_new_tokens, sampling, cb);
}
std::vector<TokenScore> Engine::score(const std::vector<int>& continuation, const std::vector<std::vector<int>>& probes) {
  return impl_->score(continuation, probes);
}
ImatrixData Engine::collect_imatrix(const std::vector<std::vector<int>>& chunks) {
  ImatrixData out;
  out.allocate();
  auto alloc_stage = [](int dev, int lo, int hi, const float* d_fn_w) {
    ImatrixDevice im{};
    im.layer_lo = lo;
    const size_t nl = static_cast<size_t>(hi - lo);
    CUDA_CHECK(cudaSetDevice(dev));
    CUDA_CHECK(cudaMalloc(&im.in_norm, nl * D_MODEL * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&im.attn_out, nl * DELTANET_Z_DIM * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&im.post_norm, nl * D_MODEL * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&im.mlp_mid, nl * D_FFN * sizeof(double)));
    CUDA_CHECK(cudaMemset(im.in_norm, 0, nl * D_MODEL * sizeof(double)));
    CUDA_CHECK(cudaMemset(im.attn_out, 0, nl * DELTANET_Z_DIM * sizeof(double)));
    CUDA_CHECK(cudaMemset(im.post_norm, 0, nl * D_MODEL * sizeof(double)));
    CUDA_CHECK(cudaMemset(im.mlp_mid, 0, nl * D_FFN * sizeof(double)));
    if (d_fn_w) {
      CUDA_CHECK(cudaMalloc(&im.final_norm, D_MODEL * sizeof(double)));
      CUDA_CHECK(cudaMemset(im.final_norm, 0, D_MODEL * sizeof(double)));
      im.d_final_norm_w = d_fn_w;
    }
    return im;
  };
  auto free_stage = [](int dev, ImatrixDevice& im) {
    CUDA_CHECK(cudaSetDevice(dev));
    cudaFree(im.in_norm);
    cudaFree(im.attn_out);
    cudaFree(im.post_norm);
    cudaFree(im.mlp_mid);
    if (im.final_norm) cudaFree(im.final_norm);
  };
  auto copy_stage = [&](int dev, const ImatrixDevice& im, int lo, int hi) {
    const size_t nl = static_cast<size_t>(hi - lo);
    CUDA_CHECK(cudaSetDevice(dev));
    CUDA_CHECK(cudaMemcpy(out.in_norm.data() + (size_t)lo * D_MODEL, im.in_norm, nl * D_MODEL * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(
        cudaMemcpy(out.attn_out.data() + (size_t)lo * DELTANET_Z_DIM, im.attn_out, nl * DELTANET_Z_DIM * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(
        cudaMemcpy(out.post_norm.data() + (size_t)lo * D_MODEL, im.post_norm, nl * D_MODEL * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out.mlp_mid.data() + (size_t)lo * D_FFN, im.mlp_mid, nl * D_FFN * sizeof(double), cudaMemcpyDeviceToHost));
    if (im.final_norm) {
      CUDA_CHECK(cudaMemcpy(out.final_norm.data(), im.final_norm, D_MODEL * sizeof(double), cudaMemcpyDeviceToHost));
    }
  };

  ImatrixDevice im0{}, im1{};
  if (impl_->num_gpus == 2) {
    im0 = alloc_stage(0, 0, impl_->split_layer, nullptr);
    im1 = alloc_stage(1, impl_->split_layer, N_LAYERS, impl_->d_final_norm_1pw);
    impl_->prefiller->set_imatrix(&im0);
    impl_->prefiller_g1->set_imatrix(&im1);
  } else {
    im0 = alloc_stage(0, 0, N_LAYERS, impl_->d_final_norm_1pw);
    impl_->prefiller->set_imatrix(&im0);
  }

  for (size_t ci = 0; ci < chunks.size(); ++ci) {
    if (chunks[ci].size() < 2) continue;
    impl_->reset_sequence();
    impl_->prepare(chunks[ci], nullptr);
    out.n_tokens += static_cast<uint64_t>(chunks[ci].size() - 1);
    if ((ci + 1) % 16 == 0 || ci + 1 == chunks.size()) {
      std::fprintf(stderr, "[imatrix] chunk %zu/%zu (%llu tokens)\n", ci + 1, chunks.size(),
                   static_cast<unsigned long long>(out.n_tokens));
    }
  }

  impl_->prefiller->set_imatrix(nullptr);
  if (impl_->num_gpus == 2) {
    impl_->prefiller_g1->set_imatrix(nullptr);
    copy_stage(0, im0, 0, impl_->split_layer);
    copy_stage(1, im1, impl_->split_layer, N_LAYERS);
    free_stage(0, im0);
    free_stage(1, im1);
  } else {
    copy_stage(0, im0, 0, N_LAYERS);
    free_stage(0, im0);
  }
  return out;
}
const EngineStats& Engine::stats() const {
  return impl_->stats;
}
EngineRuntimeInfo Engine::runtime_info() const {
  EngineRuntimeInfo info;
  info.gpus = impl_->num_gpus;
  info.max_sessions = impl_->max_sessions;
  info.max_context = impl_->kv->max_pos();
  info.kv_window = impl_->kv->window();
  info.kv_sparse_budget = impl_->kv->sparse_budget();
  info.prefill_batch = impl_->prefiller->max_batch();
  info.vocab_size = impl_->options.vocab_limit;
  info.mtp = impl_->options.mtp;
  info.disk_checkpoints = (impl_->disk != nullptr);
  return info;
}

}  // namespace qwen38
