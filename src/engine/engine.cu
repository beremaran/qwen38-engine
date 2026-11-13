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
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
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
  std::mt19937_64 rng{std::random_device{}()};
  float* d_topk_vals = nullptr;
  float* d_topk_cand_vals = nullptr;  // [kTopkSlices][k]
  int* d_topk_cand_ids = nullptr;
  int* d_topk_ids = nullptr;
  int* d_penalty_ids = nullptr;

  // Host weights
  NeuronPacket* ram_cpu_neurons = nullptr;
  block_q4_K* ram_cold_down = nullptr;  // prefill's copy of the cold down_proj, quantized along K
  std::vector<uint16_t> embed_tokens_bf16;

  // Device weights
  std::vector<GPUDeltaNetWeights*> d_deltanet_layers = std::vector<GPUDeltaNetWeights*>(N_LAYERS, nullptr);
  std::vector<GPUFullAttnWeights*> d_fullattn_layers = std::vector<GPUFullAttnWeights*>(N_LAYERS, nullptr);
  std::vector<GPUFFNWeights*> d_ffn_layers = std::vector<GPUFFNWeights*>(N_LAYERS, nullptr);
  block_q4_K* d_lm_head_qw = nullptr;
  float* d_final_norm_1pw = nullptr;
  float* d_mtp_norm_1pw = nullptr;
  MTPHeadWeights* d_mtp = nullptr;

  // Main-model scratch and recurrent state
  float *d_x, *d_x_norm, *d_gate_vals;
  DeltaNetState deltanet{};
  float* d_logits;
  SlotPtrs<float> slot_logits;  // [N_SPEC_DRAFT][VOCAB_SIZE]: the batch's slots after one LM-head pass
  std::unique_ptr<KvCache> kv;
  std::unique_ptr<Prefiller> prefiller;
  std::unique_ptr<DiskCheckpoints> disk;  // null when disk checkpoints are off
  int* d_best_id;
  block_q8_K* d_x_q8;
  block_q8_K* d_spec_x_q8;  // [N_SPEC_DRAFT][BLOCKS_PER_COL], behind spec.x_q8

  SpecBuffers spec{};
  float* d_cpu_partials_spec;
  float* d_stream_partials;  // [kColdStreamGroups][N_SPEC_DRAFT][D_MODEL]

  // MTP head scratch
  float *d_mtp_concat, *d_mtp_cur, *d_mtp_cur_norm, *d_mtp_qz, *d_mtp_kv, *d_mtp_attn_out, *d_mtp_mid;
  float* d_mtp_hidden_chain[2];  // ping-pong: draft i reads chain[i % 2] and writes chain[(i + 1) % 2]
  float* d_mtp_embed_in;
  block_q8_K *d_mtp_concat_q8, *d_mtp_scratch_q8_5120, *d_mtp_cur_q8, *d_mtp_attn_q8, *d_mtp_mid_q8;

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

  ~Impl();
  void load_weights(const std::string& dir);
  void allocate_state();
  void start_workers();
  void reset_sequence();
  std::vector<char*> kv_layer_bases();
  void save_checkpoint();
  bool restore_checkpoint(const std::vector<int>& prompt, int c);

  void embed_to_device(int token_id, float* d_target);
  void compute_draft_logits(float* d_hidden, const float* d_norm_w);
  void compute_slot_logits();
  int argmax_logits(const float* d_l, int limit);
  struct History;
  Distribution draft_distribution(float* d_hidden, const float* d_norm_w, const SamplingParams& params);
  Distribution distribution_from_logits(float* d_l, int limit, const SamplingParams& params, const History* history);
  void mtp_draft_at_pos(const float* d_hidden_prev, int next_token_id, int mtp_pos, float* d_hidden_out);
  void run_speculative_batch(const int pos[N_SPEC_DRAFT], const int tok_ids[N_SPEC_DRAFT]);
  void restore_deltanet_snapshot(int slot);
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
  if (ctrl) {
    ctrl->shutdown_flag.store(1, std::memory_order_relaxed);
    ctrl->cpu_start_layer.store(global_step + 100, std::memory_order_release);
    for (auto& th : workers) th.join();
  }
  prefiller.reset();
  kv.reset();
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
    // Page-locked and mapped: prefill copies the up rows to VRAM, and decode's streamed cold
    // neurons are read in place by the GPU. Needs a GPU that can use the host pointer directly.
    int direct = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&direct, cudaDevAttrCanUseHostPointerForRegisteredMem, 0));
    if (!direct) throw std::runtime_error("the GPU cannot read registered host memory through its host pointer");
    CUDA_CHECK(cudaHostRegister(ram_cpu_neurons, total_bytes, cudaHostRegisterMapped));
  }
  {
    const std::string path = dir + "/qwen38_cold_down.bin";
    const size_t count = (size_t)N_LAYERS * D_MODEL * BLOCKS_CPU_SLICE;
    FilePtr f = open_file(path, count * sizeof(block_q4_K));
    ram_cold_down = (block_q4_K*)aligned_alloc(2 * 1024 * 1024, count * sizeof(block_q4_K));
    if (!ram_cold_down) throw std::runtime_error("cannot allocate the cold down_proj memory");
    madvise(ram_cold_down, count * sizeof(block_q4_K), MADV_HUGEPAGE);
    read_exact(f.get(), ram_cold_down, sizeof(block_q4_K), count, path);
    CUDA_CHECK(cudaHostRegister(ram_cold_down, count * sizeof(block_q4_K), cudaHostRegisterDefault));  // prefill copies it per layer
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

  {
    const std::string path = dir + "/qwen38_lm_head.bin";
    FilePtr f = open_file(path, (size_t)VOCAB_SIZE * BLOCKS_PER_COL * sizeof(block_q4_K));
    std::vector<block_q4_K> lm_head((size_t)VOCAB_SIZE * BLOCKS_PER_COL);
    read_exact(f.get(), lm_head.data(), sizeof(block_q4_K), lm_head.size(), path);
    CUDA_CHECK(cudaMalloc(&d_lm_head_qw, lm_head.size() * sizeof(block_q4_K)));
    CUDA_CHECK(cudaMemcpy(d_lm_head_qw, lm_head.data(), lm_head.size() * sizeof(block_q4_K), cudaMemcpyHostToDevice));
  }
  {
    const std::string path = dir + "/qwen38_embed_tokens.bin";
    FilePtr f = open_file(path, (size_t)VOCAB_SIZE * D_MODEL * sizeof(uint16_t));
    embed_tokens_bf16.resize((size_t)VOCAB_SIZE * D_MODEL);
    read_exact(f.get(), embed_tokens_bf16.data(), sizeof(uint16_t), embed_tokens_bf16.size(), path);
    // Mapped: prefill's embedding kernel gathers rows straight from it.
    CUDA_CHECK(cudaHostRegister(embed_tokens_bf16.data(), embed_tokens_bf16.size() * sizeof(uint16_t), cudaHostRegisterMapped));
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
  fprintf(stderr, "[engine 3/3] lm_head + embeddings + MTP head: %.2f s\n", std::chrono::duration<double>(t_head1 - t_load1).count());
}

void Engine::Impl::allocate_state() {
  CUDA_CHECK(cudaMalloc(&d_x, D_MODEL * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_gate_vals, N_SPEC_DRAFT * D_FFN_CPU_SLICE * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_x_norm, D_MODEL * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&deltanet.state, kDeltaNetStateFloats * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&deltanet.hist, kDeltaNetHistFloats * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&deltanet.state_prev, kDeltaNetStateFloats * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&deltanet.log, DELTANET_LAYERS * sizeof(DeltaNetStepLog)));
  for (int t = 0; t < N_SPEC_DRAFT - 1; ++t) {
    CUDA_CHECK(cudaMalloc(&deltanet.hist_snap[t], kDeltaNetHistFloats * sizeof(float)));
  }
  CUDA_CHECK(cudaMalloc(&d_logits, VOCAB_SIZE * sizeof(float)));
  for (int t = 0; t < N_SPEC_DRAFT; ++t) CUDA_CHECK(cudaMalloc(&slot_logits.p[t], VOCAB_SIZE * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_best_id, sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_x_q8, BLOCKS_PER_COL * sizeof(block_q8_K)));
  // The slots' x_q8 are contiguous, so one copy takes them all to the CPU cores.
  CUDA_CHECK(cudaMalloc(&d_spec_x_q8, N_SPEC_DRAFT * BLOCKS_PER_COL * sizeof(block_q8_K)));
  for (int t = 0; t < N_SPEC_DRAFT; ++t) spec.x_q8.p[t] = d_spec_x_q8 + t * BLOCKS_PER_COL;
  static_assert(sizeof(PinnedDmaData::x_q8) == N_SPEC_DRAFT * BLOCKS_PER_COL * sizeof(block_q8_K), "same layout as dma->x_q8");

  for (int t = 0; t < N_SPEC_DRAFT; ++t) {
    CUDA_CHECK(cudaMalloc(&spec.x.p[t], D_MODEL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&spec.x_norm.p[t], D_MODEL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&spec.qkv.p[t], ATTN_QZ_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&spec.z.p[t], DELTANET_Z_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&spec.attn_out.p[t], ATTN_Q_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&spec.attn_q8.p[t], BLOCKS_ATTN_OUT * sizeof(block_q8_K)));
    CUDA_CHECK(cudaMalloc(&spec.mid.p[t], D_FFN_GPU_SLICE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&spec.mid_q8.p[t], BLOCKS_GPU_SLICE * sizeof(block_q8_K)));
  }
  CUDA_CHECK(cudaMalloc(&d_cpu_partials_spec, 8 * N_SPEC_DRAFT * D_MODEL * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_stream_partials, (size_t)kColdStreamGroups * N_SPEC_DRAFT * D_MODEL * sizeof(float)));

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
  // The main stream's blocks go first, so the hot FFN is not queued behind the streamed neurons.
  int prio_low = 0, prio_high = 0;
  CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&prio_low, &prio_high));
  CUDA_CHECK(cudaStreamCreateWithPriority(&stream_main, cudaStreamDefault, prio_high));
  CUDA_CHECK(cudaStreamCreateWithPriority(&stream_cold, cudaStreamNonBlocking, prio_low));
  CUDA_CHECK(cudaEventCreateWithFlags(&ev_stream_done, cudaEventDisableTiming));
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream_copy, cudaStreamNonBlocking));
  CUDA_CHECK(cudaEventCreateWithFlags(&ev_partials_on_gpu, cudaEventDisableTiming));
  CUDA_CHECK(cudaEventCreateWithFlags(&ev_x_on_host, cudaEventDisableTiming));
  CUDA_CHECK(cudaEventCreateWithFlags(&ev_gate_on_host, cudaEventDisableTiming));
  stage.init(ram_cpu_neurons);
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
  CUDA_CHECK(cudaMemsetAsync(deltanet.state, 0, kDeltaNetStateFloats * sizeof(float), stream_main));
  CUDA_CHECK(cudaMemsetAsync(deltanet.hist, 0, kDeltaNetHistFloats * sizeof(float), stream_main));
  CUDA_CHECK(cudaStreamSynchronize(stream_main));
}

std::vector<char*> Engine::Impl::kv_layer_bases() {
  std::vector<char*> bases(KV_LAYERS);
  for (int l = 0; l < KV_LAYERS; ++l) bases[l] = reinterpret_cast<char*>(kv->host_layer(l));
  return bases;
}

// The recurrent part of a checkpoint, in this order: DeltaNet state, conv history, d_x.
constexpr size_t kCheckpointRecurrentBytes = (kDeltaNetStateFloats + kDeltaNetHistFloats + D_MODEL) * sizeof(float);

// Stores the committed tokens as a disk checkpoint. The KV of every committed position is in the host store.
void Engine::Impl::save_checkpoint() {
  std::vector<char> recurrent(kCheckpointRecurrentBytes);
  char* at = recurrent.data();
  CUDA_CHECK(cudaStreamSynchronize(stream_main));  // the host store copies are queued on this stream
  CUDA_CHECK(cudaMemcpy(at, deltanet.state, kDeltaNetStateFloats * sizeof(float), cudaMemcpyDeviceToHost));
  at += kDeltaNetStateFloats * sizeof(float);
  CUDA_CHECK(cudaMemcpy(at, deltanet.hist, kDeltaNetHistFloats * sizeof(float), cudaMemcpyDeviceToHost));
  at += kDeltaNetHistFloats * sizeof(float);
  CUDA_CHECK(cudaMemcpy(at, d_x, D_MODEL * sizeof(float), cudaMemcpyDeviceToHost));
  const auto bases = kv_layer_bases();
  disk->save(committed, static_cast<int>(committed.size()), bases.data(), std::move(recurrent));
}

// Puts the model in the state of prompt[0..c) committed, prompt[c] pending. False when the
// checkpoint could not be read; the host KV store is then overwritten and the caller resets.
bool Engine::Impl::restore_checkpoint(const std::vector<int>& prompt, int c) {
  std::vector<char> recurrent;
  const auto bases = kv_layer_bases();
  CUDA_CHECK(cudaStreamSynchronize(stream_main));
  if (!disk->load(prompt, c, bases.data(), recurrent)) return false;
  const char* at = recurrent.data();
  CUDA_CHECK(cudaMemcpy(deltanet.state, at, kDeltaNetStateFloats * sizeof(float), cudaMemcpyHostToDevice));
  at += kDeltaNetStateFloats * sizeof(float);
  CUDA_CHECK(cudaMemcpy(deltanet.hist, at, kDeltaNetHistFloats * sizeof(float), cudaMemcpyHostToDevice));
  at += kDeltaNetHistFloats * sizeof(float);
  CUDA_CHECK(cudaMemcpy(d_x, at, D_MODEL * sizeof(float), cudaMemcpyHostToDevice));
  kv->restored(stream_main, c);
  committed.assign(prompt.begin(), prompt.begin() + c);
  has_anchor = true;
  anchor = prompt[c];
  return true;
}

void Engine::Impl::embed_to_device(int token_id, float* d_target) {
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
  cuda_rmsnorm_and_quant_q8K_kernel<<<1, 256, 0, stream_main>>>(d_hidden, d_norm_w, d_x_norm, d_x_q8);
  cuda_matvec_qw_kernel<BLOCKS_PER_COL><<<kDraftVocab / 8, 256, 0, stream_main>>>(d_lm_head_qw, d_x_q8, d_logits, kDraftVocab, false);
}

// Logits of every slot of the batch just run, reading the LM head once. Each slot's values are
// the same as compute_logits gives (the batched dot sums each token the same way).
void Engine::Impl::compute_slot_logits() {
  cuda_rmsnorm_and_quant_q8K_batch_kernel<<<N_SPEC_DRAFT, 256, 0, stream_main>>>(spec.x, d_final_norm_1pw, SlotPtrs<float>{}, spec.x_q8);
  launch_matvec_qw_batch<BLOCKS_PER_COL>(stream_main, d_lm_head_qw, spec.x_q8, slot_logits, VOCAB_SIZE);
}

int Engine::Impl::argmax_logits(const float* d_l, int limit) {
  cuda_argmax_kernel<<<1, 256, 0, stream_main>>>(d_l, limit, d_best_id);
  int best_id = 0;
  CUDA_CHECK(cudaMemcpyAsync(&best_id, d_best_id, sizeof(int), cudaMemcpyDeviceToHost, stream_main));
  CUDA_CHECK(cudaStreamSynchronize(stream_main));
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
  auto penalize = [&](const std::unordered_set<int>& ids, int mode, float amount) {
    if (ids.empty()) return;
    const std::vector<int> flat(ids.begin(), ids.end());
    CUDA_CHECK(cudaMemcpyAsync(d_penalty_ids, flat.data(), flat.size() * sizeof(int), cudaMemcpyHostToDevice, stream_main));
    const int n = static_cast<int>(flat.size());
    cuda_penalty_kernel<<<(n + 255) / 256, 256, 0, stream_main>>>(d_l, d_penalty_ids, n, mode, amount);
    CUDA_CHECK(cudaStreamSynchronize(stream_main));  // `flat` dies at the end of this lambda
  };
  if (history && params.repetition_penalty != 1.0f) penalize(history->all, 0, params.repetition_penalty);
  if (history && params.presence_penalty != 0.0f) penalize(history->output, 1, params.presence_penalty);

  if (params.greedy()) return {{argmax_logits(d_l, limit), 1.0}};

  const int k = params.candidate_count();
  cuda_topk_slices_kernel<<<kTopkSlices, 256, 0, stream_main>>>(d_l, limit, k, d_topk_cand_vals, d_topk_cand_ids);
  cuda_topk_merge_kernel<<<1, 256, 0, stream_main>>>(d_topk_cand_vals, d_topk_cand_ids, k, d_topk_vals, d_topk_ids);
  std::vector<float> vals(k);
  std::vector<int> ids(k);
  CUDA_CHECK(cudaMemcpyAsync(vals.data(), d_topk_vals, k * sizeof(float), cudaMemcpyDeviceToHost, stream_main));
  CUDA_CHECK(cudaMemcpyAsync(ids.data(), d_topk_ids, k * sizeof(int), cudaMemcpyDeviceToHost, stream_main));
  CUDA_CHECK(cudaStreamSynchronize(stream_main));
  std::vector<Candidate> candidates(k);
  for (int i = 0; i < k; ++i) candidates[i] = {ids[i], vals[i]};
  return warp(candidates, params);
}

void Engine::Impl::mtp_draft_at_pos(const float* d_hidden_prev, int next_token_id, int mtp_pos, float* d_hidden_out) {
  embed_to_device(next_token_id, d_mtp_embed_in);
  launch_mtp_draft_step(stream_main, d_mtp, d_hidden_prev, d_mtp_embed_in, d_mtp_concat, d_mtp_concat_q8, d_mtp_scratch_q8_5120, d_mtp_cur,
                        d_mtp_cur_norm, d_mtp_cur_q8, d_mtp_qz, d_mtp_kv, d_mtp_attn_out, d_mtp_attn_q8, d_mtp_mid, d_mtp_mid_q8, *kv,
                        mtp_pos, d_hidden_out);
  CUDA_CHECK(cudaStreamSynchronize(stream_main));  // the next embed_to_device overwrites d_mtp_embed_in
}

// Every weight matrix in VRAM (DeltaNet, FullAttn, Gate, Hot-FFN) and DDR5
// (Cold-FFN) is read once per layer for all N_SPEC_DRAFT candidate tokens.
void Engine::Impl::run_speculative_batch(const int pos[N_SPEC_DRAFT], const int tok_ids[N_SPEC_DRAFT]) {
  for (int t = 0; t < N_SPEC_DRAFT; ++t) embed_to_device(tok_ids[t], spec.x[t]);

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
  launch_deltanet_replay(stream_main, deltanet, slot);
  CUDA_CHECK(
      cudaMemcpyAsync(deltanet.hist, deltanet.hist_snap[slot], kDeltaNetHistFloats * sizeof(float), cudaMemcpyDeviceToDevice, stream_main));
  CUDA_CHECK(cudaStreamSynchronize(stream_main));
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

  stage.prepare_for(n);  // before any KV write of this prompt, the restore's included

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
    stage.prepare_for(cur_pos + N_SPEC_DRAFT);  // the drafts and the batch write up to here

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
  CUDA_CHECK(cudaMemcpy(d_x, spec.x[accepted], D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice));
  // Drafting filled MTP KV for positions after cur_pos - 1 from MTP's own hidden states.
  // Rewrite the accepted ones from the target model's hidden states.
  for (int i = 1; i <= accepted; ++i) mtp_draft_at_pos(spec.x[i - 1], fed[i], cur_pos + i - 1, d_mtp_hidden_chain[0]);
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
    stage.prepare_for(cur_pos + N_SPEC_DRAFT);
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
  impl->load_weights(repacked_dir);
  impl->allocate_state();
  impl->start_workers();
  KvConfig kv_config;
  kv_config.max_pos = options.max_context;
  kv_config.window = options.kv_window;
  kv_config.sparse_budget = options.kv_sparse_budget;
  Engine::Impl* raw = impl.get();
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
  if (const auto& dc = options.disk_checkpoints) {
    impl->disk = std::make_unique<DiskCheckpoints>(dc->dir, dc->max_bytes,
                                                   CheckpointLayout{KV_LAYERS, sizeof(KvPos), kCheckpointRecurrentBytes}, dc->ram_bytes);
    fprintf(stderr, "[engine] disk KV checkpoints: %s, %zu checkpoints, %.1f of %.1f GiB on disk, RAM tier %.1f GiB\n", dc->dir.c_str(),
            impl->disk->checkpoints(), impl->disk->bytes() / 1073741824.0, dc->max_bytes / 1073741824.0, dc->ram_bytes / 1073741824.0);
  }
  size_t free_b = 0, total_b = 0;
  cudaMemGetInfo(&free_b, &total_b);
  fprintf(stderr,
          "[engine] KV cache: window %d of %d positions, VRAM %.0f MiB, pinned host %.2f GiB; prefill batch %d, VRAM %.0f MiB; VRAM free "
          "%.0f MiB\n",
          impl->kv->window(), impl->kv->max_pos(), impl->kv->device_bytes() / 1048576.0, impl->kv->host_bytes() / 1073741824.0,
          impl->prefiller->max_batch(), impl->prefiller->device_bytes() / 1048576.0, free_b / 1048576.0);
  impl->reset_sequence();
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
std::vector<TokenScore> Engine::score(const std::vector<int>& continuation, const std::vector<std::vector<int>>& probes) {
  return impl_->score(continuation, probes);
}
const EngineStats& Engine::stats() const {
  return impl_->stats;
}

}  // namespace qwen38
