#pragma once
#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "qwen38_quant.hpp"

namespace qwen38 {

constexpr int N_LAYERS = 64;
constexpr int D_MODEL = 5120;  // 20 blocks of 256
constexpr int D_FFN = 17408;   // 68 blocks of 256

constexpr int D_FFN_GPU_SLICE = 12800;

// Hot neurons live in VRAM and run on the GPU. Cold neurons (the "CPU slice") live in host RAM
// as NeuronPackets. In decode, 8 CPU cores compute the first 8 * NEURONS_PER_CORE of them from
// DDR5, and the GPU computes the last D_FFN_STREAM_SLICE, after a copy engine brings their packets
// from the same pinned RAM over PCIe into VRAM, two layers ahead. The GPU's DMA reads do not pass
// the CPU's Infinity Fabric link (about 53 GB/s), so together they read the slice faster than the
// cores alone, and the copy runs during the whole layer, not only beside the FFN.
constexpr int D_FFN_CPU_SLICE = D_FFN - D_FFN_GPU_SLICE;
constexpr int D_FFN_STREAM_SLICE = 2560;
constexpr int NEURONS_PER_CORE = (D_FFN_CPU_SLICE - D_FFN_STREAM_SLICE) / 8;
static_assert(NEURONS_PER_CORE * 8 + D_FFN_STREAM_SLICE == D_FFN_CPU_SLICE, "the cores split their part evenly");

constexpr int QK_K = 256;
constexpr int BLOCKS_PER_COL = D_MODEL / QK_K;  // 20 blocks
constexpr int BLOCKS_GPU_SLICE = D_FFN_GPU_SLICE / QK_K;
constexpr int BLOCKS_FULL_FFN = D_FFN / QK_K;  // 68 blocks
// Prefill also keeps the cold down_proj quantized along the cold neurons ([D_MODEL rows][this many
// blocks] per layer, qwen38_cold_down.bin), so its GEMM sums whole blocks in integers like the rest.
constexpr int BLOCKS_CPU_SLICE = D_FFN_CPU_SLICE / QK_K;
static_assert(D_FFN_CPU_SLICE % QK_K == 0, "the cold slice is whole blocks along K");

// DeltaNet (48 layers) & Full Attention (16 layers) constants from config.json
constexpr int DELTANET_QKV_DIM = 10240;  // 2048 Q + 2048 K + 6144 V
constexpr int DELTANET_Z_DIM = 6144;     // 48 heads * 128 dim
constexpr int DELTANET_V_HEADS = 48;
constexpr int DELTANET_QK_HEADS = 16;
constexpr int DELTANET_HEAD_DIM = 128;
constexpr int CONV_KERNEL = 4;

constexpr int ATTN_QZ_DIM = 12288;  // 6144 Q + 6144 Gate Z (attn_output_gate: true)
constexpr int ATTN_Q_DIM = 6144;    // 24 heads * 256 dim
constexpr int ATTN_KV_DIM = 1024;   // 4 KV heads * 256 dim
constexpr int ATTN_Q_HEADS = 24;
constexpr int ATTN_KV_HEADS = 4;
constexpr int ATTN_HEAD_DIM = 256;
constexpr int ROPE_DIM = 64;                    // partial_rotary_factor: 0.25 * 256 = 64
constexpr int FULL_ATTN_LAYERS = N_LAYERS / 4;  // layers 3,7,...,63
constexpr int DELTANET_LAYERS = N_LAYERS - FULL_ATTN_LAYERS;
constexpr int KV_MAX_POS = 262144;               // the model's full context window
constexpr int KV_LAYERS = FULL_ATTN_LAYERS + 1;  // 16 attention layers + the MTP head's one
constexpr float RMS_NORM_EPS = 1e-6f;
constexpr float ROPE_THETA = 10000000.0f;

// Slots per decode step: the anchor token plus N_SPEC_DRAFT - 1 chained MTP
// drafts, verified together in one batched pass over all weights.
constexpr int N_SPEC_DRAFT = 4;
constexpr int MAX_CONCURRENT_SESSIONS = 4;
constexpr int MAX_BATCH_TOKENS = MAX_CONCURRENT_SESSIONS * N_SPEC_DRAFT;

#pragma pack(push, 1)
// Q4_K super-block: fp16 d and dmin, 8 sub-blocks of 32 with 6-bit scales and mins.
// Byte qs[32c + l] holds element 64c + l (low nibble) and 64c + 32 + l (high nibble).
struct block_q4_K {
  uint16_t d;
  uint16_t dmin;
  uint8_t scales[12];
  uint8_t qs[QK_K / 2];
};
static_assert(sizeof(block_q4_K) == 144, "block_q4_K must be 144 bytes");

// Q5_K super-block: fp16 d and dmin, 8 sub-blocks of 32 with 6-bit scales/mins,
// 32 high-bit bytes (bit 2c for low nibble, bit 2c+1 for high nibble) and 128 qs bytes.
struct block_q5_K {
  uint16_t d;
  uint16_t dmin;
  uint8_t scales[12];
  uint8_t qh[QK_K / 8];
  uint8_t qs[QK_K / 2];
};
static_assert(sizeof(block_q5_K) == 176, "block_q5_K must be 176 bytes");

// Q8_32 super-block: 8 sub-blocks of 32 int8 weights with one fp16 scale each.
// Exact Q8_0 precision (8.5 bpw), 16-byte aligned (17 x uint4) for coalesced GPU loads.
struct block_q8_32 {
  uint16_t d[8];    // 8 x fp16 scales (16 bytes)
  int8_t qs[QK_K];  // 256 int8 values (256 bytes)
};
static_assert(sizeof(block_q8_32) == 272, "block_q8_32 must be 272 bytes");

template <class B>
constexpr bool kHasHighBit = std::is_same_v<B, block_q5_K>;

#if defined(QWEN38_QUANT_Q5_K)
using block_qw = block_q5_K;
#else
using block_qw = block_q4_K;
#endif

struct block_q8_K {
  float d;
  int8_t qs[QK_K];
  int16_t bsums[QK_K / 16];
};

// One cold neuron: its up row and its down_proj column (transposed), read together.
struct alignas(64) NeuronPacket {
  block_qw w_up_row[BLOCKS_PER_COL];
  block_qw w_down_col[BLOCKS_PER_COL];
};
static_assert(sizeof(NeuronPacket) == 2 * BLOCKS_PER_COL * sizeof(block_qw), "no padding in a packet");

// Exact VRAM layout for a Gated DeltaNet Layer (Layers 0,1,2, 4,5,6, ...)
struct GPUDeltaNetWeights {
  float input_layernorm[D_MODEL];                           // [5120] FP32
  float post_attn_layernorm[D_MODEL];                       // [5120] FP32
  block_qw in_proj_qkv[DELTANET_QKV_DIM * BLOCKS_PER_COL];  // [10240, 5120]
  block_qw in_proj_z[DELTANET_Z_DIM * BLOCKS_PER_COL];      // [6144, 5120]
  block_qw out_proj[D_MODEL * (DELTANET_Z_DIM / QK_K)];     // [5120, 6144]
  uint16_t in_proj_a[DELTANET_V_HEADS * D_MODEL];           // [48, 5120]    BF16
  uint16_t in_proj_b[DELTANET_V_HEADS * D_MODEL];           // [48, 5120]    BF16
  float conv1d_weight[DELTANET_QKV_DIM * CONV_KERNEL];      // [10240, 4]    FP32
  float A_log[DELTANET_V_HEADS];                            // [48]          FP32
  float dt_bias[DELTANET_V_HEADS];                          // [48]          FP32
  float norm_weight[DELTANET_HEAD_DIM];                     // [128]         FP32
};

// Exact VRAM layout for a Full Gated Attention Layer (Layers 3, 7, 11, ..., 63)
struct GPUFullAttnWeights {
  float input_layernorm[D_MODEL];                  // [5120] FP32
  float post_attn_layernorm[D_MODEL];              // [5120] FP32
  block_qw q_proj[ATTN_QZ_DIM * BLOCKS_PER_COL];   // [12288, 5120] (Q + Gate Z)
  block_qw k_proj[ATTN_KV_DIM * BLOCKS_PER_COL];   // [1024, 5120]
  block_qw v_proj[ATTN_KV_DIM * BLOCKS_PER_COL];   // [1024, 5120]
  block_qw o_proj[D_MODEL * (ATTN_Q_DIM / QK_K)];  // [5120, 6144]
  float q_norm[ATTN_HEAD_DIM];                     // [256]         FP32
  float k_norm[ATTN_HEAD_DIM];                     // [256]         FP32
};

// Exact VRAM layout for each Layer's GPU FFN + Gate Weights
struct GPUFFNWeights {
  block_qw w_gate_cpu[D_FFN_CPU_SLICE * BLOCKS_PER_COL];  // [D_FFN_CPU_SLICE, D_MODEL] gate rows of the cold neurons
  block_qw w_gate_gpu[D_FFN_GPU_SLICE * BLOCKS_PER_COL];  // [D_FFN_GPU_SLICE, D_MODEL] hot neurons
  block_qw w_up_gpu[D_FFN_GPU_SLICE * BLOCKS_PER_COL];    // [D_FFN_GPU_SLICE, D_MODEL] hot neurons
  block_qw w_down_gpu[D_MODEL * BLOCKS_GPU_SLICE];        // [D_MODEL, D_FFN_GPU_SLICE] row-major
};

// Full-VRAM FFN weights (all D_FFN neurons resident on GPU, used in multi-GPU mode).
struct GPUFullFFNWeights {
  block_qw w_gate[D_FFN * BLOCKS_PER_COL];     // [17408, 5120]
  block_qw w_up[D_FFN * BLOCKS_PER_COL];       // [17408, 5120]
  block_qw w_down[D_MODEL * BLOCKS_FULL_FFN];  // [5120, 17408] row-major
};

// lm_head and the native multi-token-prediction (MTP) draft head.
constexpr int VOCAB_SIZE = 248320;
constexpr int MTP_FC_IN_DIM = 2 * D_MODEL;              // concat(prev_hidden, next_token_embedding)
constexpr int BLOCKS_MTP_FC_IN = MTP_FC_IN_DIM / QK_K;  // 40 blocks

struct MTPDenseFFNWeights {
  block_qw gate_proj[D_FFN * BLOCKS_PER_COL];    // [17408, 5120]
  block_qw up_proj[D_FFN * BLOCKS_PER_COL];      // [17408, 5120]
  block_qw down_proj[D_MODEL * (D_FFN / QK_K)];  // [5120, 17408]
};

struct MTPHeadWeights {
  float norm_weight[D_MODEL];                      // mtp.norm.weight
  float pre_fc_norm_embedding[D_MODEL];            // mtp.pre_fc_norm_embedding.weight
  float pre_fc_norm_hidden[D_MODEL];               // mtp.pre_fc_norm_hidden.weight
  block_qw fc_weight[D_MODEL * BLOCKS_MTP_FC_IN];  // mtp.fc.weight [5120, 10240]
  GPUFullAttnWeights attn;                         // mtp.layers.0.{input_layernorm,self_attn.*,post_attention_layernorm}
  MTPDenseFFNWeights ffn;                          // mtp.layers.0.mlp.*
};
#pragma pack(pop)

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
  if (j < 4) {
    *d = q[j] & 63;
    *m = q[j + 4] & 63;
  } else {
    *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
  }
}

// All 8 scales and mins of a Q4_K block at once, the same values as get_scale_min_k4(0..7).
inline void unpack_scales_mins_k4(const uint8_t* q, uint8_t sc[8], uint8_t mn[8]) {
  uint32_t u[3];
  std::memcpy(u, q, 12);
  const uint32_t lo6 = 0x3f3f3f3fu, lo4 = 0x0f0f0f0fu, lo2 = 0x03030303u;
  const uint32_t sc_lo = u[0] & lo6, mn_lo = u[1] & lo6;
  const uint32_t sc_hi = (u[2] & lo4) | (((u[0] >> 6) & lo2) << 4);
  const uint32_t mn_hi = ((u[2] >> 4) & lo4) | (((u[1] >> 6) & lo2) << 4);
  std::memcpy(sc, &sc_lo, 4);
  std::memcpy(sc + 4, &sc_hi, 4);
  std::memcpy(mn, &mn_lo, 4);
  std::memcpy(mn + 4, &mn_hi, 4);
}

inline uint16_t fp32_to_fp16(float f) {
  return (uint16_t)_mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(f), 0), 0);
}

inline float bf16_to_fp32(uint16_t b) {
  uint32_t u = ((uint32_t)b) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

// Quantizes a dense D_MODEL-length fp32 activation vector to Q8_K. Shared by
// the repacker self-checks and the live engine's lm_head step, both of which
// need to feed a CPU-side fp32 vector into avx512_vec_dot_qw_q8_K_5120.
inline void quantize_row_q8_K_5120(const float* __restrict__ x, block_q8_K* __restrict__ y) {
  for (int b = 0; b < BLOCKS_PER_COL; ++b) {
    const float* xb = x + b * QK_K;
    float max_abs = 0.f;
    for (int i = 0; i < QK_K; ++i) max_abs = std::max(max_abs, std::abs(xb[i]));
    const float iscale = max_abs > 0.f ? 127.f / max_abs : 0.f;
    y[b].d = max_abs / 127.f;
    for (int j = 0; j < 16; ++j) {
      int sum = 0;
      for (int i = 0; i < 16; ++i) {
        int v = std::clamp((int)std::round(xb[16 * j + i] * iscale), -127, 127);
        y[b].qs[16 * j + i] = (int8_t)v;
        sum += v;
      }
      y[b].bsums[j] = (int16_t)sum;
    }
  }
}

constexpr int BLOCKS_ATTN_OUT = ATTN_Q_DIM / QK_K;  // 24 super-blocks

// Pure CPU Spin-Sync Struct (lives in standard CPU L3 cache, never touched by PCIe DMA).
struct KvPos;
struct KvPageSummary;

// The steps of a cold-range attention request. Dense reads every cold position. The
// sparse path (Quest-style page selection) runs Summarize when pages are new, then
// Bound, Select and Sparse, with each step a separate dispatch to the 8 workers.
enum class ColdPhase : int32_t { Dense, Summarize, Bound, Select, Sparse };

// A cold-range attention request for the CPU workers. `store` is one layer of the
// host KV store; positions [0, cold_len) are read. q holds ntok query tensors in the
// qz layout (head h at h*512). out receives ntok * 8 partial tensors, one per worker.
struct CpuAttnJob {
  ColdPhase phase = ColdPhase::Dense;
  const KvPos* store = nullptr;
  const float* q = nullptr;
  float* out = nullptr;
  int ntok = 0;
  int cold_len = 0;
  // Sparse path only. pages: one summary per KV_PAGE positions of this layer.
  // Summarize and Bound work on pages [page_lo, page_hi). bounds and sel hold, per
  // (token, KV head) item, `page_stride` entries; sel_count[item] entries of sel are used.
  KvPageSummary* pages = nullptr;
  int page_lo = 0, page_hi = 0, page_stride = 0;
  int budget_pages = 0;
  float* bounds = nullptr;
  int* sel = nullptr;
  int* sel_count = nullptr;
};

enum class CpuJob : int32_t { Ffn, ColdAttention };

struct alignas(4096) CpuSpinControl {
  std::atomic<int32_t> cpu_start_layer{-1};
  std::atomic<int32_t> cpu_done_count{0};
  std::atomic<int32_t> shutdown_flag{0};
  // Reaches an FFN step's cpu_start_layer value once dma->gate_vals holds that layer's gates.
  std::atomic<int32_t> gate_ready{-1};
  // Core c stores the FFN step's cpu_start_layer value here once dma->y_cpu_partials[c] holds its
  // partial, so the driver can copy each partial to the GPU while the other cores still run.
  std::atomic<int32_t> core_done_step[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
  // Written by the driver before the release-store on cpu_start_layer.
  CpuJob job = CpuJob::Ffn;
  int32_t ffn_layer = 0;
  CpuAttnJob attn;
};

// Pure DMA Data Buffer (allocated via cudaHostRegister on separate 4KB pages from SpinControl).
// Slot dimension is always N_SPEC_DRAFT-wide.
struct alignas(4096) PinnedDmaData {
  alignas(64) float gate_vals[N_SPEC_DRAFT][D_FFN_CPU_SLICE];
  alignas(64) block_q8_K x_q8[N_SPEC_DRAFT][BLOCKS_PER_COL];
  alignas(64) float y_cpu_partials[8][N_SPEC_DRAFT][D_MODEL];
};

// Cold FFN slice in two passes, so up products can run ahead while the GPU still
// computes the gate. Each neuron's quantized up row and down column are read once
// for all N_SPEC_DRAFT tokens.
// up[j][t] = w_up(packets[j]) . x[t], for j < count.
void zen4_cold_ffn_up(const NeuronPacket* __restrict__ packets, int count, const block_q8_K x_q8[N_SPEC_DRAFT][BLOCKS_PER_COL],
                      float (*up)[N_SPEC_DRAFT]);
// y[t] = sum over j < count of gate[t][j] * up[j][t] * w_down(packets[j]). up[j] is
// read for j < n_up and computed (and stored) for the rest, tile by tile with the
// down reads, so each packet is still in cache for its down column. Products under
// 1e-4 are skipped, so a gated-off neuron (gate 0) costs no down read.
void zen4_cold_ffn_down(const NeuronPacket* __restrict__ packets, int count, const block_q8_K x_q8[N_SPEC_DRAFT][BLOCKS_PER_COL],
                        float (*up)[N_SPEC_DRAFT], int n_up, const float* const gate[N_SPEC_DRAFT], float y[N_SPEC_DRAFT][D_MODEL]);

// Defined in src/cpu/zen4_threadpool.cpp. One persistent worker per core: spins on
// ctrl->cpu_start_layer, runs zen4_cold_ffn_up on its neuron slice until
// ctrl->gate_ready reaches the same step, then runs zen4_cold_ffn_down (or, for a
// ColdAttention job, cpu_attention_cold) for each step until shutdown_flag. The number of dispatches
// is runtime-dependent (it depends on speculative accept/reject outcomes), so
// there's no fixed step bound any more: the worker loops until shutdown_flag.
void zen4_full_engine_worker(int core_id, CpuSpinControl* ctrl, PinnedDmaData* dma, const NeuronPacket* ram_cpu_neurons);

}  // namespace qwen38