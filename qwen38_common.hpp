#pragma once
#include <cstdint>
#include <cstring>
#include <cmath>
#include <atomic>
#include <algorithm>
#include <immintrin.h>

namespace qwen38 {

constexpr int N_LAYERS          = 64;
constexpr int D_MODEL           = 5120;  // 20 blocks of 256
constexpr int D_FFN             = 17408; // 68 blocks of 256

// 4,096 Hot Neurons in VRAM (16 blocks) + 13,312 Cold Neurons on 7800X3D (52 blocks = 1,664/core)
// Leaves ~6.0 GB of VRAM free on a 16GB RTX 4070 Ti Super for the 262,144 Context Window!
constexpr int D_FFN_GPU_SLICE   = 4096;
constexpr int D_FFN_CPU_SLICE   = 13312;
constexpr int NEURONS_PER_CORE  = D_FFN_CPU_SLICE / 8; // 1,664 neurons = 26 uint64_t bitmask words/core!
constexpr int MASK_WORDS_PER_CORE = NEURONS_PER_CORE / 64; // Exactly 26 words!
constexpr int TOTAL_MASK_WORDS  = D_FFN_CPU_SLICE / 64;    // 208 uint64_t words

constexpr int QK_K              = 256;
constexpr int BLOCKS_PER_COL    = D_MODEL / QK_K;          // 20 blocks
constexpr int BLOCKS_GPU_SLICE  = D_FFN_GPU_SLICE / QK_K;  // 16 blocks

// DeltaNet (48 layers) & Full Attention (16 layers) constants from config.json
constexpr int DELTANET_QKV_DIM  = 10240; // 2048 Q + 2048 K + 6144 V
constexpr int DELTANET_Z_DIM    = 6144;  // 48 heads * 128 dim
constexpr int DELTANET_V_HEADS  = 48;
constexpr int DELTANET_QK_HEADS = 16;
constexpr int DELTANET_HEAD_DIM = 128;
constexpr int CONV_KERNEL       = 4;

constexpr int ATTN_QZ_DIM       = 12288; // 6144 Q + 6144 Gate Z (attn_output_gate: true)
constexpr int ATTN_Q_DIM        = 6144;  // 24 heads * 256 dim
constexpr int ATTN_KV_DIM       = 1024;  // 4 KV heads * 256 dim
constexpr int ATTN_Q_HEADS      = 24;
constexpr int ATTN_KV_HEADS     = 4;
constexpr int ATTN_HEAD_DIM     = 256;
constexpr int ROPE_DIM          = 64;    // partial_rotary_factor: 0.25 * 256 = 64
constexpr int FULL_ATTN_LAYERS  = N_LAYERS / 4; // layers 3,7,...,63
constexpr int KV_MAX_POS        = 262144; // the model's full context window
constexpr int KV_LAYERS         = FULL_ATTN_LAYERS + 1; // 16 attention layers + the MTP head's one
constexpr float RMS_NORM_EPS    = 1e-6f;
constexpr float ROPE_THETA      = 10000000.0f;

// MTP speculative decode (phase 4): the anchor token (always real) plus up
// to 2 chained MTP drafts go through one real, layer-major, batched-DDR5
// verification pass together (3 candidate positions); a 3rd chained draft
// exists but is only verified by the one ordinary replay pass that always
// follows, win or lose. See .audit/roadmap-completion.tsv for the full
// accept/commit derivation.
constexpr int N_SPEC_DRAFT      = 3;

#pragma pack(push, 1)
struct block_q5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[QK_K / 8];
    uint8_t  qs[QK_K / 2];
};
static_assert(sizeof(block_q5_K) == 176, "block_q5_K must be 176 bytes");

struct block_q8_K {
    float   d;
    int8_t  qs[QK_K];
    int16_t bsums[QK_K / 16];
};

struct alignas(64) NeuronPacket_Q5K {
    block_q5_K w_up_row[BLOCKS_PER_COL];   // 3,520 bytes
    block_q5_K w_down_col[BLOCKS_PER_COL]; // 3,520 bytes (Transposed Column of down_proj!)
};
static_assert(sizeof(NeuronPacket_Q5K) == 7040, "NeuronPacket_Q5K must be 7040 bytes");

// Exact VRAM layout for a Gated DeltaNet Layer (Layers 0,1,2, 4,5,6, ...)
struct GPUDeltaNetWeights {
    float      input_layernorm[D_MODEL];                         // [5120] FP32
    float      post_attn_layernorm[D_MODEL];                     // [5120] FP32
    block_q5_K in_proj_qkv[DELTANET_QKV_DIM * BLOCKS_PER_COL];   // [10240, 5120] Q5_K
    block_q5_K in_proj_z[DELTANET_Z_DIM * BLOCKS_PER_COL];       // [6144, 5120]  Q5_K
    block_q5_K out_proj[D_MODEL * (DELTANET_Z_DIM / QK_K)];      // [5120, 6144]  Q5_K
    uint16_t   in_proj_a[DELTANET_V_HEADS * D_MODEL];            // [48, 5120]    BF16
    uint16_t   in_proj_b[DELTANET_V_HEADS * D_MODEL];            // [48, 5120]    BF16
    float      conv1d_weight[DELTANET_QKV_DIM * CONV_KERNEL];    // [10240, 4]    FP32
    float      A_log[DELTANET_V_HEADS];                          // [48]          FP32
    float      dt_bias[DELTANET_V_HEADS];                        // [48]          FP32
    float      norm_weight[DELTANET_HEAD_DIM];                   // [128]         FP32
};

// Exact VRAM layout for a Full Gated Attention Layer (Layers 3, 7, 11, ..., 63)
struct GPUFullAttnWeights {
    float      input_layernorm[D_MODEL];                         // [5120] FP32
    float      post_attn_layernorm[D_MODEL];                     // [5120] FP32
    block_q5_K q_proj[ATTN_QZ_DIM * BLOCKS_PER_COL];             // [12288, 5120] Q5_K (Q + Gate Z)
    block_q5_K k_proj[ATTN_KV_DIM * BLOCKS_PER_COL];             // [1024, 5120]  Q5_K
    block_q5_K v_proj[ATTN_KV_DIM * BLOCKS_PER_COL];             // [1024, 5120]  Q5_K
    block_q5_K o_proj[D_MODEL * (ATTN_Q_DIM / QK_K)];            // [5120, 6144]  Q5_K
    float      q_norm[ATTN_HEAD_DIM];                            // [256]         FP32
    float      k_norm[ATTN_HEAD_DIM];                            // [256]         FP32
};

// Exact VRAM layout for each Layer's GPU FFN + Gate Weights
struct GPUFFNWeights {
    block_q5_K w_gate_cpu[D_FFN_CPU_SLICE * BLOCKS_PER_COL];     // [13312, 5120] Q5_K (Evaluated on GPU for bitmask)
    block_q5_K w_gate_gpu[D_FFN_GPU_SLICE * BLOCKS_PER_COL];     // [4096, 5120]  Q5_K (Top 4,096 Hot Neurons)
    block_q5_K w_up_gpu[D_FFN_GPU_SLICE * BLOCKS_PER_COL];       // [4096, 5120]  Q5_K (Top 4,096 Hot Neurons)
    block_q5_K w_down_gpu[D_MODEL * BLOCKS_GPU_SLICE];           // [5120, 4096]  Q5_K (Row-major for fast GPU dot!)
};

// lm_head and the native multi-token-prediction (MTP) draft head. Both are
// CPU-resident, not GPU VRAM: lm_head is one big one-shot matvec per step
// (same shape of work as a cold FFN neuron row, just VOCAB_SIZE of them),
// and the MTP head only runs on a handful of draft tokens per step, so
// neither earns a place in the tightly-budgeted GPU weight set.
constexpr int VOCAB_SIZE        = 248320;
constexpr int MTP_FC_IN_DIM     = 2 * D_MODEL;            // concat(prev_hidden, next_token_embedding)
constexpr int BLOCKS_MTP_FC_IN  = MTP_FC_IN_DIM / QK_K;    // 40 blocks

// The MTP draft layer's MLP is a plain dense FFN (no hot/cold GPU/CPU split
// like the main model's GPUFFNWeights): it only ever runs on a few draft
// tokens per step, so the split's complexity buys nothing here.
struct MTPDenseFFNWeights {
    block_q5_K gate_proj[D_FFN * BLOCKS_PER_COL];                // [17408, 5120] Q5_K
    block_q5_K up_proj[D_FFN * BLOCKS_PER_COL];                  // [17408, 5120] Q5_K
    block_q5_K down_proj[D_MODEL * (D_FFN / QK_K)];               // [5120, 17408] Q5_K
};

// mtp.layers.0's self-attention sub-block is dimensionally identical to a
// main-model full-attention layer (same ATTN_QZ_DIM/ATTN_KV_DIM/ATTN_Q_DIM),
// so it reuses GPUFullAttnWeights directly instead of a near-duplicate type.
struct MTPHeadWeights {
    float          norm_weight[D_MODEL];               // mtp.norm.weight
    float          pre_fc_norm_embedding[D_MODEL];     // mtp.pre_fc_norm_embedding.weight
    float          pre_fc_norm_hidden[D_MODEL];         // mtp.pre_fc_norm_hidden.weight
    block_q5_K     fc_weight[D_MODEL * BLOCKS_MTP_FC_IN]; // mtp.fc.weight [5120, 10240] Q5_K
    GPUFullAttnWeights attn;                             // mtp.layers.0.{input_layernorm,self_attn.*,post_attention_layernorm}
    MTPDenseFFNWeights ffn;                              // mtp.layers.0.mlp.*
};
#pragma pack(pop)

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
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
// need to feed a CPU-side fp32 vector into avx512_vec_dot_q5_K_q8_K_5120_fast.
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

constexpr int BLOCKS_ATTN_OUT = ATTN_Q_DIM / QK_K; // 24 super-blocks

// Pure CPU Spin-Sync Struct (lives in standard CPU L3 cache, never touched by PCIe DMA).
struct KvPos;

// A cold-range attention request for the CPU workers. `store` is one layer of the
// host KV store; positions [0, cold_len) are read. q holds ntok query tensors in the
// qz layout (head h at h*512). out receives ntok * 8 partial tensors, one per worker.
struct CpuAttnJob {
    const KvPos* store = nullptr;
    const float* q = nullptr;
    float*       out = nullptr;
    int          ntok = 0;
    int          cold_len = 0;
};

enum class CpuJob : int32_t { Ffn, ColdAttention };

struct alignas(4096) CpuSpinControl {
    std::atomic<int32_t> cpu_start_layer{-1};
    std::atomic<int32_t> cpu_done_count{0};
    std::atomic<int32_t> shutdown_flag{0};
    // Reaches an FFN step's cpu_start_layer value once dma->gate_vals holds that layer's gates.
    std::atomic<int32_t> gate_ready{-1};
    // Written by the driver before the release-store on cpu_start_layer.
    CpuJob     job = CpuJob::Ffn;
    int32_t    ffn_layer = 0;
    CpuAttnJob attn;
};

// Pure DMA Data Buffer (allocated via cudaHostRegister on separate 4KB pages from SpinControl).
// Slot dimension is always N_SPEC_DRAFT-wide. active_bitmask is the UNION across the
// slots: a neuron active for any one candidate gets computed, correctly weighted, for all
// of them (the sparsity-approximation philosophy of the gate, extended to a batch).
struct alignas(4096) PinnedDmaData {
    alignas(64) uint64_t   active_bitmask[TOTAL_MASK_WORDS];
    alignas(64) float      gate_vals[N_SPEC_DRAFT][D_FFN_CPU_SLICE];
    alignas(64) block_q8_K x_q8[N_SPEC_DRAFT][BLOCKS_PER_COL];
    alignas(64) float      y_cpu_partials[8][N_SPEC_DRAFT][D_MODEL];
};

// Cold FFN slice in two passes, so up products can run ahead while the GPU still
// computes the gate. Each neuron's Q5_K up row and down column are read once
// for all N_SPEC_DRAFT tokens.
// up[j][t] = w_up(packets[j]) . x[t], for j < count.
void zen4_cold_ffn_up(
    const NeuronPacket_Q5K* __restrict__ packets,
    int count,
    const block_q8_K x_q8[N_SPEC_DRAFT][BLOCKS_PER_COL],
    float (*up)[N_SPEC_DRAFT]
);
// y[t] = sum over j < count of gate[t][j] * up[j][t] * w_down(packets[j]). up[j] is
// read for j < n_up and computed (and stored) for the rest, tile by tile with the
// down reads, so each packet is still in cache for its down column. Products under
// 1e-4 are skipped, so a gated-off neuron (gate 0) costs no down read.
void zen4_cold_ffn_down(
    const NeuronPacket_Q5K* __restrict__ packets,
    int count,
    const block_q8_K x_q8[N_SPEC_DRAFT][BLOCKS_PER_COL],
    float (*up)[N_SPEC_DRAFT],
    int n_up,
    const float* const gate[N_SPEC_DRAFT],
    float y[N_SPEC_DRAFT][D_MODEL]
);

// Defined in src/cpu/zen4_threadpool.cpp. One persistent worker per core: spins on
// ctrl->cpu_start_layer, runs zen4_cold_ffn_up on its neuron slice until
// ctrl->gate_ready reaches the same step, then runs zen4_cold_ffn_down (or, for a
// ColdAttention job, cpu_attention_cold) for each step until shutdown_flag. The number of dispatches
// is runtime-dependent (it depends on speculative accept/reject outcomes), so
// there's no fixed step bound any more: the worker loops until shutdown_flag.
void zen4_full_engine_worker(
    int core_id,
    CpuSpinControl* ctrl,
    PinnedDmaData* dma,
    const NeuronPacket_Q5K* ram_cpu_neurons
);

} // namespace qwen38