#pragma once
#include <cstdint>

#include "include/qwen38_common.hpp"

namespace qwen38 {

// One attention layer's cached K and V for one position, quantized in blocks of
// 32 values with an fp16 scale per block (q8_0 style): 2176 bytes instead of the
// 8192 an fp32 pair costs. Head h owns bytes [h*256, h*256+256) and scales
// [h*8, h*8+8) of each half.
constexpr int KV_QBLOCK = 32;
constexpr int KV_SCALES = ATTN_KV_DIM / KV_QBLOCK;

struct KvPos {
  int8_t k_q[ATTN_KV_DIM];
  uint16_t k_s[KV_SCALES];  // fp16 bits
  int8_t v_q[ATTN_KV_DIM];
  uint16_t v_s[KV_SCALES];  // fp16 bits
};
static_assert(sizeof(KvPos) == 2176 && sizeof(KvPos) % 16 == 0, "KvPos must stay 16-byte aligned for vector loads");

// Attention over a range of positions is split into independent partials that a
// merge kernel combines with the log-sum-exp rule. A partial for one query head is
// 256 unnormalized V-weighted sums, the running max score, and the softmax sum.
constexpr int ATTN_PART_STRIDE = 264;  // 256 acc + m + l, padded to 8 floats
constexpr int ATTN_PART_M = ATTN_HEAD_DIM;
constexpr int ATTN_PART_L = ATTN_HEAD_DIM + 1;
constexpr int KV_MAX_HOT_SPLITS = 256;  // GPU partials over the VRAM window
constexpr int KV_CPU_PARTS = 8;         // one CPU partial per pinned worker core
constexpr int KV_PART_SLOTS = KV_MAX_HOT_SPLITS + KV_CPU_PARTS;

// Sparse cold attention selects whole pages of KV_PAGE positions. A page summary holds
// the per-channel min and max of K over the page (fp16, rounded outward), so that
// sum_d max(q_d * kmin_d, q_d * kmax_d) bounds every score in the page from above.
constexpr int KV_PAGE = 16;
struct KvPageSummary {
  uint16_t kmin[ATTN_KV_DIM];
  uint16_t kmax[ATTN_KV_DIM];
};

// Runs one phase of a cold-range job on one worker. Defined in src/kv/cpu_attention.cpp.
void cpu_attention_cold(const CpuAttnJob& job, int core_id);

}  // namespace qwen38
