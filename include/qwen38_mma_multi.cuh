#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "qwen38_common.hpp"

namespace qwen38 {

namespace mma_multi {

__device__ __forceinline__ void cp_async_16(void* smem_ptr, const void* gmem_ptr) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ void mma_m16n8k32_s8(int d[4], const uint32_t a[4], const uint32_t b[2]) {
  asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(0));
}

__device__ __forceinline__ void unpack_q4k_scales_8(const uint8_t* scales, int sc[8], int mn[8]) {
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    sc[j] = scales[j] & 63;
    mn[j] = scales[j + 4] & 63;
  }
#pragma unroll
  for (int j = 4; j < 8; ++j) {
    sc[j] = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4);
    mn[j] = (scales[j + 4] >> 4) | ((scales[j - 0] >> 6) << 4);
  }
}

// Issues async 16-byte copies of 8 rows of BlockT into warp-local smem.
template <typename BlockT>
__device__ __forceinline__ void load_w8_smem_async(BlockT* s_w8, const BlockT* __restrict__ W, int r0, int n_rows, int b, int n_blocks,
                                                   int lane) {
  static_assert(sizeof(BlockT) % 16 == 0, "BlockT must be 16-byte aligned");
  constexpr int kBlkU4 = sizeof(BlockT) / 16;
  constexpr int kTotalU4 = 8 * kBlkU4;
  uint4* dst = reinterpret_cast<uint4*>(s_w8);
#pragma unroll
  for (int idx = lane; idx < kTotalU4; idx += 32) {
    const int r = idx / kBlkU4;
    const int u = idx % kBlkU4;
    const int gr = min(r0 + r, n_rows - 1);
    const uint4* src = reinterpret_cast<const uint4*>(W + (size_t)gr * n_blocks + b);
    cp_async_16(&dst[idx], &src[u]);
  }
}

// Accumulates one 256-value superblock of 8 weight rows (Q4_K or Q5_K) against 16 tokens.
template <typename BlockT>
__device__ __forceinline__ void mma_superblock_8rows(const BlockT* s_w8, const int8_t s_xq[16][256], const int s_xsum[16][8],
                                                     const float s_xd[16], int lane, float acc[4]) {
  const int g = lane >> 2;  // 0..7 (A row g, g+8; B weight row g; D token g, g+8)
  const int t = lane & 3;   // 0..3 (A/B k-chunk; D weight rows 2*t, 2*t+1)

  if constexpr (std::is_same_v<BlockT, block_q8_32>) {
    const block_q8_32& wr0 = s_w8[2 * t];
    const block_q8_32& wr1 = s_w8[2 * t + 1];
    float sc0[8], sc1[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      sc0[s] = __half2float(*reinterpret_cast<const __half*>(&wr0.d[s]));
      sc1[s] = __half2float(*reinterpret_cast<const __half*>(&wr1.d[s]));
    }
    const int8_t* wg_qs = s_w8[g].qs;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      uint32_t a[4];
      a[0] = *reinterpret_cast<const uint32_t*>(&s_xq[g][32 * s + 4 * t]);
      a[1] = *reinterpret_cast<const uint32_t*>(&s_xq[g + 8][32 * s + 4 * t]);
      a[2] = *reinterpret_cast<const uint32_t*>(&s_xq[g][32 * s + 16 + 4 * t]);
      a[3] = *reinterpret_cast<const uint32_t*>(&s_xq[g + 8][32 * s + 16 + 4 * t]);
      const uint32_t b_w[2] = {*reinterpret_cast<const uint32_t*>(wg_qs + 32 * s + 4 * t),
                               *reinterpret_cast<const uint32_t*>(wg_qs + 32 * s + 16 + 4 * t)};
      int d[4];
      mma_m16n8k32_s8(d, a, b_w);
      s0 += sc0[s] * float(d[0]);
      s1 += sc1[s] * float(d[1]);
      s2 += sc0[s] * float(d[2]);
      s3 += sc1[s] * float(d[3]);
    }
    const float xd0 = s_xd[g];
    const float xd1 = s_xd[g + 8];
    acc[0] += xd0 * s0;
    acc[1] += xd0 * s1;
    acc[2] += xd1 * s2;
    acc[3] += xd1 * s3;
    return;
  } else {
    const BlockT& wr0 = s_w8[2 * t];
    const BlockT& wr1 = s_w8[2 * t + 1];
    const float2 dm0 = __half22float2(*reinterpret_cast<const __half2*>(&wr0.d));
    const float2 dm1 = __half22float2(*reinterpret_cast<const __half2*>(&wr1.d));
    int sc0[8], mn0[8], sc1[8], mn1[8];
    unpack_q4k_scales_8(wr0.scales, sc0, mn0);
    unpack_q4k_scales_8(wr1.scales, sc1, mn1);

    int sb_dot[4] = {0, 0, 0, 0};
    int sb_min[4] = {0, 0, 0, 0};
    const uint8_t* wg_qs = s_w8[g].qs;
    uint32_t qh0 = 0, qh1 = 0;
    if constexpr (kHasHighBit<BlockT>) {
      qh0 = *reinterpret_cast<const uint32_t*>(s_w8[g].qh + 4 * t);
      qh1 = *reinterpret_cast<const uint32_t*>(s_w8[g].qh + 16 + 4 * t);
    }

#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint32_t w0 = *reinterpret_cast<const uint32_t*>(wg_qs + 32 * c + 4 * t);
      const uint32_t w1 = *reinterpret_cast<const uint32_t*>(wg_qs + 32 * c + 16 + 4 * t);

      // Low nibbles: sub-block 2*c (elements 64*c + 0..31)
      {
        uint32_t a[4];
        a[0] = *reinterpret_cast<const uint32_t*>(&s_xq[g][64 * c + 4 * t]);
        a[1] = *reinterpret_cast<const uint32_t*>(&s_xq[g + 8][64 * c + 4 * t]);
        a[2] = *reinterpret_cast<const uint32_t*>(&s_xq[g][64 * c + 16 + 4 * t]);
        a[3] = *reinterpret_cast<const uint32_t*>(&s_xq[g + 8][64 * c + 16 + 4 * t]);
        uint32_t b_lo[2] = {w0 & 0x0F0F0F0Fu, w1 & 0x0F0F0F0Fu};
        if constexpr (kHasHighBit<BlockT>) {
          const int sh = 2 * c;
          b_lo[0] |= ((qh0 >> sh) & 0x01010101u) << 4;
          b_lo[1] |= ((qh1 >> sh) & 0x01010101u) << 4;
        }
        int d[4];
        mma_m16n8k32_s8(d, a, b_lo);
        const int s_idx = 2 * c;
        sb_dot[0] += sc0[s_idx] * d[0];
        sb_dot[1] += sc1[s_idx] * d[1];
        sb_dot[2] += sc0[s_idx] * d[2];
        sb_dot[3] += sc1[s_idx] * d[3];
        const int xs_g0 = s_xsum[g][s_idx];
        const int xs_g1 = s_xsum[g + 8][s_idx];
        sb_min[0] += mn0[s_idx] * xs_g0;
        sb_min[1] += mn1[s_idx] * xs_g0;
        sb_min[2] += mn0[s_idx] * xs_g1;
        sb_min[3] += mn1[s_idx] * xs_g1;
      }

      // High nibbles: sub-block 2*c + 1 (elements 64*c + 32..63)
      {
        uint32_t a[4];
        a[0] = *reinterpret_cast<const uint32_t*>(&s_xq[g][64 * c + 32 + 4 * t]);
        a[1] = *reinterpret_cast<const uint32_t*>(&s_xq[g + 8][64 * c + 32 + 4 * t]);
        a[2] = *reinterpret_cast<const uint32_t*>(&s_xq[g][64 * c + 48 + 4 * t]);
        a[3] = *reinterpret_cast<const uint32_t*>(&s_xq[g + 8][64 * c + 48 + 4 * t]);
        uint32_t b_hi[2] = {(w0 >> 4) & 0x0F0F0F0Fu, (w1 >> 4) & 0x0F0F0F0Fu};
        if constexpr (kHasHighBit<BlockT>) {
          const int sh = 2 * c + 1;
          b_hi[0] |= ((qh0 >> sh) & 0x01010101u) << 4;
          b_hi[1] |= ((qh1 >> sh) & 0x01010101u) << 4;
        }
        int d[4];
        mma_m16n8k32_s8(d, a, b_hi);
        const int s_idx = 2 * c + 1;
        sb_dot[0] += sc0[s_idx] * d[0];
        sb_dot[1] += sc1[s_idx] * d[1];
        sb_dot[2] += sc0[s_idx] * d[2];
        sb_dot[3] += sc1[s_idx] * d[3];
        const int xs_g0 = s_xsum[g][s_idx];
        const int xs_g1 = s_xsum[g + 8][s_idx];
        sb_min[0] += mn0[s_idx] * xs_g0;
        sb_min[1] += mn1[s_idx] * xs_g0;
        sb_min[2] += mn0[s_idx] * xs_g1;
        sb_min[3] += mn1[s_idx] * xs_g1;
      }
    }

    const float xd0 = s_xd[g];
    const float xd1 = s_xd[g + 8];
    acc[0] += xd0 * (dm0.x * float(sb_dot[0]) - dm0.y * float(sb_min[0]));
    acc[1] += xd0 * (dm1.x * float(sb_dot[1]) - dm1.y * float(sb_min[1]));
    acc[2] += xd1 * (dm0.x * float(sb_dot[2]) - dm0.y * float(sb_min[2]));
    acc[3] += xd1 * (dm1.x * float(sb_dot[3]) - dm1.y * float(sb_min[3]));
  }
}

// Stage 16 tokens' Q8_K superblock b into smem (128 threads = 4 warps).
template <typename Q8BatchPtrs>
__device__ __forceinline__ void stage_x_superblock_128(const Q8BatchPtrs& x, int n_tok, int b, int tid, int8_t s_xq[16][256],
                                                       int s_xsum[16][8], float s_xd[16]) {
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int idx = tid + pass * 128;
    const int tok = idx >> 4;  // 0..15
    const int u16 = idx & 15;  // 0..15
    if (tok < n_tok) {
      const block_q8_K& xb = x[tok][b];
      const uint32_t* src32 = reinterpret_cast<const uint32_t*>(xb.qs) + u16 * 4;
      reinterpret_cast<uint4*>(s_xq[tok])[u16] = make_uint4(src32[0], src32[1], src32[2], src32[3]);
      if (u16 < 8) {
        s_xsum[tok][u16] = int(xb.bsums[2 * u16]) + int(xb.bsums[2 * u16 + 1]);
      } else if (u16 == 8) {
        s_xd[tok] = xb.d;
      }
    } else {
      reinterpret_cast<uint4*>(s_xq[tok])[u16] = make_uint4(0, 0, 0, 0);
      if (u16 < 8)
        s_xsum[tok][u16] = 0;
      else if (u16 == 8)
        s_xd[tok] = 0.0f;
    }
  }
}

}  // namespace mma_multi

// Double-buffered cp.async multi-tile Split-K INT8 Tensor-Core GEMM for up to 16 decode tokens.
// TILES_PER_WARP n8 tiles per warp (4 warps/block -> 32*TILES_PER_WARP rows/block) maximizes
// W-to-X reuse; K_SPLITS > 1 (used when add_residual=true and N_BLOCKS is large) saturates SMs.
template <int N_BLOCKS, int K_SPLITS, int TILES_PER_WARP, typename BlockT, typename Q8BatchPtrs, typename OutBatchPtrs>
__global__ void __launch_bounds__(128)
    cuda_gemm_q8_m16_kernel(const BlockT* __restrict__ W, Q8BatchPtrs x, OutBatchPtrs out, int n_rows, int n_tok, bool add_residual) {
  constexpr int WARPS = 4;
  constexpr int BLOCK_ROWS = WARPS * TILES_PER_WARP * 8;
  __shared__ __align__(16) int8_t s_xq[2][16][256];
  __shared__ int s_xsum[2][16][8];
  __shared__ float s_xd[2][16];
  __shared__ __align__(16) BlockT s_w[2][WARPS][8];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r_base = blockIdx.x * BLOCK_ROWS + warp * (TILES_PER_WARP * 8);
  const int ks = blockIdx.y;
  const int b_per = (N_BLOCKS + K_SPLITS - 1) / K_SPLITS;
  const int b_lo = ks * b_per;
  const int b_hi = min(N_BLOCKS, b_lo + b_per);
  if (b_lo >= b_hi) return;

  mma_multi::stage_x_superblock_128(x, n_tok, b_lo, tid, s_xq[0], s_xsum[0], s_xd[0]);
  if (r_base < n_rows) mma_multi::load_w8_smem_async(s_w[0][warp], W, r_base, n_rows, b_lo, N_BLOCKS, lane);
  mma_multi::cp_async_commit();

  float acc[TILES_PER_WARP][4];
#pragma unroll
  for (int ti = 0; ti < TILES_PER_WARP; ++ti) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;

  int w_stage = 0;
  for (int b = b_lo; b < b_hi; ++b) {
    const int cur_x = (b - b_lo) & 1;
    const int nxt_x = cur_x ^ 1;
#pragma unroll
    for (int ti = 0; ti < TILES_PER_WARP; ++ti) {
      const int cur_w = w_stage;
      const int nxt_w = w_stage ^ 1;
      const bool last_tile = (ti + 1 == TILES_PER_WARP);
      const bool has_next = !last_tile || (b + 1 < b_hi);
      if (has_next) {
        const int nb = last_tile ? (b + 1) : b;
        const int nr = r_base + (last_tile ? 0 : (ti + 1) * 8);
        if (last_tile) mma_multi::stage_x_superblock_128(x, n_tok, nb, tid, s_xq[nxt_x], s_xsum[nxt_x], s_xd[nxt_x]);
        if (nr < n_rows) mma_multi::load_w8_smem_async(s_w[nxt_w][warp], W, nr, n_rows, nb, N_BLOCKS, lane);
        mma_multi::cp_async_commit();
        mma_multi::cp_async_wait<1>();
      } else {
        mma_multi::cp_async_wait<0>();
      }
      if (ti == 0) __syncthreads();
      const int r0 = r_base + ti * 8;
      if (r0 < n_rows) mma_multi::mma_superblock_8rows(s_w[cur_w][warp], s_xq[cur_x], s_xsum[cur_x], s_xd[cur_x], lane, acc[ti]);
      w_stage = nxt_w;
    }
    __syncthreads();
  }

  const int g = lane >> 2;
  const int t = lane & 3;
#pragma unroll
  for (int ti = 0; ti < TILES_PER_WARP; ++ti) {
    const int r0 = r_base + ti * 8;
    if (r0 >= n_rows) continue;
    const int row0 = r0 + 2 * t;
    const int row1 = r0 + 2 * t + 1;
    auto write_val = [&](int tok, int row, float v) {
      if (tok >= n_tok || row >= n_rows) return;
      if constexpr (K_SPLITS > 1) {
        atomicAdd(&out[tok][row], v);
      } else {
        out[tok][row] = add_residual ? out[tok][row] + v : v;
      }
    };
    write_val(g, row0, acc[ti][0]);
    write_val(g, row1, acc[ti][1]);
    write_val(g + 8, row0, acc[ti][2]);
    write_val(g + 8, row1, acc[ti][3]);
  }
}

// Double-buffered cp.async multi-tile Fused SiLU(gate) * up INT8 Tensor-Core GEMM for up to 16 tokens.
// 2 n8 tiles (16 neurons) per warp x 4 warps = 64 neurons/block (4 weight tiles per X stage!).
template <int N_BLOCKS, typename Q8BatchPtrs, typename OutBatchPtrs>
__global__ void __launch_bounds__(128) cuda_ffn_silu_mul_m16_kernel(const block_qw* __restrict__ w_gate, const block_qw* __restrict__ w_up,
                                                                    Q8BatchPtrs x, OutBatchPtrs mid, int n_rows, int n_tok) {
  constexpr int WARPS = 4;
  constexpr int TILES = 2;
  constexpr int BLOCK_ROWS = WARPS * TILES * 8;
  __shared__ __align__(16) int8_t s_xq[2][16][256];
  __shared__ int s_xsum[2][16][8];
  __shared__ float s_xd[2][16];
  __shared__ __align__(16) block_qw s_w[2][WARPS][8];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r_base = blockIdx.x * BLOCK_ROWS + warp * (TILES * 8);

  // Prologue: x[0] + gate tile 0
  mma_multi::stage_x_superblock_128(x, n_tok, 0, tid, s_xq[0], s_xsum[0], s_xd[0]);
  if (r_base < n_rows) mma_multi::load_w8_smem_async(s_w[0][warp], w_gate, r_base, n_rows, 0, N_BLOCKS, lane);
  mma_multi::cp_async_commit();

  float ag[TILES][4] = {};
  float au[TILES][4] = {};
  int w_stage = 0;

  for (int b = 0; b < N_BLOCKS; ++b) {
    const int cur_x = b & 1;
    const int nxt_x = cur_x ^ 1;
    // 4 sub-steps per superblock: (gate t=0), (up t=0), (gate t=1), (up t=1)
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int cur_w = w_stage;
      const int nxt_w = w_stage ^ 1;
      const int ti = step >> 1;
      const bool is_up = (step & 1) != 0;
      const bool last_step = (step == 3);
      const bool has_next = !last_step || (b + 1 < N_BLOCKS);
      if (has_next) {
        const int nstep = last_step ? 0 : (step + 1);
        const int nb = last_step ? (b + 1) : b;
        const int nti = nstep >> 1;
        const bool nis_up = (nstep & 1) != 0;
        const int nr = r_base + nti * 8;
        if (last_step) mma_multi::stage_x_superblock_128(x, n_tok, nb, tid, s_xq[nxt_x], s_xsum[nxt_x], s_xd[nxt_x]);
        if (nr < n_rows) mma_multi::load_w8_smem_async(s_w[nxt_w][warp], nis_up ? w_up : w_gate, nr, n_rows, nb, N_BLOCKS, lane);
        mma_multi::cp_async_commit();
        mma_multi::cp_async_wait<1>();
      } else {
        mma_multi::cp_async_wait<0>();
      }
      if (step == 0) __syncthreads();
      const int r0 = r_base + ti * 8;
      if (r0 < n_rows) {
        mma_multi::mma_superblock_8rows(s_w[cur_w][warp], s_xq[cur_x], s_xsum[cur_x], s_xd[cur_x], lane, is_up ? au[ti] : ag[ti]);
      }
      w_stage = nxt_w;
    }
    __syncthreads();
  }

  const int g = lane >> 2;
  const int t = lane & 3;
  auto silu_mul = [](float gv, float uv) { return (gv / (1.0f + expf(-gv))) * uv; };
#pragma unroll
  for (int ti = 0; ti < TILES; ++ti) {
    const int r0 = r_base + ti * 8;
    if (r0 >= n_rows) continue;
    const int row0 = r0 + 2 * t;
    const int row1 = r0 + 2 * t + 1;
    if (g < n_tok) {
      if (row0 < n_rows) mid[g][row0] = silu_mul(ag[ti][0], au[ti][0]);
      if (row1 < n_rows) mid[g][row1] = silu_mul(ag[ti][1], au[ti][1]);
    }
    if (g + 8 < n_tok) {
      if (row0 < n_rows) mid[g + 8][row0] = silu_mul(ag[ti][2], au[ti][2]);
      if (row1 < n_rows) mid[g + 8][row1] = silu_mul(ag[ti][3], au[ti][3]);
    }
  }
}

}  // namespace qwen38
