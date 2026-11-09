#pragma once
#include <cuda_fp16.h>
#include <mma.h>

#include "include/qwen38_common.hpp"

// Prefill GEMM: C[t][n] = sum_k X[t][k] * W[n][k] for a batch of tokens, with W kept in
// Q4_K/Q5_K and dequantized tile by tile into shared memory, then multiplied on tensor
// cores in fp16 with fp32 accumulation. Decode reads each weight once per token;
// here one weight read serves the whole batch.
//
// Block: 64 weight rows x 128 tokens, K walked in steps of 64 (one quarter of a
// superblock). 8 warps, each owning a 32-token x 32-row block of the output.

namespace qwen38 {

enum class GemmEpilogue {
  StoreF32,    // out[t*ldo + n] = acc
  AddF32,      // out[t*ldo + n] += acc          (residual add)
  SiluMulF16,  // out_h[t*ldo + n] = silu(acc) * acc2   (needs a second weight)
};

// Where the quantized rows live. Standard layout: row n holds the K values of output n,
// quantized along K. Transposed layout (cold FFN down_proj): row k holds the N values
// of input k, quantized along N.
template <class B>
struct QwMatrixOf {
  const B* rows;
  int row_stride_blocks;  // blocks between consecutive rows
};
using QwMatrix = QwMatrixOf<block_qw>;

namespace gemm_detail {

constexpr int kBN = 64;
constexpr int kBT = 128;
constexpr int kBK = 64;
constexpr int kLd = kBK + 8;  // smem leading dimension in halves, keeps rows 16-byte aligned

// Dequantizes the 64-wide K slice `jj` of superblock `blk` for 8-value groups. Each
// thread handles 8 low and 8 high values of one row (g selects the 8-byte group).
template <class B>
__device__ __forceinline__ void dequant_group(const B& b, int jj, int g, float lo[8], float hi[8]) {
  const float d = __half2float(__ushort_as_half(b.d));
  const float dmin = __half2float(__ushort_as_half(b.dmin));
  const int is = 2 * jj;
  uint8_t sc1, m1, sc2, m2;
  if (is < 4) {
    sc1 = b.scales[is] & 63;
    m1 = b.scales[is + 4] & 63;
    sc2 = b.scales[is + 1] & 63;
    m2 = b.scales[is + 5] & 63;
  } else {
    sc1 = (b.scales[is + 4] & 0xF) | ((b.scales[is - 4] >> 6) << 4);
    m1 = (b.scales[is + 4] >> 4) | ((b.scales[is - 0] >> 6) << 4);
    sc2 = (b.scales[is + 5] & 0xF) | ((b.scales[is - 3] >> 6) << 4);
    m2 = (b.scales[is + 5] >> 4) | ((b.scales[is + 1] >> 6) << 4);
  }
  const uint8_t* ql = b.qs + jj * 32 + g * 8;
  const float a1 = d * sc1, b1 = dmin * m1, a2 = d * sc2, b2 = dmin * m2;
  if constexpr (kHasHighBit<B>) {
    const uint8_t u1 = 1 << (2 * jj), u2 = 2 << (2 * jj);
    const uint8_t* qh = b.qh + g * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int lo_q = (ql[i] & 0xF) + ((qh[i] & u1) ? 16 : 0);
      const int hi_q = (ql[i] >> 4) + ((qh[i] & u2) ? 16 : 0);
      lo[i] = a1 * lo_q - b1;
      hi[i] = a2 * hi_q - b2;
    }
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      lo[i] = a1 * (ql[i] & 0xF) - b1;
      hi[i] = a2 * (ql[i] >> 4) - b2;
    }
  }
}

// Loads the 64x64 weight tile for K step `kk` into smem as w_s[n_local][k_local].
template <bool TRANSPOSED, class B>
__device__ __forceinline__ void load_w_tile(const QwMatrixOf<B>& w, int n0, int kk, int n_rows, __half* w_s) {
  const int r = threadIdx.x / 4;
  const int g = threadIdx.x % 4;
  int row, blk, jj;
  bool valid;
  if (TRANSPOSED) {
    row = kk * kBK + r;  // input index k
    blk = n0 / QK_K;
    jj = (n0 % QK_K) / kBK;
    valid = true;
  } else {
    row = n0 + r;  // output index n
    blk = kk / 4;
    jj = kk % 4;
    valid = row < n_rows;
  }
  float lo[8] = {0}, hi[8] = {0};
  if (valid) dequant_group(w.rows[(size_t)row * w.row_stride_blocks + blk], jj, g, lo, hi);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (TRANSPOSED) {
      w_s[(g * 8 + i) * kLd + r] = __float2half(lo[i]);
      w_s[(32 + g * 8 + i) * kLd + r] = __float2half(hi[i]);
    } else {
      w_s[r * kLd + g * 8 + i] = __float2half(lo[i]);
      w_s[r * kLd + 32 + g * 8 + i] = __float2half(hi[i]);
    }
  }
}

}  // namespace gemm_detail

// x: [n_tokens][ldx] fp16, first K columns used. w (and w2 when EPI is SiluMulF16): the weight(s) producing the
// n_rows outputs. TRANSPOSED selects the cold down_proj layout. out is float* for the F32
// epilogues and __half* for SiluMulF16.
template <GemmEpilogue EPI, bool TRANSPOSED, class B>
__global__ void __launch_bounds__(256) cuda_gemm_qw_kernel(const __half* __restrict__ x, int ldx, int K, int n_tokens, QwMatrixOf<B> w,
                                                           QwMatrixOf<B> w2, int n_rows, void* out, int ldo) {
  using namespace gemm_detail;
  constexpr bool DUAL = EPI == GemmEpilogue::SiluMulF16;
  extern __shared__ __align__(128) __half smem[];
  __half* x_s = smem;             // [kBT][kLd]
  __half* w_s = x_s + kBT * kLd;  // [kBN][kLd]
  __half* w2_s = w_s + (DUAL ? kBN * kLd : 0);

  const int n0 = blockIdx.x * kBN;
  const int t0 = blockIdx.y * kBT;
  const int warp = threadIdx.x / 32;
  const int wt = warp / 2;  // token quarter
  const int wr = warp % 2;  // row half

  using namespace nvcuda;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc2[DUAL ? 2 : 1][DUAL ? 2 : 1];
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.0f);
  if constexpr (DUAL) {
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc2[i][j], 0.0f);
  }

  const int k_steps = K / kBK;
  for (int kk = 0; kk < k_steps; ++kk) {
    // X tile: 128 tokens x 64 halves, 8 halves per thread-load.
    for (int idx = threadIdx.x; idx < kBT * (kBK / 8); idx += 256) {
      const int tr = idx / (kBK / 8), tc = (idx % (kBK / 8)) * 8;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (t0 + tr < n_tokens) v = *reinterpret_cast<const uint4*>(x + (size_t)(t0 + tr) * ldx + kk * kBK + tc);
      *reinterpret_cast<uint4*>(x_s + tr * kLd + tc) = v;
    }
    load_w_tile<TRANSPOSED>(w, n0, kk, n_rows, w_s);
    if constexpr (DUAL) load_w_tile<TRANSPOSED>(w2, n0, kk, n_rows, w2_s);
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < kBK / 16; ++ks) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b[2];
      wmma::load_matrix_sync(a[0], x_s + (wt * 32 + 0) * kLd + ks * 16, kLd);
      wmma::load_matrix_sync(a[1], x_s + (wt * 32 + 16) * kLd + ks * 16, kLd);
      wmma::load_matrix_sync(b[0], w_s + (wr * 32 + 0) * kLd + ks * 16, kLd);
      wmma::load_matrix_sync(b[1], w_s + (wr * 32 + 16) * kLd + ks * 16, kLd);
      for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
      if constexpr (DUAL) {
        wmma::load_matrix_sync(b[0], w2_s + (wr * 32 + 0) * kLd + ks * 16, kLd);
        wmma::load_matrix_sync(b[1], w2_s + (wr * 32 + 16) * kLd + ks * 16, kLd);
        for (int i = 0; i < 2; ++i)
          for (int j = 0; j < 2; ++j) wmma::mma_sync(acc2[i][j], a[i], b[j], acc2[i][j]);
      }
    }
    __syncthreads();
  }

  // Epilogue: stage each 16x16 fragment through smem so a warp writes coalesced rows.
  float* stage = reinterpret_cast<float*>(smem) + warp * 2 * 256;
  const int lane = threadIdx.x % 32;
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      wmma::store_matrix_sync(stage, acc[i][j], 16, wmma::mem_row_major);
      if constexpr (DUAL) wmma::store_matrix_sync(stage + 256, acc2[i][j], 16, wmma::mem_row_major);
      __syncwarp();
      for (int e = lane; e < 256; e += 32) {
        const int tr = e / 16, tc = e % 16;
        const int t = t0 + wt * 32 + i * 16 + tr;
        const int n = n0 + wr * 32 + j * 16 + tc;
        if (t >= n_tokens || n >= n_rows) continue;
        const float v = stage[e];
        if constexpr (EPI == GemmEpilogue::StoreF32) {
          static_cast<float*>(out)[(size_t)t * ldo + n] = v;
        } else if constexpr (EPI == GemmEpilogue::AddF32) {
          static_cast<float*>(out)[(size_t)t * ldo + n] += v;
        } else {
          static_cast<__half*>(out)[(size_t)t * ldo + n] = __float2half((v / (1.0f + expf(-v))) * stage[256 + e]);
        }
      }
      __syncwarp();
    }
  }
}

// The epilogue reuses the tile buffers as 8 warps x 2 staged 16x16 fp32 fragments (16 KiB).
constexpr size_t gemm_smem_bytes(bool dual) {
  return (size_t)(gemm_detail::kBT + gemm_detail::kBN * (dual ? 2 : 1)) * gemm_detail::kLd * sizeof(__half);
}

// Host launcher. K must be a multiple of 64; x and ldx must keep rows 16-byte aligned.
template <GemmEpilogue EPI, bool TRANSPOSED, class B = block_qw>
void launch_gemm_qw(cudaStream_t stream, const __half* x, int ldx, int K, int n_tokens, const QwMatrixOf<B>& w, const QwMatrixOf<B>& w2,
                    int n_rows, void* out, int ldo) {
  constexpr bool DUAL = EPI == GemmEpilogue::SiluMulF16;
  const size_t smem = gemm_smem_bytes(DUAL);
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(cuda_gemm_qw_kernel<EPI, TRANSPOSED, B>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    configured = true;
  }
  const dim3 grid((n_rows + gemm_detail::kBN - 1) / gemm_detail::kBN, (n_tokens + gemm_detail::kBT - 1) / gemm_detail::kBT);
  cuda_gemm_qw_kernel<EPI, TRANSPOSED, B><<<grid, 256, smem, stream>>>(x, ldx, K, n_tokens, w, w2, n_rows, out, ldo);
}

}  // namespace qwen38
