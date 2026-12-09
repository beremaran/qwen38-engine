#pragma once
#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "include/qwen38_common.hpp"
#include "include/qwen38_kquant.cuh"

// Int8 prefill GEMM over Q4_K weights, with the activations quantized like decode's Q8_K
// (one scale per 256 values, round to nearest, |q| <= 127). It computes the decode dot product
// per 256-value superblock, xd * (d * sum_s sc_s * dot_s - dmin * sum_s m_s * xsum_s), for a
// whole batch of tokens:
//   - dot_s, the integer dot of one 32-value sub-block, comes from one int8 tensor-core MMA
//     (m16n8k32), which runs at twice the fp16 rate;
//   - sum_s sc_s * dot_s accumulates exactly in int32 and is scaled into fp32 once per superblock;
//   - the min term, dmin * sum_s m_s * (xd * xsum_s), is one fp16 tensor-core MMA per superblock with
//     fp32 accumulation: m_s is exact in fp16 and xd * xsum_s goes in as an fp16 hi + lo pair
//     (about 22 bits), so it is as exact as fp32 FMAs, without their 4 FMA-pipe ops per MMA.
// Weights are in the standard layout (row n holds the K values of output n, quantized along K).

namespace qwen38 {

enum class GemmEpilogue {
  StoreF32,    // out[t*ldo + n] = acc
  AddF32,      // out[t*ldo + n] += acc          (residual add)
  SiluMulF16,  // out_h[t*ldo + n] = silu(acc) * acc2   (needs a second weight)
};

// Where the quantized rows live: row n holds the K values of output n, quantized along K.
struct QwMatrix {
  const block_qw* rows;
  int row_stride_blocks;  // blocks between consecutive rows
};

// Activations for the int8 GEMM: q[t][k], d[t][k / 256] (scale), and per superblock b the 8
// sub-block min factors f_s = d * (sum of q over sub-block s) as fp16 pairs: f[t][16 b + s] = hi,
// f[t][16 b + 8 + s] = lo, with hi + lo = f_s to about 22 bits. ld: values per row, a multiple of 256.
struct XQ {
  int8_t* q;
  float* d;
  __half* f;
  int ld;
};

namespace q8_detail {

constexpr int kBT = 128;  // tokens per block
constexpr int kBW = 128;  // staged weight rows per block
constexpr int kBK = 128;  // K values (= bytes) per step: half a superblock, 4 sub-blocks
constexpr int kSub = kBK / 32;
constexpr int kThreads = 256;
constexpr int kWarpTokens = 64;  // 2 x 4 warps of 64 tokens x 32 staged rows
constexpr int kMT = kWarpTokens / 16;
constexpr int kNT = 4;

// Raw weight rows in shared memory, one per staged row and step: the block header (16 bytes),
// for Q5_K the 32 qh bytes, then the step's 64 qs bytes (chunks 2h, 2h+1 of the superblock).
constexpr int kRowHead = kHasHighBit<block_qw> ? 48 : 16;
constexpr int kRowBytes = kRowHead + 64;
constexpr int kStages = kHasHighBit<block_qw> ? 2 : 3;

// One ring stage, in bytes: what cp.async brings for a step. The int8 X tile has 128-byte rows
// with the 16-byte chunks XOR-swizzled by row % 8, so ldmatrix is conflict-free. xf covers the
// superblock and is filled on its first (even) step only.
constexpr int kOffXq = 0;
constexpr int kOffXf = kOffXq + kBT * kBK;  // [kBT][16] half: the superblock's f (hi, lo)
constexpr int kOffXd = kOffXf + kBT * 32;   // [kBT] float
constexpr int kOffWr = kOffXd + kBT * 4;    // [kBW][kRowBytes] raw weight rows
constexpr int kStageBytes = kOffWr + kBW * kRowBytes;

// Scales decoded from the raw headers, double buffered (step kk uses buffer kk % 2).
constexpr int kOffSc = 0;                    // [kBW][kSub] uint8: the step's 4 sub-block scales
constexpr int kOffMi = kOffSc + kBW * kSub;  // [kBW][8] uint8: the superblock's mins (even steps)
constexpr int kOffWd = kOffMi + kBW * 8;     // [kBW] float: d
constexpr int kOffWdm = kOffWd + kBW * 4;    // [kBW] float: dmin
constexpr int kDecBytes = kOffWdm + kBW * 4;

constexpr int kSmemBytes = kStages * kStageBytes + 2 * kDecBytes;
static_assert(kSmemBytes <= 101376, "fits the 99 KiB opt-in shared memory");
static_assert(kStageBytes % 16 == 0 && kDecBytes % 16 == 0, "16-byte aligned");

__device__ __forceinline__ int swz(int row, int byte) {
  return row * kBK + ((((byte >> 4) ^ row) & 7) << 4) + (byte & 15);
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool valid) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(a), "l"(src), "r"(valid ? 16 : 0));
}

__device__ __forceinline__ void cp_async4(void* dst, const void* src, bool valid) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(a), "l"(src), "r"(valid ? 4 : 0));
}

// Issues step kk's loads into a ring stage and commits them as one group. Zero-filled past the
// last token and the last row. DUAL: staged rows [0, 64) are w (gate), [64, 128) the same
// outputs of w2 (up).
template <bool DUAL>
__device__ __forceinline__ void issue_step(const XQ& x, const QwMatrix& w, const QwMatrix& w2, int t0, int n0, int kk, int n_tokens,
                                           int n_rows, int split, int k_split, uint8_t* stage) {
  const int tid = threadIdx.x;
#pragma unroll
  for (int it = 0; it < kBT * (kBK / 16) / kThreads; ++it) {
    const int idx = tid + it * kThreads;
    const int tr = idx / (kBK / 16), c = idx % (kBK / 16);
    const bool valid = t0 + tr < n_tokens;
    cp_async16(stage + kOffXq + swz(tr, c * 16), valid ? x.q + (size_t)(t0 + tr) * x.ld + kk * kBK + c * 16 : x.q, valid);
  }
  if (kk % 2 == 0) {  // the superblock's f: 32 bytes per token
    const int tr = tid / 2, c = tid % 2;
    const bool valid = t0 + tr < n_tokens;
    cp_async16(stage + kOffXf + tr * 32 + c * 16, valid ? x.f + (size_t)(t0 + tr) * (x.ld / 16) + (kk / 2) * 16 + c * 8 : x.f, valid);
  }
  if (tid < kBT) {
    const bool valid = t0 + tid < n_tokens;
    cp_async4(stage + kOffXd + tid * 4, valid ? x.d + (size_t)(t0 + tid) * (x.ld / QK_K) + kk / 2 : x.d, valid);
  }
  constexpr int kChunks = kRowBytes / 16;  // header + 4 qs
#pragma unroll 1
  for (int i = tid; i < kBW * kChunks; i += kThreads) {
    const int r = i / kChunks, c = i % kChunks;
    const int out_row = n0 + (DUAL ? r % (kBW / 2) : r);
    // DUAL: the second half of the staged rows is w2. Otherwise rows >= split, or superblocks
    // >= k_split along K, are w2's.
    const bool k_second = !DUAL && kk / 2 >= k_split;
    const bool second = DUAL ? r >= kBW / 2 : (out_row >= split || k_second);
    const QwMatrix& m = second ? w2 : w;
    const int row = DUAL || out_row < split ? out_row : out_row - split;
    const int sb = k_second ? kk / 2 - k_split : kk / 2;
    const bool valid = out_row < n_rows;
    const uint8_t* blk = reinterpret_cast<const uint8_t*>(valid ? &m.rows[(size_t)row * m.row_stride_blocks + sb] : m.rows);
    // Byte offset in the block: the header (+ optional qh) as it is, then this step's half of qs.
    const int off = c * 16 < kRowHead ? c * 16 : (int)offsetof(block_qw, qs) + (kk % 2) * 64 + (c * 16 - kRowHead);
    cp_async16(stage + kOffWr + r * kRowBytes + c * 16, blk + off, valid);
  }
  asm volatile("cp.async.commit_group;\n" ::);
}

// Decodes step kk's scales (and on even steps the superblock's mins) from the raw headers.
// Thread -> staged row tid / 2, chunk 2 * (kk % 2) + tid % 2.
__device__ __forceinline__ void decode_step(const uint8_t* stage, int kk, uint8_t* dec) {
  const int r = threadIdx.x / 2, part = threadIdx.x % 2;
  const uint4 head = *reinterpret_cast<const uint4*>(stage + kOffWr + r * kRowBytes);
  uint32_t sc1, m1, sc2, m2;
  chunk_scale_ints(head, 2 * (kk % 2) + part, sc1, m1, sc2, m2);
  *reinterpret_cast<uint16_t*>(dec + kOffSc + r * kSub + 2 * part) = (uint16_t)(sc1 | (sc2 << 8));
  const float2 dm = block_d_dmin(head);
  if (part == 0) reinterpret_cast<float*>(dec + kOffWd)[r] = dm.x;
  if (kk % 2 == 0) {
    uint32_t mins[4], unused;
    chunk_scale_ints(head, 2 * part, unused, mins[0], unused, mins[1]);
    chunk_scale_ints(head, 2 * part + 1, unused, mins[2], unused, mins[3]);
    *reinterpret_cast<uint32_t*>(dec + kOffMi + r * 8 + part * 4) = mins[0] | (mins[1] << 8) | (mins[2] << 16) | (mins[3] << 24);
    if (part == 0) reinterpret_cast<float*>(dec + kOffWdm)[r] = dm.y;
  }
}

// Bytes 2*sel and 2*sel + 1 of w as a half2 of the same small integers: each byte goes under the
// fp16 exponent of 1024 (exact for values below 1024), then 1024 is subtracted.
__device__ __forceinline__ uint32_t bytes_to_half2(uint32_t w, int sel) {
  const uint32_t bits = __byte_perm(w, 0, sel == 0 ? 0x4140 : 0x4342) | 0x64006400u;
  const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&bits), __float2half2_rn(1024.0f));
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t r[4], const uint8_t* p) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

// c = a * b, fp16 inputs, fp32 accumulate, K = 16 (fresh accumulator).
__device__ __forceinline__ void mma_f16_f32(float c[4], const uint32_t a[4], const uint32_t b[2]) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
      : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(0.0f));
}

__device__ __forceinline__ void mma_s8(int d[4], const uint32_t a[4], const uint32_t b[2]) {
  asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(0));
}

// Quantizes lane's 8 values (elements 8*lane..8*lane+7 of one 256 block) exactly like decode's
// warp_quantize_q8K_block, into token row t, superblock b of x.
__device__ __forceinline__ void warp_quantize_xq(const float v[8], const XQ& x, int t, int b, int lane) {
  float max_abs = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) max_abs = fmaxf(max_abs, fabsf(v[i]));
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) max_abs = fmaxf(max_abs, __shfl_xor_sync(0xffffffff, max_abs, offset));
  const float id = (max_abs > 0.0f) ? (127.0f / max_abs) : 0.0f;
  const float d = max_abs / 127.0f;
  int sum = 0;
  uint32_t packed[2] = {0, 0};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int q = max(-127, min(127, __float2int_rn(v[i] * id)));
    sum += q;
    packed[i / 4] |= (uint32_t)(uint8_t)(int8_t)q << (8 * (i % 4));
  }
  sum += __shfl_xor_sync(0xffffffff, sum, 1);
  sum += __shfl_xor_sync(0xffffffff, sum, 2);  // lanes 4s..4s+3 hold sub-block s
  *reinterpret_cast<uint2*>(x.q + (size_t)t * x.ld + b * QK_K + lane * 8) = make_uint2(packed[0], packed[1]);
  if (lane % 4 == 0) {
    const float f = d * (float)sum;
    const __half hi = __float2half_rn(f);
    __half* dst = x.f + (size_t)t * (x.ld / 16) + b * 16 + lane / 4;
    dst[0] = hi;
    dst[8] = __float2half_rn(f - __half2float(hi));
  }
  if (lane == 0) x.d[(size_t)t * (x.ld / QK_K) + b] = d;
}

}  // namespace q8_detail

// RMS norm of each token (x * rsqrt(mean(x^2) + eps) * (1 + w)), quantized into out at value
// column col_off (a multiple of 256). x is fp32, or bf16 (uint16_t). out_f, when non-null, also
// gets the fp32 normed rows [t][D_MODEL]. One block of 256 threads per token.
template <class T>
__global__ void __launch_bounds__(256) cuda_prefill_rmsnorm_q8_kernel(const T* __restrict__ d_x, const float* __restrict__ d_norm_w,
                                                                      float* __restrict__ out_f, XQ out, int col_off) {
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, uint16_t>, "fp32 or bf16 input");
  const auto load = [](T v) {
    if constexpr (std::is_same_v<T, float>)
      return v;
    else
      return __uint_as_float((uint32_t)v << 16);
  };
  // Warp w owns superblocks w, w + 8, ...; lane l their values 8l..8l+7. x is read once, into registers.
  constexpr int kPerWarp = (BLOCKS_PER_COL + 7) / 8;
  __shared__ float s_red[8];
  const int t = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const T* x = d_x + (size_t)t * D_MODEL;
  float v[kPerWarp][8];
  float ss = 0.0f;
#pragma unroll
  for (int m = 0; m < kPerWarp; ++m) {
    const int b = warp + 8 * m;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[m][i] = b < BLOCKS_PER_COL ? load(x[b * QK_K + lane * 8 + i]) : 0.0f;
      ss += v[m][i] * v[m][i];
    }
  }
  for (int offset = 16; offset > 0; offset >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, offset);
  if (lane == 0) s_red[warp] = ss;
  __syncthreads();
  float total = 0.0f;
  for (int w = 0; w < 8; ++w) total += s_red[w];
  const float inv_rms = rsqrtf(total / (float)D_MODEL + RMS_NORM_EPS);
#pragma unroll
  for (int m = 0; m < kPerWarp; ++m) {
    const int b = warp + 8 * m;
    if (b >= BLOCKS_PER_COL) break;
    const int k0 = b * QK_K + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[m][i] = v[m][i] * inv_rms * (1.0f + d_norm_w[k0 + i]);
    if (out_f) {
      float4* o = reinterpret_cast<float4*>(out_f + (size_t)t * D_MODEL + k0);
      o[0] = make_float4(v[m][0], v[m][1], v[m][2], v[m][3]);
      o[1] = make_float4(v[m][4], v[m][5], v[m][6], v[m][7]);
    }
    q8_detail::warp_quantize_xq(v[m], out, t, col_off / QK_K + b, lane);
  }
}

// DeltaNet output: per-head RMS norm of the recurrence output o (in the V slots of qkv), times
// norm_w and SiLU(z), quantized for the out_proj GEMM. One block of 256 threads per token and head
// pair: the pair's 256 values are one superblock. Grid (DELTANET_V_HEADS / 2, tokens).
static __global__ void __launch_bounds__(256)
    cuda_prefill_deltanet_out_q8_kernel(const float* __restrict__ d_qkv, const float* __restrict__ d_z, const float* __restrict__ d_norm_w,
                                        XQ out) {
  __shared__ float s_red[8];
  __shared__ float s_v[QK_K];
  const int pair = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int c = pair * QK_K + tid;  // column in [0, DELTANET_Z_DIM): head c / 128, dim c % 128
  const float o = d_qkv[(size_t)t * DELTANET_QKV_DIM + 4096 + c];
  float ss = o * o;
  for (int offset = 16; offset > 0; offset >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, offset);
  if (lane == 0) s_red[warp] = ss;
  __syncthreads();
  const int w0 = (tid / 128) * 4;  // the 4 warps of this thread's head
  const float sum = s_red[w0] + s_red[w0 + 1] + s_red[w0 + 2] + s_red[w0 + 3];
  const float scale = rsqrtf(sum / 128.0f + RMS_NORM_EPS);
  const float z = d_z[(size_t)t * DELTANET_Z_DIM + c];
  s_v[tid] = (o * scale * d_norm_w[tid % 128]) * (z / (1.0f + expf(-z)));
  __syncthreads();
  if (warp == 0) {
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = s_v[lane * 8 + i];
    q8_detail::warp_quantize_xq(v, out, t, pair, lane);
  }
}

// Quantizes fp16 rows src[t][0..K) (row stride lds) into out (ld K). Grid (ceil(K / 256 / 8), tokens), block 256.
static __global__ void __launch_bounds__(256) cuda_prefill_quantize_f16_kernel(const __half* __restrict__ src, int lds, int K, XQ out) {
  const int t = blockIdx.y, b = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (b * QK_K >= K) return;
  const uint4 raw = *reinterpret_cast<const uint4*>(src + (size_t)t * lds + b * QK_K + lane * 8);
  const __half2* h = reinterpret_cast<const __half2*>(&raw);
  float v[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __half22float2(h[i]);
    v[2 * i] = f.x;
    v[2 * i + 1] = f.y;
  }
  q8_detail::warp_quantize_xq(v, out, t, b, lane);
}

inline void launch_quantize_f16(cudaStream_t s, const __half* src, int lds, int K, int n_tokens, XQ out) {
  cuda_prefill_quantize_f16_kernel<<<dim3((K / QK_K + 7) / 8, n_tokens), 256, 0, s>>>(src, lds, K, out);
}

// out[t][n] (see GemmEpilogue) = sum over k < K of x[t][k] * w[n][k]. K must be a multiple
// of 256 and x.ld >= K; n_rows and ldo even. Launch through launch_gemm_q8.
template <GemmEpilogue EPI>
__global__ void __launch_bounds__(q8_detail::kThreads, 1)
    cuda_gemm_q8_kernel(XQ x, int K, int n_tokens, QwMatrix w, QwMatrix w2, int n_rows, int split, int k_split, void* out, int ldo) {
  using namespace q8_detail;
  constexpr bool DUAL = EPI == GemmEpilogue::SiluMulF16;
  constexpr int kBN = DUAL ? kBW / 2 : kBW;
  constexpr int S = kStages;
  extern __shared__ __align__(128) uint8_t smem_q8[];
  uint8_t* const dec0 = smem_q8 + S * kStageBytes;
  const auto ring = [&](int kk) { return smem_q8 + (kk % S) * kStageBytes; };
  const auto dec = [&](int kk) { return dec0 + (kk % 2) * kDecBytes; };

  const int t0 = blockIdx.x * kBT;
  const int n0 = blockIdx.y * kBN;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int wt = warp / 4;  // token half: 64 tokens
  const int wr = warp % 4;  // staged-row quarter: 32 rows (16 gate + 16 up when DUAL)

  // First staged row of this warp's 8-row n-tile j, and this thread's column e (0, 1) in it.
  const auto tile_row = [&](int j) { return DUAL ? (j / 2) * (kBW / 2) + wr * 16 + (j % 2) * 8 : wr * 32 + j * 8; };
  const auto staged_row = [&](int j, int e) { return tile_row(j) + 2 * (lane % 4) + e; };
  // Local token of this thread's row half hr (0, 1) in m-tile i.
  const auto local_token = [&](int i, int hr) { return wt * kWarpTokens + i * 16 + lane / 4 + hr * 8; };

  float acc[kMT][kNT][4];
  int isum[kMT][kNT][4];
#pragma unroll
  for (int i = 0; i < kMT; ++i)
#pragma unroll
    for (int j = 0; j < kNT; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        acc[i][j][e] = 0.0f;
        isum[i][j][e] = 0;
      }

  // Pipeline: step kk + S - 1 loads while step kk computes; every iteration commits one group
  // (possibly empty), so "all but S - 2 groups done" means step kk + 1 has arrived.
  const int k_steps = K / kBK;
  for (int st = 0; st < S - 1; ++st) {
    if (st < k_steps)
      issue_step<DUAL>(x, w, w2, t0, n0, st, n_tokens, n_rows, split, k_split, ring(st));
    else
      asm volatile("cp.async.commit_group;\n" ::);
  }
  asm volatile("cp.async.wait_group %0;\n" ::"n"(S - 2));
  __syncthreads();
  decode_step(ring(0), 0, dec(0));
  __syncthreads();

  for (int kk = 0; kk < k_steps; ++kk) {
    if (kk + S - 1 < k_steps)
      issue_step<DUAL>(x, w, w2, t0, n0, kk + S - 1, n_tokens, n_rows, split, k_split, ring(kk + S - 1));
    else
      asm volatile("cp.async.commit_group;\n" ::);
    const uint8_t* stage = ring(kk);
    const uint8_t* d = dec(kk);

    uint32_t sc[kNT][2];  // 4 sub-block scales (bytes) of each of the thread's rows
#pragma unroll
    for (int j = 0; j < kNT; ++j)
#pragma unroll
      for (int e = 0; e < 2; ++e) sc[j][e] = *reinterpret_cast<const uint32_t*>(d + kOffSc + staged_row(j, e) * kSub);

#pragma unroll
    for (int c = 0; c < 2; ++c) {  // local chunk: sub-blocks 2c (low nibbles) and 2c + 1 (high)
      uint32_t a[2][kMT][4];
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int i = 0; i < kMT; ++i)
          ldmatrix_x4(a[h][i], stage + kOffXq + swz(wt * kWarpTokens + i * 16 + lane % 16, (2 * c + h) * 32 + (lane / 16) * 16));
#pragma unroll
      for (int j = 0; j < kNT; ++j) {
        // B fragment: row lane/4 of the n-tile, k = 4*(lane%4) .. +3 and 16 + that, from the raw qs.
        const uint8_t* wrow = stage + kOffWr + (tile_row(j) + lane / 4) * kRowBytes;
        const uint32_t q0 = *reinterpret_cast<const uint32_t*>(wrow + kRowHead + c * 32 + 4 * (lane % 4));
        const uint32_t q1 = *reinterpret_cast<const uint32_t*>(wrow + kRowHead + c * 32 + 16 + 4 * (lane % 4));
        uint32_t blo[2] = {q0 & 0x0F0F0F0Fu, q1 & 0x0F0F0F0Fu};
        uint32_t bhi[2] = {(q0 >> 4) & 0x0F0F0F0Fu, (q1 >> 4) & 0x0F0F0F0Fu};
        if constexpr (kHasHighBit<block_qw>) {
          const uint32_t qh0 = *reinterpret_cast<const uint32_t*>(wrow + 16 + 4 * (lane % 4));
          const uint32_t qh1 = *reinterpret_cast<const uint32_t*>(wrow + 16 + 16 + 4 * (lane % 4));
          const int sh_lo = 4 * (kk % 2) + 2 * c;
          const int sh_hi = sh_lo + 1;
          blo[0] |= ((qh0 >> sh_lo) & 0x01010101u) << 4;
          blo[1] |= ((qh1 >> sh_lo) & 0x01010101u) << 4;
          bhi[0] |= ((qh0 >> sh_hi) & 0x01010101u) << 4;
          bhi[1] |= ((qh1 >> sh_hi) & 0x01010101u) << 4;
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int s = 2 * c + h;
          const int sc0 = (sc[j][0] >> (8 * s)) & 0xFF, sc1 = (sc[j][1] >> (8 * s)) & 0xFF;
#pragma unroll
          for (int i = 0; i < kMT; ++i) {
            int dot[4];
            mma_s8(dot, a[h][i], h ? bhi : blo);
            isum[i][j][0] += dot[0] * sc0;
            isum[i][j][1] += dot[1] * sc1;
            isum[i][j][2] += dot[2] * sc0;
            isum[i][j][3] += dot[3] * sc1;
          }
        }
      }
    }

    // First step of a superblock: its mins. C[t][n] = sum_s f_s[t] * m_s[n] over 8 sub-blocks x
    // (hi, lo) = K 16, then acc -= dmin[n] * C.
    if (kk % 2 == 0) {
#pragma unroll
      for (int j = 0; j < kNT; ++j) {
        const uint32_t mw = *reinterpret_cast<const uint32_t*>(d + kOffMi + (tile_row(j) + lane / 4) * 8 + (lane % 4 / 2) * 4);
        const uint32_t bm = bytes_to_half2(mw, lane % 2);  // m of sub-blocks 2*(lane%4), +1 of row lane/4
        const uint32_t b2[2] = {bm, bm};                   // k 8..15 (the lo halves) have the same m
        const float dmin0 = reinterpret_cast<const float*>(d + kOffWdm)[staged_row(j, 0)];
        const float dmin1 = reinterpret_cast<const float*>(d + kOffWdm)[staged_row(j, 1)];
#pragma unroll
        for (int i = 0; i < kMT; ++i) {
          const uint8_t* xf = stage + kOffXf + local_token(i, 0) * 32 + (lane % 4) * 4;
          const uint32_t af[4] = {*reinterpret_cast<const uint32_t*>(xf), *reinterpret_cast<const uint32_t*>(xf + 8 * 32),
                                  *reinterpret_cast<const uint32_t*>(xf + 16), *reinterpret_cast<const uint32_t*>(xf + 8 * 32 + 16)};
          float cm[4];
          mma_f16_f32(cm, af, b2);
          acc[i][j][0] -= dmin0 * cm[0];
          acc[i][j][1] -= dmin1 * cm[1];
          acc[i][j][2] -= dmin0 * cm[2];
          acc[i][j][3] -= dmin1 * cm[3];
        }
      }
    }

    // End of a superblock: scale the exact integer sums into fp32.
    if (kk % 2 == 1) {
      float wd[kNT][2];
#pragma unroll
      for (int j = 0; j < kNT; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) wd[j][e] = reinterpret_cast<const float*>(d + kOffWd)[staged_row(j, e)];
#pragma unroll
      for (int i = 0; i < kMT; ++i)
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
          const float xd = reinterpret_cast<const float*>(stage + kOffXd)[local_token(i, hr)];
#pragma unroll
          for (int j = 0; j < kNT; ++j)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              acc[i][j][2 * hr + e] += (float)isum[i][j][2 * hr + e] * (xd * wd[j][e]);
              isum[i][j][2 * hr + e] = 0;
            }
        }
    }

    asm volatile("cp.async.wait_group %0;\n" ::"n"(S - 2));
    __syncthreads();  // step kk + 1 has arrived; everyone is done with step kk's stage and scales
    if (kk + 1 < k_steps) decode_step(ring(kk + 1), kk + 1, dec(kk + 1));
    __syncthreads();
  }

  // Epilogue. Thread fragment: tokens (lane/4, lane/4 + 8) of each 16-token tile, columns
  // 2*(lane%4) and +1 of each 8-column tile. n_rows is even, so a column pair is all in or all out.
#pragma unroll
  for (int i = 0; i < kMT; ++i)
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const int t = t0 + local_token(i, hr);
      if (t >= n_tokens) continue;
#pragma unroll
      for (int j = 0; j < (DUAL ? kNT / 2 : kNT); ++j) {
        const int n = n0 + (DUAL ? wr * 16 : wr * 32) + j * 8 + 2 * (lane % 4);
        if (n >= n_rows) continue;
        const float v0 = acc[i][j][2 * hr], v1 = acc[i][j][2 * hr + 1];
        if constexpr (EPI == GemmEpilogue::StoreF32) {
          *reinterpret_cast<float2*>(static_cast<float*>(out) + (size_t)t * ldo + n) = make_float2(v0, v1);
        } else if constexpr (EPI == GemmEpilogue::AddF32) {
          float2* p = reinterpret_cast<float2*>(static_cast<float*>(out) + (size_t)t * ldo + n);
          const float2 o = *p;
          *p = make_float2(o.x + v0, o.y + v1);
        } else {
          const float u0 = acc[i][j + kNT / 2][2 * hr], u1 = acc[i][j + kNT / 2][2 * hr + 1];
          *reinterpret_cast<__half2*>(static_cast<__half*>(out) + (size_t)t * ldo + n) =
              __floats2half2_rn(v0 / (1.0f + __expf(-v0)) * u0, v1 / (1.0f + __expf(-v1)) * u1);
        }
      }
    }
}

// out[t][n] (see GemmEpilogue). SiluMulF16: w gate, w2 up. Otherwise rows n >= split come from w2
// (row n - split): two matrices with the same input in one launch; or, with k_split (in
// superblocks), w covers K up to k_split and w2 the rest: two matrices summed into one output.
template <GemmEpilogue EPI>
void launch_gemm_q8(cudaStream_t stream, const XQ& x, int K, int n_tokens, const QwMatrix& w, const QwMatrix& w2, int n_rows, void* out,
                    int ldo, int split = -1, int k_split = -1) {
  constexpr int kBN = EPI == GemmEpilogue::SiluMulF16 ? q8_detail::kBW / 2 : q8_detail::kBW;
  constexpr int kSmem = q8_detail::kSmemBytes;
  static uint32_t configured_mask = 0;
  int dev = 0;
  cudaGetDevice(&dev);
  if (!(configured_mask & (1u << dev))) {
    cudaFuncSetAttribute(cuda_gemm_q8_kernel<EPI>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
    configured_mask |= (1u << dev);
  }
  const dim3 grid((n_tokens + q8_detail::kBT - 1) / q8_detail::kBT, (n_rows + kBN - 1) / kBN);
  cuda_gemm_q8_kernel<EPI><<<grid, q8_detail::kThreads, kSmem, stream>>>(x, K, n_tokens, w, w2, n_rows, split < 0 ? n_rows : split,
                                                                         k_split < 0 ? K / QK_K : k_split, out, ldo);
}

// Prefill int8 Tensor-Core GEMM for block_q8_32 weights (1 fp16 scale per 32 int8 weights).
// Supports StoreF32 and AddF32 epilogues.
template <GemmEpilogue EPI>
__global__ void __launch_bounds__(q8_detail::kThreads, 1)
    cuda_gemm_q8_32_kernel(XQ x, int K, int n_tokens, const block_q8_32* __restrict__ W, int n_rows, float* __restrict__ out, int ldo) {
  using namespace q8_detail;
  constexpr int kRowBytes8 = 16 + 128;  // 16B scales (all 8 fp16) + 128B int8 (half superblock)
  constexpr int kChunks8 = kRowBytes8 / 16;
  constexpr int kOffXq8 = 0;
  constexpr int kOffXd8 = kOffXq8 + kBT * kBK;
  constexpr int kOffWr8 = kOffXd8 + kBT * 4;
  constexpr int kStageBytes8 = kOffWr8 + kBW * kRowBytes8;
  constexpr int kStages8 = 2;

  extern __shared__ uint8_t smem[];
  auto ring = [&](int st) { return smem + (st % kStages8) * kStageBytes8; };

  const int t0 = blockIdx.x * kBT, n0 = blockIdx.y * kBW;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int wt = warp / 4, wr = warp % 4;
  const int n_blocks = K / QK_K;

  const auto tile_row = [&](int j) { return wr * 32 + j * 8; };
  const auto staged_row = [&](int j, int e) { return tile_row(j) + 2 * (lane % 4) + e; };
  const auto local_token = [&](int i, int hr) { return wt * kWarpTokens + i * 16 + lane / 4 + hr * 8; };

  auto issue8 = [&](int kk, uint8_t* stage) {
#pragma unroll
    for (int it = 0; it < kBT * (kBK / 16) / kThreads; ++it) {
      const int idx = tid + it * kThreads;
      const int tr = idx / (kBK / 16), c = idx % (kBK / 16);
      const bool valid = t0 + tr < n_tokens;
      cp_async16(stage + kOffXq8 + swz(tr, c * 16), valid ? x.q + (size_t)(t0 + tr) * x.ld + kk * kBK + c * 16 : x.q, valid);
    }
    if (tid < kBT) {
      const bool valid = t0 + tid < n_tokens;
      cp_async4(stage + kOffXd8 + tid * 4, valid ? x.d + (size_t)(t0 + tid) * (x.ld / QK_K) + kk / 2 : x.d, valid);
    }
#pragma unroll 1
    for (int i = tid; i < kBW * kChunks8; i += kThreads) {
      const int r = i / kChunks8, c = i % kChunks8;
      const int out_row = n0 + r;
      const bool valid = out_row < n_rows;
      const uint8_t* blk = reinterpret_cast<const uint8_t*>(valid ? &W[(size_t)out_row * n_blocks + kk / 2] : W);
      const int off = c == 0 ? 0 : 16 + (kk % 2) * 128 + (c - 1) * 16;
      cp_async16(stage + kOffWr8 + r * kRowBytes8 + c * 16, blk + off, valid);
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };

  float acc[kMT][kNT][4];
#pragma unroll
  for (int i = 0; i < kMT; ++i)
#pragma unroll
    for (int j = 0; j < kNT; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

  const int k_steps = K / kBK;
  issue8(0, ring(0));
  asm volatile("cp.async.wait_group 0;\n" ::);
  __syncthreads();

  for (int kk = 0; kk < k_steps; ++kk) {
    if (kk + 1 < k_steps)
      issue8(kk + 1, ring(kk + 1));
    else
      asm volatile("cp.async.commit_group;\n" ::);
    const uint8_t* stage = ring(kk);
    const int sb_base = (kk % 2) * 4;

    float xd_t[kMT][2];
#pragma unroll
    for (int i = 0; i < kMT; ++i)
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) xd_t[i][hr] = reinterpret_cast<const float*>(stage + kOffXd8)[local_token(i, hr)];

#pragma unroll
    for (int s = 0; s < 4; ++s) {
      uint32_t a[kMT][4];
#pragma unroll
      for (int i = 0; i < kMT; ++i)
        ldmatrix_x4(a[i], stage + kOffXq8 + swz(wt * kWarpTokens + i * 16 + lane % 16, s * 32 + (lane / 16) * 16));
#pragma unroll
      for (int j = 0; j < kNT; ++j) {
        const uint8_t* wrow = stage + kOffWr8 + (tile_row(j) + lane / 4) * kRowBytes8;
        const uint32_t b_w[2] = {*reinterpret_cast<const uint32_t*>(wrow + 16 + s * 32 + 4 * (lane % 4)),
                                 *reinterpret_cast<const uint32_t*>(wrow + 16 + s * 32 + 16 + 4 * (lane % 4))};
        const __half* d0_ptr = reinterpret_cast<const __half*>(stage + kOffWr8 + staged_row(j, 0) * kRowBytes8);
        const __half* d1_ptr = reinterpret_cast<const __half*>(stage + kOffWr8 + staged_row(j, 1) * kRowBytes8);
        const float sc0 = __half2float(d0_ptr[sb_base + s]);
        const float sc1 = __half2float(d1_ptr[sb_base + s]);
#pragma unroll
        for (int i = 0; i < kMT; ++i) {
          int dot[4];
          mma_s8(dot, a[i], b_w);
          acc[i][j][0] += float(dot[0]) * (xd_t[i][0] * sc0);
          acc[i][j][1] += float(dot[1]) * (xd_t[i][0] * sc1);
          acc[i][j][2] += float(dot[2]) * (xd_t[i][1] * sc0);
          acc[i][j][3] += float(dot[3]) * (xd_t[i][1] * sc1);
        }
      }
    }

    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < kMT; ++i)
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const int t = t0 + local_token(i, hr);
      if (t >= n_tokens) continue;
#pragma unroll
      for (int j = 0; j < kNT; ++j) {
        const int n = n0 + wr * 32 + j * 8 + 2 * (lane % 4);
        if (n >= n_rows) continue;
        const float v0 = acc[i][j][2 * hr], v1 = acc[i][j][2 * hr + 1];
        if constexpr (EPI == GemmEpilogue::StoreF32) {
          *reinterpret_cast<float2*>(out + (size_t)t * ldo + n) = make_float2(v0, v1);
        } else {
          float2* p = reinterpret_cast<float2*>(out + (size_t)t * ldo + n);
          const float2 o = *p;
          *p = make_float2(o.x + v0, o.y + v1);
        }
      }
    }
}

template <GemmEpilogue EPI>
void launch_gemm_q8_32(cudaStream_t stream, const XQ& x, int K, int n_tokens, const block_q8_32* W, int n_rows, float* out, int ldo) {
  constexpr int kSmem = 2 * (q8_detail::kBT * q8_detail::kBK + q8_detail::kBT * 4 + q8_detail::kBW * (16 + 128));
  static uint32_t configured_mask = 0;
  int dev = 0;
  cudaGetDevice(&dev);
  if (!(configured_mask & (1u << dev))) {
    cudaFuncSetAttribute(cuda_gemm_q8_32_kernel<EPI>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
    configured_mask |= (1u << dev);
  }
  const dim3 grid((n_tokens + q8_detail::kBT - 1) / q8_detail::kBT, (n_rows + q8_detail::kBW - 1) / q8_detail::kBW);
  cuda_gemm_q8_32_kernel<EPI><<<grid, q8_detail::kThreads, kSmem, stream>>>(x, K, n_tokens, W, n_rows, out, ldo);
}

}  // namespace qwen38
