#pragma once
#include <cuda_fp16.h>

#include "src/kv/kv_format.hpp"
#include "src/prefill/gemm_q8.cuh"

// Attention for a batch of consecutive query tokens against the quantized KV cache, on
// tensor cores (mma.sync m16n8k16, fp16 inputs, fp32 accumulation, online softmax).
//
// A block owns 16 query tokens and one KV head: 12 warps, a pair per query head of the GQA
// group. The warps of a pair split the 256 head dims: each keeps its 128 dims of Q in registers,
// computes their part of S = Q K^T, adds its partner's part (through shared memory; both get the
// same sum), and accumulates its 128 dims of O. K/V come already dequantized to fp16
// (cuda_prefill_kv_dequant_kernel, once per layer and range instead of once per block); each key
// tile comes in by cp.async while the tile before computes. The softmax state (running max, sum, unnormalized output) lives in global
// memory between launches, so the key range can be fed in several launches: the VRAM ring first or last, and cold positions in chunks
// streamed from host RAM.

namespace qwen38 {

namespace attn_detail {

constexpr int kQRows = 16;
constexpr int kTile = 32;  // key positions per tile
constexpr int kHeadsPerKv = ATTN_Q_HEADS / ATTN_KV_HEADS;
constexpr int kHalfDim = ATTN_HEAD_DIM / 2;
constexpr int kThreads = 64 * kHeadsPerKv;
constexpr int kKvRow = ATTN_HEAD_DIM * 2;  // bytes per key in the fp16 tiles
constexpr int kTileBytes = kTile * kKvRow;
constexpr size_t kOffK = 0;                       // 2 K tiles
constexpr size_t kOffV = kOffK + 2 * kTileBytes;  // 2 V tiles
constexpr size_t kOffS = kOffV + 2 * kTileBytes;  // [warp][16 values][32 lanes] float: S halves
constexpr size_t kSmemBytes = kOffS + (size_t)2 * kHeadsPerKv * 16 * 32 * 4;
static_assert(kSmemBytes <= 101376, "tiles fit");
// Dequantized K/V of one position: per KV head 256 K values then 256 V values, fp16.
constexpr int kKvPosHalves = ATTN_KV_HEADS * 2 * ATTN_HEAD_DIM;

// Byte offset of (key, byte) in an fp16 tile: the 16-byte chunks are XOR-swizzled by key % 8,
// so ldmatrix (plain for K, transposed for V) reads 8 keys without bank conflicts.
__device__ __forceinline__ int swz(int key, int byte) {
  return key * kKvRow + ((((byte >> 4) ^ key) & 7) | ((byte >> 4) & ~7)) * 16 + (byte & 15);
}

__device__ __forceinline__ void mma16816(float c[4], const uint32_t a[4], const uint32_t b[2]) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void ldsm_x4(uint32_t r[4], const uint8_t* p) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

__device__ __forceinline__ void ldsm_x4_trans(uint32_t r[4], const uint8_t* p) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
}

__device__ __forceinline__ uint32_t pack_half2(float lo, float hi) {
  const __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&h);
}

// Bytes 2*sel and 2*sel + 1 of w, read as int8, as a half2 of the same integers: each byte (sign
// bit flipped) goes under the fp16 exponent of 1024, then 1024 + 128 is subtracted.
__device__ __forceinline__ __half2 int8x2_to_half2(uint32_t w, int sel) {
  const uint32_t bits = (__byte_perm(w, 0, sel == 0 ? 0x4140 : 0x4342) ^ 0x00800080u) | 0x64006400u;
  return __hsub2(*reinterpret_cast<const __half2*>(&bits), __float2half2_rn(1152.0f));
}

// 8 int8 values times an fp16 scale, as 8 fp16 values (each product rounded once, as the decode
// path's int8 * scale in fp32 rounded to fp16).
__device__ __forceinline__ uint4 dequant8(uint2 raw, __half scale) {
  const __half2 s2 = __half2half2(scale);
  const uint32_t w[2] = {raw.x, raw.y};
  uint32_t out[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const __half2 v = __hmul2(int8x2_to_half2(w[i / 2], i % 2), s2);
    out[i] = *reinterpret_cast<const uint32_t*>(&v);
  }
  return make_uint4(out[0], out[1], out[2], out[3]);
}

}  // namespace attn_detail

// Positions [lo, hi) of one layer, dequantized: position p at kvh + (p - base) * kKvPosHalves.
struct PrefillAttnRange {
  const __half* kvh;
  int base;
  int lo, hi;   // attend absolute positions [lo, hi)
  bool causal;  // a query only sees positions <= its own
};

// Dequantizes positions [lo, hi) of a KvPos source (ring: p at p % kv_mod; linear: p - kv_base) into
// out[(p - lo) * kKvPosHalves]: int8 * fp16 scale, rounded once to fp16. Grid hi - lo, block 256.
static __global__ void __launch_bounds__(256)
    cuda_prefill_kv_dequant_kernel(const KvPos* __restrict__ kv, int kv_mod, int kv_base, int lo, __half* __restrict__ out) {
  using namespace attn_detail;
  const int p = lo + blockIdx.x;
  const KvPos& kp = kv[kv_mod > 0 ? p % kv_mod : p - kv_base];
  const int i = threadIdx.x * 8;  // 8 of the 2048 values: head, tensor, dim
  const int head = i / (2 * ATTN_HEAD_DIM), tensor = (i / ATTN_HEAD_DIM) % 2, d = i % ATTN_HEAD_DIM;
  const int idx = head * ATTN_HEAD_DIM + d;
  const uint2 q = *reinterpret_cast<const uint2*>((tensor ? kp.v_q : kp.k_q) + idx);
  const __half sc = __ushort_as_half((tensor ? kp.v_s : kp.k_s)[idx / KV_QBLOCK]);
  *reinterpret_cast<uint4*>(out + (size_t)blockIdx.x * kKvPosHalves + i) = dequant8(q, sc);
}

// qz: [n_tokens][ATTN_QZ_DIM] processed queries. acc: [n_tokens][24][256], ml: [n_tokens][24][2].
// `init` starts a fresh softmax state; otherwise the state is continued.
static __global__ void __launch_bounds__(attn_detail::kThreads, 1)
    cuda_prefill_attn_kernel(const float* __restrict__ qz, int n_tokens, int pos0, PrefillAttnRange r, float* __restrict__ acc,
                             float* __restrict__ ml, bool init) {
  using namespace attn_detail;
  extern __shared__ __align__(128) uint8_t smem_attn[];
  float* const s_x = reinterpret_cast<float*>(smem_attn + kOffS);

  const int kv_head = blockIdx.y;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int g = lane / 4, t4 = lane % 4;
  const int hw = warp / 2, half = warp % 2;  // query head in the group, head-dim half
  const int head = kv_head * kHeadsPerKv + hw;
  // Later tokens see more keys: they go first, so the last wave is the light one.
  const int tok0 = (gridDim.x - 1 - blockIdx.x) * kQRows;
  const int row_tok[2] = {tok0 + g, tok0 + g + 8};

  // This warp's 128 dims of Q as A fragments, pre-scaled by head_dim^-1/2.
  uint32_t qa[kHalfDim / 16][4];
#pragma unroll
  for (int kc = 0; kc < kHalfDim / 16; ++kc) {
    const int d0 = half * kHalfDim + kc * 16 + 2 * t4;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int t = row_tok[i % 2], d = d0 + (i / 2) * 8;
      float2 v = make_float2(0.0f, 0.0f);
      if (t < n_tokens) v = *reinterpret_cast<const float2*>(qz + (size_t)t * ATTN_QZ_DIM + head * 512 + d);
      qa[kc][i] = pack_half2(v.x * 0.0625f, v.y * 0.0625f);
    }
  }

  float o[kHalfDim / 8][4];
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};  // rows g and g+8; l is this lane's partial
#pragma unroll
  for (int nd = 0; nd < kHalfDim / 8; ++nd) o[nd][0] = o[nd][1] = o[nd][2] = o[nd][3] = 0.0f;
  if (!init) {
#pragma unroll
    for (int half_row = 0; half_row < 2; ++half_row) {
      if (row_tok[half_row] < n_tokens) {
        const size_t base = ((size_t)row_tok[half_row] * ATTN_Q_HEADS + head);
        m[half_row] = ml[base * 2];
        l[half_row] = t4 == 0 ? ml[base * 2 + 1] : 0.0f;
#pragma unroll
        for (int nd = 0; nd < kHalfDim / 8; ++nd) {
          const float2 v = *reinterpret_cast<const float2*>(acc + base * ATTN_HEAD_DIM + half * kHalfDim + nd * 8 + t4 * 2);
          o[nd][half_row * 2] = v.x;
          o[nd][half_row * 2 + 1] = v.y;
        }
      }
    }
  }

  const int last_q = pos0 + min(tok0 + kQRows, n_tokens) - 1;
  const int hi = r.causal ? min(r.hi, last_q + 1) : r.hi;
  // Tile of positions [tile_base, tile_base + kTile) into tile buffer buf, as one cp.async group.
  // Positions past the range are zeros (and masked below).
  const auto issue_tile = [&](int tile_base, int buf) {
    for (int i = threadIdx.x; i < 2 * kTile * (kKvRow / 16); i += kThreads) {
      const int tensor = i / (kTile * (kKvRow / 16)), rem = i % (kTile * (kKvRow / 16));
      const int key = rem / (kKvRow / 16), c = rem % (kKvRow / 16);
      const int p = tile_base + key;
      const bool valid = p < hi && p < r.hi;
      const __half* src =
          valid ? r.kvh + (size_t)(p - r.base) * kKvPosHalves + kv_head * 2 * ATTN_HEAD_DIM + tensor * ATTN_HEAD_DIM + c * 8 : r.kvh;
      uint8_t* dst = smem_attn + (tensor ? kOffV : kOffK) + buf * kTileBytes + swz(key, c * 16);
      const uint32_t a = (uint32_t)__cvta_generic_to_shared(dst);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(a), "l"(src), "r"(valid ? 16 : 0));
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };

  int buf = 0;
  if (r.lo < hi) issue_tile(r.lo, 0);
  for (int base = r.lo; base < hi; base += kTile, buf ^= 1) {
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();                                           // this tile is in; every warp is done with the other buffer
    if (base + kTile < hi) issue_tile(base + kTile, buf ^ 1);  // lands while this tile computes
    const uint8_t* k_tile = smem_attn + kOffK + buf * kTileBytes;
    const uint8_t* v_tile = smem_attn + kOffV + buf * kTileBytes;

    // This half's part of S = Q K^T for 16 rows x kTile positions.
    float s[kTile / 8][4];
#pragma unroll
    for (int nt = 0; nt < kTile / 8; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
#pragma unroll
    for (int kc = 0; kc < kHalfDim / 16; ++kc) {
#pragma unroll
      for (int p = 0; p < kTile / 16; ++p) {
        uint32_t b[4];
        ldsm_x4(b, k_tile + swz(p * 16 + lane % 8 + (lane / 16) * 8, (half * kHalfDim + kc * 16 + ((lane / 8) % 2) * 8) * 2));
        const uint32_t b0[2] = {b[0], b[1]}, b1[2] = {b[2], b[3]};
        mma16816(s[2 * p], qa[kc], b0);
        mma16816(s[2 * p + 1], qa[kc], b1);
      }
    }
    // Add the partner's half: both warps of the pair end with the same full S (a + b == b + a).
    float* mine = s_x + warp * 16 * 32;
    const float* theirs = s_x + (warp ^ 1) * 16 * 32;
    // float4 per n-tile, lanes adjacent: conflict-free vector accesses.
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) reinterpret_cast<float4*>(mine)[nt * 32 + lane] = make_float4(s[nt][0], s[nt][1], s[nt][2], s[nt][3]);
    asm volatile("bar.sync %0, 64;\n" ::"r"(1 + hw));
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const float4 o4 = reinterpret_cast<const float4*>(theirs)[nt * 32 + lane];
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
        const int qpos = pos0 + row_tok[i >> 1];
        const bool ok = p >= r.lo && p < r.hi && row_tok[i >> 1] < n_tokens && (!r.causal || p <= qpos);
        if (!ok) s[nt][i] = -INFINITY;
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
    // Once the row maxima settle, most tiles change none of them: then the rescale is a no-op.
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
        const float p = (mrow == -INFINITY || s[nt][i] == -INFINITY) ? 0.0f : __expf(s[nt][i] - mrow);
        s[nt][i] = p;
        l[i >> 1] += p;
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
        ldsm_x4_trans(b, v_tile + swz(kc * 16 + lane % 8 + ((lane / 8) % 2) * 8, (half * kHalfDim + q * 16 + (lane / 16) * 8) * 2));
        const uint32_t b0[2] = {b[0], b[1]}, b1[2] = {b[2], b[3]};
        mma16816(o[2 * q], a, b0);
        mma16816(o[2 * q + 1], a, b1);
      }
    }
  }

  // Persist the softmax state: l is summed over the 4 lanes that share a row. Both warps of a
  // pair hold the same m and l; the first writes them.
#pragma unroll
  for (int h2 = 0; h2 < 2; ++h2) {
    l[h2] += __shfl_xor_sync(0xffffffff, l[h2], 1);
    l[h2] += __shfl_xor_sync(0xffffffff, l[h2], 2);
    if (row_tok[h2] >= n_tokens) continue;
    const size_t base = ((size_t)row_tok[h2] * ATTN_Q_HEADS + head);
    if (t4 == 0 && half == 0) {
      ml[base * 2] = m[h2];
      ml[base * 2 + 1] = l[h2];
    }
#pragma unroll
    for (int nd = 0; nd < kHalfDim / 8; ++nd) {
      *reinterpret_cast<float2*>(acc + base * ATTN_HEAD_DIM + half * kHalfDim + nd * 8 + t4 * 2) =
          make_float2(o[nd][h2 * 2], o[nd][h2 * 2 + 1]);
    }
  }
}

// out[t][h*256 + d] = acc / l * sigmoid(z), fp16 for the o_proj GEMM. Grid (24, tokens).
static __global__ void cuda_prefill_attn_finalize_kernel(const float* __restrict__ qz, const float* __restrict__ acc,
                                                         const float* __restrict__ ml, __half* __restrict__ out) {
  const int head = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
  const size_t base = (size_t)t * ATTN_Q_HEADS + head;
  const float z = qz[(size_t)t * ATTN_QZ_DIM + head * 512 + ATTN_HEAD_DIM + d];
  const float gate = 1.0f / (1.0f + expf(-z));
  out[(size_t)t * ATTN_Q_DIM + head * ATTN_HEAD_DIM + d] = __float2half(acc[base * ATTN_HEAD_DIM + d] / ml[base * 2 + 1] * gate);
}

// Same values, quantized for the o_proj GEMM: one head is one 256-value superblock.
// Grid (24, tokens), block 256.
static __global__ void __launch_bounds__(ATTN_HEAD_DIM)
    cuda_prefill_attn_finalize_q8_kernel(const float* __restrict__ qz, const float* __restrict__ acc, const float* __restrict__ ml,
                                         XQ out) {
  __shared__ float s_v[ATTN_HEAD_DIM];
  const int head = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
  const size_t base = (size_t)t * ATTN_Q_HEADS + head;
  const float z = qz[(size_t)t * ATTN_QZ_DIM + head * 512 + ATTN_HEAD_DIM + d];
  s_v[d] = acc[base * ATTN_HEAD_DIM + d] / ml[base * 2 + 1] * (1.0f / (1.0f + expf(-z)));
  __syncthreads();
  if (d < 32) {
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = s_v[d * 8 + i];
    q8_detail::warp_quantize_xq(v, out, t, head, d);
  }
}

inline void launch_prefill_attention(cudaStream_t stream, const float* qz, int n_tokens, int pos0, const PrefillAttnRange& r, float* acc,
                                     float* ml, bool init) {
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(cuda_prefill_attn_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)attn_detail::kSmemBytes);
    configured = true;
  }
  const dim3 grid((n_tokens + attn_detail::kQRows - 1) / attn_detail::kQRows, ATTN_KV_HEADS);
  cuda_prefill_attn_kernel<<<grid, attn_detail::kThreads, attn_detail::kSmemBytes, stream>>>(qz, n_tokens, pos0, r, acc, ml, init);
}

}  // namespace qwen38
