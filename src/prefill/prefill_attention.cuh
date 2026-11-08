#pragma once
#include <cuda_fp16.h>

#include "src/kv/kv_format.hpp"

// Attention for a batch of consecutive query tokens against the quantized KV cache, on
// tensor cores (mma.sync m16n8k16, fp16 inputs, fp32 accumulation, online softmax).
//
// A block owns 16 query tokens and one KV head, so its 6 warps (one per query head of
// the GQA group) share each dequantized K/V tile. The softmax state (running max, sum,
// unnormalized output) lives in global memory between launches, so the key range can
// be fed in several launches: the VRAM ring first or last, and cold positions in chunks
// streamed from host RAM.

namespace qwen38 {

namespace attn_detail {

constexpr int kQRows = 16;
constexpr int kTile = 32;                    // key positions per tile
constexpr int kKsLd = ATTN_HEAD_DIM + 8;     // halves per K smem row
constexpr int kVtLd = kTile + 8;             // halves per transposed V smem row
constexpr int kThreads = 32 * (ATTN_Q_HEADS / ATTN_KV_HEADS);
constexpr size_t kSmemBytes = (size_t)(kTile * kKsLd + ATTN_HEAD_DIM * kVtLd + (ATTN_Q_HEADS / ATTN_KV_HEADS) * kQRows * kKsLd) * sizeof(__half);

__device__ __forceinline__ void mma16816(float c[4], const uint32_t a[4], const uint32_t b[2]) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ uint32_t pack_half2(float lo, float hi) {
  const __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&h);
}

}  // namespace attn_detail

struct PrefillAttnRange {
  const KvPos* kv;  // keys/values of one layer
  int kv_mod;       // > 0: ring, position p is at p % kv_mod; 0: linear, at p - kv_base
  int kv_base;
  int lo, hi;       // attend absolute positions [lo, hi)
  bool causal;      // a query only sees positions <= its own
};

// qz: [n_tokens][ATTN_QZ_DIM] processed queries. acc: [n_tokens][24][256], ml: [n_tokens][24][2].
// `init` starts a fresh softmax state; otherwise the state is continued.
static __global__ void __launch_bounds__(attn_detail::kThreads, 1)
    cuda_prefill_attn_kernel(const float* __restrict__ qz, int n_tokens, int pos0, PrefillAttnRange r, float* __restrict__ acc,
                             float* __restrict__ ml, bool init) {
  using namespace attn_detail;
  extern __shared__ __align__(128) __half smem[];
  __half* ks = smem;                                  // [kTile][kKsLd]
  __half* vt = ks + kTile * kKsLd;                    // [ATTN_HEAD_DIM][kVtLd]
  __half* qs_all = vt + ATTN_HEAD_DIM * kVtLd;        // [6][kQRows][kKsLd]

  const int kv_head = blockIdx.y;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int g = lane / 4, t4 = lane % 4;
  const int head = kv_head * 6 + warp;
  const int tok0 = blockIdx.x * kQRows;
  __half* qs = qs_all + warp * kQRows * kKsLd;

  // Stage this warp's 16 query rows as fp16, pre-scaled by head_dim^-1/2.
  for (int idx = lane; idx < kQRows * (ATTN_HEAD_DIM / 4); idx += 32) {
    const int row = idx / (ATTN_HEAD_DIM / 4), c4 = (idx % (ATTN_HEAD_DIM / 4)) * 4;
    float4 v = make_float4(0, 0, 0, 0);
    if (tok0 + row < n_tokens) v = *reinterpret_cast<const float4*>(qz + (size_t)(tok0 + row) * ATTN_QZ_DIM + head * 512 + c4);
    __half2* dst = reinterpret_cast<__half2*>(qs + row * kKsLd + c4);
    dst[0] = __floats2half2_rn(v.x * 0.0625f, v.y * 0.0625f);
    dst[1] = __floats2half2_rn(v.z * 0.0625f, v.w * 0.0625f);
  }
  __syncwarp();

  float o[ATTN_HEAD_DIM / 8][4];
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};  // rows g and g+8; l is this lane's partial
  const int row_tok[2] = {tok0 + g, tok0 + g + 8};
#pragma unroll
  for (int nd = 0; nd < ATTN_HEAD_DIM / 8; ++nd) o[nd][0] = o[nd][1] = o[nd][2] = o[nd][3] = 0.0f;
  if (!init) {
#pragma unroll
    for (int half_row = 0; half_row < 2; ++half_row) {
      if (row_tok[half_row] < n_tokens) {
        const size_t base = ((size_t)row_tok[half_row] * ATTN_Q_HEADS + head);
        m[half_row] = ml[base * 2];
        l[half_row] = t4 == 0 ? ml[base * 2 + 1] : 0.0f;
#pragma unroll
        for (int nd = 0; nd < ATTN_HEAD_DIM / 8; ++nd) {
          const float2 v = *reinterpret_cast<const float2*>(acc + base * ATTN_HEAD_DIM + nd * 8 + t4 * 2);
          o[nd][half_row * 2] = v.x;
          o[nd][half_row * 2 + 1] = v.y;
        }
      }
    }
  }

  const int last_q = pos0 + min(tok0 + kQRows, n_tokens) - 1;
  const int hi = r.causal ? min(r.hi, last_q + 1) : r.hi;
  for (int base = r.lo; base < hi; base += kTile) {
    __syncthreads();
    // Dequantize K (row-major) and V (transposed) for kTile positions of this KV head.
    for (int idx = threadIdx.x; idx < kTile * (ATTN_HEAD_DIM / 8); idx += kThreads) {
      const int pi = idx % kTile, dg = idx / kTile;  // lanes vary pi: conflict-free transposed V stores
      const int p = base + pi;
      uint4 kout = make_uint4(0, 0, 0, 0);
      float vals[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      if (p < hi && p < r.hi) {
        const KvPos& kp = r.kv[r.kv_mod > 0 ? p % r.kv_mod : p - r.kv_base];
        const int sc = kv_head * (ATTN_HEAD_DIM / KV_QBLOCK) + dg / 4;
        const int2 kraw = *reinterpret_cast<const int2*>(kp.k_q + kv_head * ATTN_HEAD_DIM + dg * 8);
        const int2 vraw = *reinterpret_cast<const int2*>(kp.v_q + kv_head * ATTN_HEAD_DIM + dg * 8);
        const float ksc = __half2float(__ushort_as_half(kp.k_s[sc])), vsc = __half2float(__ushort_as_half(kp.v_s[sc]));
        const int8_t* kb = reinterpret_cast<const int8_t*>(&kraw);
        const int8_t* vb = reinterpret_cast<const int8_t*>(&vraw);
        uint32_t kp2[4];
        for (int j = 0; j < 4; ++j) kp2[j] = pack_half2((float)kb[2 * j] * ksc, (float)kb[2 * j + 1] * ksc);
        kout = make_uint4(kp2[0], kp2[1], kp2[2], kp2[3]);
        for (int j = 0; j < 8; ++j) vals[j] = (float)vb[j] * vsc;
      }
      *reinterpret_cast<uint4*>(ks + pi * kKsLd + dg * 8) = kout;
      for (int j = 0; j < 8; ++j) vt[(dg * 8 + j) * kVtLd + pi] = __float2half(vals[j]);
    }
    __syncthreads();

    // S = Q K^T for 16 rows x kTile positions.
    float s[kTile / 8][4];
#pragma unroll
    for (int nt = 0; nt < kTile / 8; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
#pragma unroll
    for (int kc = 0; kc < ATTN_HEAD_DIM / 16; ++kc) {
      uint32_t a[4];
      a[0] = *reinterpret_cast<const uint32_t*>(qs + g * kKsLd + kc * 16 + t4 * 2);
      a[1] = *reinterpret_cast<const uint32_t*>(qs + (g + 8) * kKsLd + kc * 16 + t4 * 2);
      a[2] = *reinterpret_cast<const uint32_t*>(qs + g * kKsLd + kc * 16 + 8 + t4 * 2);
      a[3] = *reinterpret_cast<const uint32_t*>(qs + (g + 8) * kKsLd + kc * 16 + 8 + t4 * 2);
#pragma unroll
      for (int nt = 0; nt < kTile / 8; ++nt) {
        uint32_t b[2];
        b[0] = *reinterpret_cast<const uint32_t*>(ks + (nt * 8 + g) * kKsLd + kc * 16 + t4 * 2);
        b[1] = *reinterpret_cast<const uint32_t*>(ks + (nt * 8 + g) * kKsLd + kc * 16 + 8 + t4 * 2);
        mma16816(s[nt], a, b);
      }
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
      scale[h2] = (m_new == -INFINITY) ? 1.0f : expf(m[h2] - m_new);  // m == -inf gives 0 below
      m[h2] = m_new;
      l[h2] *= scale[h2];
    }
#pragma unroll
    for (int nd = 0; nd < ATTN_HEAD_DIM / 8; ++nd) {
      o[nd][0] *= scale[0];
      o[nd][1] *= scale[0];
      o[nd][2] *= scale[1];
      o[nd][3] *= scale[1];
    }
#pragma unroll
    for (int nt = 0; nt < kTile / 8; ++nt) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float mrow = m[i >> 1];
        const float p = (mrow == -INFINITY || s[nt][i] == -INFINITY) ? 0.0f : expf(s[nt][i] - mrow);
        s[nt][i] = p;
        l[i >> 1] += p;
      }
    }

    // O += P V.
#pragma unroll
    for (int kc = 0; kc < kTile / 16; ++kc) {
      uint32_t a[4];
      a[0] = pack_half2(s[2 * kc][0], s[2 * kc][1]);
      a[1] = pack_half2(s[2 * kc][2], s[2 * kc][3]);
      a[2] = pack_half2(s[2 * kc + 1][0], s[2 * kc + 1][1]);
      a[3] = pack_half2(s[2 * kc + 1][2], s[2 * kc + 1][3]);
#pragma unroll
      for (int nd = 0; nd < ATTN_HEAD_DIM / 8; ++nd) {
        uint32_t b[2];
        b[0] = *reinterpret_cast<const uint32_t*>(vt + (nd * 8 + g) * kVtLd + kc * 16 + t4 * 2);
        b[1] = *reinterpret_cast<const uint32_t*>(vt + (nd * 8 + g) * kVtLd + kc * 16 + 8 + t4 * 2);
        mma16816(o[nd], a, b);
      }
    }
  }

  // Persist the softmax state: l is summed over the 4 lanes that share a row.
#pragma unroll
  for (int h2 = 0; h2 < 2; ++h2) {
    l[h2] += __shfl_xor_sync(0xffffffff, l[h2], 1);
    l[h2] += __shfl_xor_sync(0xffffffff, l[h2], 2);
    if (row_tok[h2] >= n_tokens) continue;
    const size_t base = ((size_t)row_tok[h2] * ATTN_Q_HEADS + head);
    if (t4 == 0) {
      ml[base * 2] = m[h2];
      ml[base * 2 + 1] = l[h2];
    }
#pragma unroll
    for (int nd = 0; nd < ATTN_HEAD_DIM / 8; ++nd) {
      *reinterpret_cast<float2*>(acc + base * ATTN_HEAD_DIM + nd * 8 + t4 * 2) = make_float2(o[nd][h2 * 2], o[nd][h2 * 2 + 1]);
    }
  }
}

// out[t][h*256 + d] = acc / l * sigmoid(z), fp16 for the o_proj GEMM. Grid (24, tokens).
static __global__ void cuda_prefill_attn_finalize_kernel(const float* __restrict__ qz, const float* __restrict__ acc, const float* __restrict__ ml,
                                                         __half* __restrict__ out) {
  const int head = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
  const size_t base = (size_t)t * ATTN_Q_HEADS + head;
  const float z = qz[(size_t)t * ATTN_QZ_DIM + head * 512 + ATTN_HEAD_DIM + d];
  const float gate = 1.0f / (1.0f + expf(-z));
  out[(size_t)t * ATTN_Q_DIM + head * ATTN_HEAD_DIM + d] = __float2half(acc[base * ATTN_HEAD_DIM + d] / ml[base * 2 + 1] * gate);
}

inline void launch_prefill_attention(cudaStream_t stream, const float* qz, int n_tokens, int pos0, const PrefillAttnRange& r, float* acc, float* ml,
                                     bool init) {
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(cuda_prefill_attn_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)attn_detail::kSmemBytes);
    configured = true;
  }
  const dim3 grid((n_tokens + attn_detail::kQRows - 1) / attn_detail::kQRows, ATTN_KV_HEADS);
  cuda_prefill_attn_kernel<<<grid, attn_detail::kThreads, attn_detail::kSmemBytes, stream>>>(qz, n_tokens, pos0, r, acc, ml, init);
}

}  // namespace qwen38
