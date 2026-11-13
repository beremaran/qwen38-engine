#pragma once
#include <cuda_fp16.h>

#include <cstdint>

#include "src/kv/kv_format.hpp"

// Tensor-core pieces of the attention kernels (prefill and decode): fp16 K/V tiles in shared
// memory, mma.sync m16n8k16 with fp32 accumulation, and the int8 * fp16-scale dequant of KvPos
// values, rounded once to fp16, so both paths see the same K and V.

namespace qwen38::attn_mma {

constexpr int kKvRow = ATTN_HEAD_DIM * 2;  // bytes per key in the fp16 tiles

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

}  // namespace qwen38::attn_mma
