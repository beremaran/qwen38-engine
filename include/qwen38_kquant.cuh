#pragma once
#include <cuda_fp16.h>

#include <cstdint>

// Device helpers for the Q4_K / Q5_K block header (d, dmin, 12 packed 6-bit scale and min bytes),
// shared by the prefill GEMMs and the decode kernels that read whole uint4 headers.

namespace qwen38 {

// 6-bit scales and mins of the two 32-value sub-blocks (2jj, 2jj+1) of 64-value chunk jj, from
// the 12 scale bytes of the block header (head.y..head.w).
__device__ __forceinline__ void chunk_scale_ints(const uint4& head, int jj, uint32_t& sc1, uint32_t& m1, uint32_t& sc2, uint32_t& m2) {
  // Byte i of the scale bytes, without a runtime-indexed local array (that would go to the stack).
  const auto sb = [&](int i) -> uint32_t {
    const uint32_t word = i < 4 ? head.y : (i < 8 ? head.z : head.w);
    return __byte_perm(word, 0, 0x4440 | (i & 3));
  };
  const int is = 2 * jj;
  if (is < 4) {
    sc1 = sb(is) & 63;
    m1 = sb(is + 4) & 63;
    sc2 = sb(is + 1) & 63;
    m2 = sb(is + 5) & 63;
  } else {
    sc1 = (sb(is + 4) & 0xF) | ((sb(is - 4) >> 6) << 4);
    m1 = (sb(is + 4) >> 4) | ((sb(is - 0) >> 6) << 4);
    sc2 = (sb(is + 5) & 0xF) | ((sb(is - 3) >> 6) << 4);
    m2 = (sb(is + 5) >> 4) | ((sb(is + 1) >> 6) << 4);
  }
}

// (d, dmin) of a block header.
__device__ __forceinline__ float2 block_d_dmin(const uint4& head) {
  return __half22float2(*reinterpret_cast<const __half2*>(&head.x));
}

}  // namespace qwen38
