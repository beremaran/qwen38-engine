// The GB/s that cold_ffn_bench prints count only the neurons the 8 cores read, not the
// neurons the GPU streams (bug: the tool used all D_FFN_CPU_SLICE neurons, 1.8x too high).
#include <cmath>

#include "include/cold_ffn_rate.hpp"
#include "tests/check.hpp"

using namespace qwen38;

int main() {
  // The cores' neurons only: 8 x NEURONS_PER_CORE packets of 5,760 bytes (2,048 neurons since
  // 2026-11-13, 11,796,480 bytes).
  CHECK(cold_ffn_core_bytes(1.0) == double(8 * NEURONS_PER_CORE) * 5760.0);
  // The old count (all 4,608 cold neurons) must not come back.
  CHECK(cold_ffn_core_bytes(1.0) != double(D_FFN_CPU_SLICE) * sizeof(NeuronPacket));
  CHECK(cold_ffn_core_bytes(1.0) + double(D_FFN_STREAM_SLICE) * sizeof(NeuronPacket) == double(D_FFN_CPU_SLICE) * sizeof(NeuronPacket));
  // Half a packet is half the bytes; 0 reads nothing.
  CHECK(cold_ffn_core_bytes(0.5) * 2 == cold_ffn_core_bytes(1.0));
  CHECK(cold_ffn_core_bytes(0.0) == 0.0);
  // GB/s is bytes / time: the core bytes in 1 ms, and in 0.265 ms.
  CHECK(std::fabs(cold_ffn_core_gbps(1.0, 1.0) - cold_ffn_core_bytes(1.0) / 1e6) < 1e-9);
  CHECK(std::fabs(cold_ffn_core_gbps(1.0, 0.265) - cold_ffn_core_bytes(1.0) / 0.265e6) < 1e-9);
  // Twice the time, half the rate.
  CHECK(std::fabs(cold_ffn_core_gbps(1.0, 0.5) * 2 - cold_ffn_core_gbps(1.0, 0.25)) < 1e-9);
  // Bad times give 0, not inf, nan or a negative rate.
  CHECK(cold_ffn_core_gbps(1.0, 0.0) == 0.0);
  CHECK(cold_ffn_core_gbps(1.0, -1.0) == 0.0);
  CHECK(cold_ffn_core_gbps(1.0, std::nan("")) == 0.0);
  return qwen38_test::finish();
}
