// The GB/s that cold_ffn_bench prints count only the neurons the 8 cores read, not the
// neurons the GPU streams (bug: the tool used all D_FFN_CPU_SLICE neurons, 1.8x too high).
#include <cmath>

#include "include/cold_ffn_rate.hpp"
#include "tests/check.hpp"

using namespace qwen38;

int main() {
  // 2,560 neurons of 5,760 bytes.
  CHECK(cold_ffn_core_bytes(1.0) == 14745600.0);
  // The old count (all 4,608 cold neurons) must not come back.
  CHECK(cold_ffn_core_bytes(1.0) != double(D_FFN_CPU_SLICE) * sizeof(NeuronPacket));
  CHECK(cold_ffn_core_bytes(1.0) + double(D_FFN_STREAM_SLICE) * sizeof(NeuronPacket) ==
        double(D_FFN_CPU_SLICE) * sizeof(NeuronPacket));
  // Half a packet is half the bytes; 0 reads nothing.
  CHECK(cold_ffn_core_bytes(0.5) * 2 == cold_ffn_core_bytes(1.0));
  CHECK(cold_ffn_core_bytes(0.0) == 0.0);
  // 14,745,600 bytes in 0.265 ms is 55.64 GB/s (the measured stream ceiling).
  CHECK(std::fabs(cold_ffn_core_gbps(1.0, 0.265) - 55.64) < 0.01);
  CHECK(std::fabs(cold_ffn_core_gbps(1.0, 1.0) - 14.7456) < 1e-9);
  // Twice the time, half the rate.
  CHECK(std::fabs(cold_ffn_core_gbps(1.0, 0.5) * 2 - cold_ffn_core_gbps(1.0, 0.25)) < 1e-9);
  // Bad times give 0, not inf, nan or a negative rate.
  CHECK(cold_ffn_core_gbps(1.0, 0.0) == 0.0);
  CHECK(cold_ffn_core_gbps(1.0, -1.0) == 0.0);
  CHECK(cold_ffn_core_gbps(1.0, std::nan("")) == 0.0);
  return qwen38_test::finish();
}
