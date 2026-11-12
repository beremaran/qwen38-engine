#pragma once
// Read rate of the 8 CPU cores over the cold FFN. The cores read NEURONS_PER_CORE neurons each;
// the GPU streams the last D_FFN_STREAM_SLICE neurons of the slice, so those bytes do not count.
#include <cstddef>

#include "include/qwen38_common.hpp"

namespace qwen38 {

constexpr size_t kCoreWorkers = 8;

// `fraction` is the share of each packet the pass reads (the up row or down column is half).
constexpr double cold_ffn_core_bytes(double fraction) {
  return fraction * double(kCoreWorkers * NEURONS_PER_CORE) * sizeof(NeuronPacket);
}

// GB/s (1e9 bytes/s) for one layer that took `ms`. A time that is not positive gives 0.
constexpr double cold_ffn_core_gbps(double fraction, double ms) {
  return ms > 0.0 ? cold_ffn_core_bytes(fraction) / ms / 1e6 : 0.0;
}

}  // namespace qwen38
