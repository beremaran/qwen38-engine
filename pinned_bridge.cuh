#pragma once
#include "qwen38_common.hpp"
#include <atomic>

namespace qwen38 {

// Aligned to 64-byte cache lines to prevent false sharing between PCIe DMA and Zen 4 L1d
struct alignas(64) PinnedBridge {
    // Cache Line 0: GPU -> CPU signaling
    volatile int32_t gpu_gate_ready_layer; // Set by CUDA threadfence_system() when bitmask is ready
    volatile int32_t shutdown_flag;        // Set to 1 to exit persistent Zen 4 spin threads
    uint8_t pad0[56];

    // Cache Line 1..8: Per-core CPU -> GPU completion flags (1 cache line per core to avoid contention)
    struct alignas(64) CoreSync {
        volatile int32_t done_layer;
        uint8_t pad[60];
    } core_sync[8];

    // Input activation quantized to Q8_K (5,840 bytes) - written by GPU or Core 0
    alignas(64) block_q8_K x_q8[BLOCKS_PER_COL];

    // Bitmask of active CPU neurons (11,264 bits = 176 x uint64_t = 1,408 bytes)
    alignas(64) uint64_t active_bitmask[D_FFN_CPU_SLICE / 64];

    // Evaluated SiLU(W_gate * x) for CPU neurons (11,264 floats = 45,056 bytes)
    alignas(64) float gate_vals[D_FFN_CPU_SLICE];

    // Output partial sums from the 8 Zen 4 cores (8 * 5120 floats = 160 KB, stays in 96MB V-Cache / DMA'd by GPU)
    alignas(64) float y_cpu_partials[8][D_MODEL];
};

} // namespace qwen38