#include "../../qwen38_common.hpp"
#include "src/kv/kv_format.hpp"
#include <pthread.h>
#include <sched.h>
#include <chrono>
#include <cstring>
#include <thread>

// One persistent, core-pinned worker per Zen 4 core. Spins on the shared
// CpuSpinControl struct (never touched by PCIe DMA, so it stays in local L3)
// instead of blocking, since the GPU driver loop needs sub-millisecond
// hand-off latency between steps. The actual FFN math lives in
// src/cpu/zen4_fused_ffn.cpp; this file owns only dispatch and synchronization.

namespace qwen38 {

void zen4_full_engine_worker(
    int core_id,
    CpuSpinControl* ctrl,
    PinnedDmaData* dma,
    const NeuronPacket_Q5K* ram_cpu_neurons
) {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(core_id, &cpuset);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);

    alignas(64) float      y_l1_batch[N_SPEC_DRAFT][D_MODEL];
    alignas(64) block_q8_K local_x_q8_batch[N_SPEC_DRAFT][BLOCKS_PER_COL];
    alignas(64) float      up[NEURONS_PER_CORE][N_SPEC_DRAFT];
    constexpr int kUpAheadChunk = 8;

    // Spin budget before parking. Gaps inside a decode step stay far below this,
    // so only an idle server ever sleeps, and it wakes within one sleep period.
    constexpr auto kParkAfter = std::chrono::milliseconds(20);
    constexpr auto kParkSleep = std::chrono::microseconds(200);
    constexpr auto kDeepIdleAfter = std::chrono::seconds(1);
    constexpr auto kDeepSleep = std::chrono::milliseconds(2);
    auto idle_since = std::chrono::steady_clock::now();

    for (int step = 0; ; ++step) {
        // Spin on pure CPU atomic (never touched by PCIe DMA!)
        unsigned spins = 0;
        while (ctrl->cpu_start_layer.load(std::memory_order_acquire) < step) {
            if (ctrl->shutdown_flag.load(std::memory_order_relaxed)) return;
            _mm_pause();
            if ((++spins & 1023u) == 0) {
                const auto idle = std::chrono::steady_clock::now() - idle_since;
                if (idle > kDeepIdleAfter) std::this_thread::sleep_for(kDeepSleep);
                else if (idle > kParkAfter) std::this_thread::sleep_for(kParkSleep);
            }
        }
        if (ctrl->shutdown_flag.load(std::memory_order_relaxed)) return;
        idle_since = std::chrono::steady_clock::now();

        if (ctrl->job == CpuJob::ColdAttention) {
            cpu_attention_cold(ctrl->attn, core_id);
            ctrl->cpu_done_count.fetch_add(1, std::memory_order_release);
            idle_since = std::chrono::steady_clock::now();
            continue;
        }

        const int layer_id = ctrl->ffn_layer;
        const int first = core_id * NEURONS_PER_CORE;
        const NeuronPacket_Q5K* packets = ram_cpu_neurons + (size_t)layer_id * D_FFN_CPU_SLICE + first;

        std::memcpy(local_x_q8_batch, dma->x_q8, sizeof(local_x_q8_batch));
        // Run up products ahead while the GPU computes the gate.
        int n_up = 0;
        while (ctrl->gate_ready.load(std::memory_order_acquire) < step) {
            if (n_up == NEURONS_PER_CORE) {
                _mm_pause();
                continue;
            }
            const int n = std::min(kUpAheadChunk, NEURONS_PER_CORE - n_up);
            zen4_cold_ffn_up(packets + n_up, n, local_x_q8_batch, up + n_up);
            n_up += n;
        }
        const float* gate[N_SPEC_DRAFT];
        for (int t = 0; t < N_SPEC_DRAFT; ++t) gate[t] = dma->gate_vals[t] + first;
        zen4_cold_ffn_down(packets, NEURONS_PER_CORE, local_x_q8_batch, up, n_up, gate, y_l1_batch);
        for (int t = 0; t < N_SPEC_DRAFT; ++t) {
            for (int i = 0; i < D_MODEL; i += 16) {
                _mm512_store_ps(&dma->y_cpu_partials[core_id][t][i], _mm512_load_ps(&y_l1_batch[t][i]));
            }
        }
        ctrl->cpu_done_count.fetch_add(1, std::memory_order_release);
        idle_since = std::chrono::steady_clock::now();
    }
}

} // namespace qwen38
