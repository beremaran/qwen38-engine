// Times the CPU cold FFN on the real repacked neurons, cycling through all 64 layers so
// every layer streams from DRAM as it does in the server (5.5 GiB, far over the L3).
//   worker: the 8 pinned zen4_full_engine_worker threads, gate published right after
//           the start signal, as Engine::Impl drives them. Layers start kGpuPhase apart,
//           the time the GPU spends on attention before each FFN; only start -> done counts.
//   up / down: the two passes on the same 8 cores, split by a barrier.
//   stream: the same 8 cores only read every packet byte; the DRAM ceiling for a layer.
//   up-L2 / down-L2: the same passes over 64 neurons that stay in L2, scaled to a
//           full slice. If a pass is as slow here as from DRAM, compute limits it.
// Activations are random Q8_K; gates are dense (gate factor 0), so every neuron is live.
// Usage: cold_ffn_bench [repacked_dir] [passes over the 64 layers]
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "include/cold_ffn_rate.hpp"
#include "include/qwen38_common.hpp"

using namespace qwen38;
using Clock = std::chrono::steady_clock;

namespace {

constexpr int kWorkers = int(kCoreWorkers);
constexpr auto kGpuPhase = std::chrono::microseconds(700);
constexpr int NT = N_SPEC_DRAFT;

double ms_since(Clock::time_point t) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

void pin(int core) {
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(core, &set);
  pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

struct SpinBarrier {
  std::atomic<int> arrived{0}, phase{0};
  void wait() {
    const int p = phase.load(std::memory_order_acquire);
    if (arrived.fetch_add(1, std::memory_order_acq_rel) == kWorkers - 1) {
      arrived.store(0, std::memory_order_relaxed);
      phase.store(p + 1, std::memory_order_release);
    } else {
      while (phase.load(std::memory_order_acquire) == p) _mm_pause();
    }
  }
};

// Rates count the bytes of the 8 cores' neurons only (the GPU streams the rest of the slice).
// `fraction` is the share of each packet the pass reads (the up row or down column is half).
void report(const char* name, const std::vector<double>& ms, double fraction = 1.0) {
  const double med = median(ms);
  std::printf("%-8s median %.3f ms/layer  (%5.1f GB/s, x64 layers = %5.1f ms/step)\n", name, med, cold_ffn_core_gbps(fraction, med),
              med * 64);
}

}  // namespace

int main(int argc, char** argv) {
  const std::string dir = argc > 1 ? argv[1] : kRepackedDir;
  const int passes = argc > 2 ? std::atoi(argv[2]) : 5;
  const std::string path = dir + "/qwen38_cpu_neurons.bin";
  const size_t total = size_t(N_LAYERS) * D_FFN_CPU_SLICE * sizeof(NeuronPacket);

  auto* neurons = static_cast<NeuronPacket*>(std::aligned_alloc(2 * 1024 * 1024, total));
  if (!neurons) return std::perror("aligned_alloc"), 1;
  madvise(neurons, total, MADV_HUGEPAGE);
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f || std::fread(neurons, 1, total, f) != total) {
    std::fprintf(stderr, "cannot read %zu bytes from %s\n", total, path.c_str());
    return 1;
  }
  std::fclose(f);

  auto* ctrl = new CpuSpinControl();
  auto* dma = static_cast<PinnedDmaData*>(std::aligned_alloc(4096, sizeof(PinnedDmaData)));
  std::memset(dma, 0, sizeof(PinnedDmaData));
  std::mt19937 rng(5);
  for (int t = 0; t < NT; ++t) {
    std::vector<float> v(D_MODEL);
    for (float& e : v) e = std::normal_distribution<float>(0.0f, 1.0f)(rng);
    quantize_row_q8_K_5120(v.data(), dma->x_q8[t]);
    for (float& g : dma->gate_vals[t]) g = std::normal_distribution<float>(0.0f, 0.1f)(rng);
  }

  // Up / down split, each thread on its worker's slice.
  {
    SpinBarrier barrier;
    std::vector<double> up_ms, down_ms, up_l2_ms, down_l2_ms, stream_ms;
    std::atomic<uint64_t> sink{0};
    std::vector<std::thread> threads;
    for (int c = 0; c < kWorkers; ++c) {
      threads.emplace_back([&, c] {
        pin(c);
        alignas(64) static thread_local float up[NEURONS_PER_CORE][NT];
        alignas(64) static thread_local float y[NT][D_MODEL];
        const float* gate[NT];
        for (int t = 0; t < NT; ++t) gate[t] = dma->gate_vals[t] + c * NEURONS_PER_CORE;
        for (int p = 0; p < passes; ++p)
          for (int l = 0; l < N_LAYERS; ++l) {
            const NeuronPacket* pk = neurons + size_t(l) * D_FFN_CPU_SLICE + size_t(c) * NEURONS_PER_CORE;
            barrier.wait();
            const auto t0 = Clock::now();
            zen4_cold_ffn_up(pk, NEURONS_PER_CORE, dma->x_q8, up);
            barrier.wait();
            const auto t1 = Clock::now();
            zen4_cold_ffn_down(pk, NEURONS_PER_CORE, dma->x_q8, up, NEURONS_PER_CORE, gate, y);
            barrier.wait();
            if (c == 0 && p > 0) {  // the first pass warms the page tables
              up_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
              down_ms.push_back(ms_since(t1));
            }
          }
        for (int p = 0; p < passes; ++p)
          for (int l = 0; l < N_LAYERS; ++l) {
            const auto* bytes = reinterpret_cast<const __m512i*>(neurons + size_t(l) * D_FFN_CPU_SLICE + size_t(c) * NEURONS_PER_CORE);
            barrier.wait();
            const auto t0 = Clock::now();
            __m512i a0 = _mm512_setzero_si512(), a1 = a0, a2 = a0, a3 = a0;
            for (size_t i = 0; i < size_t(NEURONS_PER_CORE) * sizeof(NeuronPacket) / 64; i += 4) {
              a0 = _mm512_xor_si512(a0, _mm512_load_si512(bytes + i));
              a1 = _mm512_xor_si512(a1, _mm512_load_si512(bytes + i + 1));
              a2 = _mm512_xor_si512(a2, _mm512_load_si512(bytes + i + 2));
              a3 = _mm512_xor_si512(a3, _mm512_load_si512(bytes + i + 3));
            }
            sink += _mm512_reduce_add_epi64(_mm512_xor_si512(_mm512_xor_si512(a0, a1), _mm512_xor_si512(a2, a3)));
            barrier.wait();
            if (c == 0 && p > 0) stream_ms.push_back(ms_since(t0));
          }
        constexpr int kL2 = 64;
        const NeuronPacket* pk = neurons + size_t(c) * NEURONS_PER_CORE;
        for (int p = 0; p < 3 * passes; ++p) {
          barrier.wait();
          const auto t0 = Clock::now();
          for (int r = 0; r < NEURONS_PER_CORE / kL2; ++r) zen4_cold_ffn_up(pk, kL2, dma->x_q8, up);
          barrier.wait();
          const auto t1 = Clock::now();
          for (int r = 0; r < NEURONS_PER_CORE / kL2; ++r) zen4_cold_ffn_down(pk, kL2, dma->x_q8, up, kL2, gate, y);
          barrier.wait();
          if (c == 0 && p > 0) {
            up_l2_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            down_l2_ms.push_back(ms_since(t1));
          }
        }
      });
    }
    for (auto& t : threads) t.join();
    report("stream", stream_ms);
    report("up", up_ms, 0.5);
    report("down", down_ms, 0.5);
    report("up-L2", up_l2_ms, 0.5);
    report("down-L2", down_l2_ms, 0.5);
  }

  // The real worker path.
  {
    std::vector<std::thread> workers;
    for (int c = 0; c < kWorkers; ++c) workers.emplace_back(zen4_full_engine_worker, c, ctrl, dma, neurons);
    std::vector<double> layer_ms;
    int step = 0;
    for (int p = 0; p < passes; ++p)
      for (int l = 0; l < N_LAYERS; ++l) {
        const auto idle_until = Clock::now() + kGpuPhase;
        while (Clock::now() < idle_until) _mm_pause();
        const auto t0 = Clock::now();
        ctrl->job = CpuJob::Ffn;
        ctrl->ffn_layer = l;
        ctrl->cpu_done_count.store(0, std::memory_order_relaxed);
        ctrl->cpu_start_layer.store(step, std::memory_order_release);
        ctrl->gate_ready.store(step, std::memory_order_release);
        ++step;
        while (ctrl->cpu_done_count.load(std::memory_order_acquire) < kWorkers) _mm_pause();
        if (p > 0) layer_ms.push_back(ms_since(t0));
      }
    ctrl->shutdown_flag.store(1);
    for (auto& t : workers) t.join();
    report("worker", layer_ms);
  }
  return 0;
}
