// CPU test of the cold FFN, against a scalar dequantize-then-multiply reference on
// random packets of the build's weight quant (Q4_K or Q5_K).
//
// Kernel cases call zen4_cold_ffn_up on a prefix and zen4_cold_ffn_down for the rest,
// for every way a token can enter them: gate zero, product under the 1e-4 filter,
// large scales, extreme or all-zero activations, live-neuron counts that do and do not
// fill a tile, and every split point of the up pass (none, part, all).
//
// Worker cases run the 8 pinned zen4_full_engine_worker threads over their part of the cold
// slice (the first 8 * NEURONS_PER_CORE neurons; the GPU streams the rest) as the engine drives them: gates land in the DMA buffer after
// the start signal (stale gates there are NaN), gate_ready comes before, right after, or long after the start, and consecutive steps switch
// layer and activations.
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <thread>
#include <vector>

#include "include/qwen38_common.hpp"
#include "include/zen4_kernels.hpp"
#include "tests/check.hpp"

using namespace qwen38;

namespace {

constexpr int NT = N_SPEC_DRAFT;
using XBatch = block_q8_K[NT][BLOCKS_PER_COL];

uint16_t to_half(float f) {
  return _cvtss_sh(f, 0);
}
float from_half(uint16_t h) {
  return _cvtsh_ss(h);
}

// The reference decoder follows the block layout, not the kernel's code paths.
template <class B>
void dequantize(const B& blk, float* out) {
  const float d = from_half(blk.d), dmin = from_half(blk.dmin);
  for (int chunk = 0; chunk < 4; ++chunk) {
    for (int half = 0; half < 2; ++half) {
      const int is = chunk * 2 + half;
      uint8_t sc, m;
      get_scale_min_k4(is, blk.scales, &sc, &m);
      for (int i = 0; i < 32; ++i) {
        const int nib = half == 0 ? (blk.qs[chunk * 32 + i] & 0xF) : (blk.qs[chunk * 32 + i] >> 4);
        int hi = 0;
        if constexpr (kHasHighBit<B>) hi = (blk.qh[i] >> is) & 1;
        out[chunk * 64 + half * 32 + i] = d * sc * float(nib | (hi << 4)) - dmin * m;
      }
    }
  }
}

template <class B>
void random_block(std::mt19937& rng, B& blk, float scale) {
  std::uniform_real_distribution<float> u(0.5f, 1.0f);
  blk.d = to_half(scale * u(rng) / 31.0f / 63.0f);
  blk.dmin = to_half(scale * u(rng) / 63.0f);
  for (auto& b : blk.scales) b = uint8_t(rng());
  if constexpr (kHasHighBit<B>)
    for (auto& b : blk.qh) b = uint8_t(rng());
  for (auto& b : blk.qs) b = uint8_t(rng());
}

void random_packets(std::mt19937& rng, NeuronPacket* p, size_t n, float scale) {
  for (size_t j = 0; j < n; ++j) {
    for (auto& b : p[j].w_up_row) random_block(rng, b, scale);
    for (auto& b : p[j].w_down_col) random_block(rng, b, scale);
  }
}

enum class XKind { Random, Extremes, ZeroBlocks, AllZero };

// Extremes: every q is +-127, so bsums reach +-2032. ZeroBlocks: every third block is
// d = 0 with zero q, the rest use per-block d. AllZero: the token contributes nothing.
void make_x(std::mt19937& rng, block_q8_K* x, XKind kind) {
  for (int b = 0; b < BLOCKS_PER_COL; ++b) {
    const bool zero = kind == XKind::AllZero || (kind == XKind::ZeroBlocks && b % 3 == 0);
    x[b].d = zero ? 0.0f : kind == XKind::ZeroBlocks ? 0.002f * float(1 + b % 7) : 0.01f;
    for (auto& q : x[b].qs) {
      const int r = kind == XKind::Extremes ? ((rng() & 1) ? 127 : -127) : int(rng() % 255) - 127;
      q = int8_t(zero ? 0 : r);
    }
    for (int g = 0; g < QK_K / 16; ++g) {
      int s = 0;
      for (int i = 0; i < 16; ++i) s += x[b].qs[g * 16 + i];
      x[b].bsums[g] = int16_t(s);
    }
  }
}

// want[t][i] = sum over j of m * down_j[i], m = gate[t][j] * (up_j . x[t]), skipping |m| < 1e-4.
template <typename Gate>
std::vector<double> reference(const NeuronPacket* p, int count, const XBatch& x, Gate gate) {
  std::vector<double> want(size_t(NT) * D_MODEL, 0.0);
  std::vector<float> xs(size_t(NT) * D_MODEL), w(D_MODEL), down(D_MODEL);
  for (int t = 0; t < NT; ++t)
    for (int b = 0; b < BLOCKS_PER_COL; ++b)
      for (int i = 0; i < QK_K; ++i) xs[size_t(t) * D_MODEL + b * QK_K + i] = x[t][b].d * x[t][b].qs[i];
  for (int j = 0; j < count; ++j) {
    for (int b = 0; b < BLOCKS_PER_COL; ++b) dequantize(p[j].w_up_row[b], &w[b * QK_K]);
    bool have_down = false;
    for (int t = 0; t < NT; ++t) {
      const float g = gate(t, j);
      if (g == 0.0f) continue;
      double up = 0;
      for (int i = 0; i < D_MODEL; ++i) up += double(w[i]) * xs[size_t(t) * D_MODEL + i];
      const double m = g * up;
      if (std::fabs(m) < 1e-4) continue;
      if (!have_down) {
        for (int b = 0; b < BLOCKS_PER_COL; ++b) dequantize(p[j].w_down_col[b], &down[b * QK_K]);
        have_down = true;
      }
      for (int i = 0; i < D_MODEL; ++i) want[size_t(t) * D_MODEL + i] += m * down[i];
    }
  }
  return want;
}

// Each token is checked on its own scale, so a quiet token is not hidden behind a loud one.
void compare(const char* name, const std::vector<double>& want, const float (*got)[D_MODEL]) {
  for (int t = 0; t < NT; ++t) {
    double max_abs = 0, max_err = 0;
    for (int i = 0; i < D_MODEL; ++i) {
      const double w = want[size_t(t) * D_MODEL + i];
      max_abs = std::max(max_abs, std::fabs(w));
      max_err = std::max(max_err, std::fabs(double(got[t][i]) - w));
    }
    CHECK_MSG(std::isfinite(max_err) && max_err <= 1e-4 * std::max(max_abs, 1.0),
              name << " token " << t << ": max error " << max_err << " against max magnitude " << max_abs);
  }
}

// ---- kernel cases ---------------------------------------------------------------

constexpr int kNeurons = 97;  // more than one tile, not a multiple of any tile size

struct Case {
  const char* name;
  int count;  // neurons in the slice
  float scale;
  float (*gate)(int t, int j);
  XKind x_kind[NT];
};

void run_case(const Case& c, std::vector<NeuronPacket>& packets, std::mt19937& rng) {
  random_packets(rng, packets.data(), packets.size(), c.scale);
  alignas(64) static XBatch x;
  for (int t = 0; t < NT; ++t) make_x(rng, x[t], c.x_kind[t]);
  static float gates[NT][kNeurons];
  for (int t = 0; t < NT; ++t)
    for (int j = 0; j < kNeurons; ++j) gates[t][j] = c.gate(t, j);
  const std::vector<double> want = reference(packets.data(), c.count, x, [](int t, int j) { return gates[t][j]; });

  const float* gate[NT];
  for (int t = 0; t < NT; ++t) gate[t] = gates[t];
  // The worker runs up ahead for none, some, or all neurons before the gate arrives.
  for (const int n_up : {0, c.count / 3, c.count}) {
    alignas(64) static float got[NT][D_MODEL];
    for (auto& row : got)
      for (float& v : row) v = NAN;  // the kernel must overwrite, not accumulate into, its output
    static float up[kNeurons][NT];
    for (auto& row : up)
      for (float& v : row) v = NAN;  // entries at or past n_up must be computed, not read
    zen4_cold_ffn_up(packets.data(), n_up, x, up);
    zen4_cold_ffn_down(packets.data(), c.count, x, up, n_up, gate, got);
    char name[160];
    std::snprintf(name, sizeof(name), "%s (up ahead %d of %d)", c.name, n_up, c.count);
    compare(name, want, got);
  }
}

void kernel_cases() {
  std::mt19937 rng(7);
  std::vector<NeuronPacket> packets(kNeurons);
  constexpr XKind R = XKind::Random;
  const Case cases[] = {
      {"all tokens, all neurons", kNeurons, 1.0f, [](int t, int j) { return 0.3f + 0.01f * float(t + j % 7); }, {R, R, R, R}},
      {"empty slice", 0, 1.0f, [](int, int) { return 1.0f; }, {R, R, R, R}},
      {"single neuron", 1, 1.0f, [](int t, int) { return t == 1 ? -2.0f : 0.5f; }, {R, R, R, R}},
      {"exactly one tile", 16, 1.0f, [](int t, int j) { return 0.1f * float(t - 1) + 0.01f * float(j); }, {R, R, R, R}},
      {"every other neuron gated off, token 0 off",
       kNeurons,
       1.0f,
       [](int t, int j) { return t == 0 || j % 2 == 0 ? 0.0f : 0.7f; },
       {R, R, R, R}},
      {"mixed zero gates per neuron", kNeurons, 1.0f, [](int t, int j) { return (j + t) % 3 == 0 ? 0.0f : -0.4f; }, {R, R, R, R}},
      {"products under the filter", kNeurons, 1.0f, [](int t, int j) { return j % 2 ? 1e-12f : 0.2f * float(t + 1); }, {R, R, R, R}},
      {"every token gated off", kNeurons, 1.0f, [](int, int) { return 0.0f; }, {R, R, R, R}},
      {"large fp16 scales", kNeurons, 400.0f, [](int t, int) { return 0.05f * float(t + 1); }, {R, R, R, R}},
      {"saturated, zero-block and all-zero activations",
       kNeurons,
       1.0f,
       [](int t, int j) { return 0.2f - 0.05f * float(t + j % 5); },
       {XKind::Extremes, XKind::ZeroBlocks, XKind::AllZero, R}},
  };
  for (const Case& c : cases) run_case(c, packets, rng);
}

// A token's output must not depend on its batch companions: only the companions' gates
// change between the two runs (which neurons are live for anyone moves), so token 0's
// result must be bit-identical. Regression: tiles were runs of live neurons, so the
// float grouping of token 0's sum moved with the companions and near-ties flipped.
void batch_independence_case() {
  std::mt19937 rng(23);
  std::vector<NeuronPacket> packets(kNeurons);
  random_packets(rng, packets.data(), packets.size(), 1.0f);
  alignas(64) static XBatch x;
  for (int t = 0; t < NT; ++t) make_x(rng, x[t], XKind::Random);
  static float gates_a[NT][kNeurons], gates_b[NT][kNeurons];
  for (int j = 0; j < kNeurons; ++j) {
    gates_a[0][j] = gates_b[0][j] = j % 3 == 0 ? 0.0f : 0.3f;  // token 0 skips every third neuron
    for (int t = 1; t < NT; ++t) {
      gates_a[t][j] = 0.2f;                      // companions keep every neuron live
      gates_b[t][j] = j % 5 == 0 ? 0.2f : 0.0f;  // companions live only on every fifth
    }
  }
  alignas(64) static float y_a[NT][D_MODEL], y_b[NT][D_MODEL];
  static float up[kNeurons][NT];
  const float* ga[NT];
  const float* gb[NT];
  for (int t = 0; t < NT; ++t) {
    ga[t] = gates_a[t];
    gb[t] = gates_b[t];
  }
  zen4_cold_ffn_down(packets.data(), kNeurons, x, up, 0, ga, y_a);
  zen4_cold_ffn_down(packets.data(), kNeurons, x, up, 0, gb, y_b);
  int differ = 0;
  for (int i = 0; i < D_MODEL; ++i) {
    uint32_t a = 0, b = 0;  // bit patterns: equal values are not enough, the rounding must match
    std::memcpy(&a, &y_a[0][i], 4);
    std::memcpy(&b, &y_b[0][i], 4);
    differ += a != b;
  }
  CHECK_MSG(differ == 0, "token 0's output changed with its companions' gates at " << differ << " of " << D_MODEL << " outputs");
}

// ---- worker cases ---------------------------------------------------------------

constexpr int kWorkers = 8;
constexpr int kLayers = 2;

struct WorkerRig {
  std::unique_ptr<NeuronPacket[]> neurons{new NeuronPacket[size_t(kLayers) * D_FFN_CPU_SLICE]};
  CpuSpinControl* ctrl = new CpuSpinControl();
  PinnedDmaData* dma = static_cast<PinnedDmaData*>(std::aligned_alloc(4096, sizeof(PinnedDmaData)));
  std::vector<std::thread> threads;
  int step = 0;

  WorkerRig() {
    std::memset(dma, 0, sizeof(PinnedDmaData));
    for (int c = 0; c < kWorkers; ++c) threads.emplace_back(zen4_full_engine_worker, c, ctrl, dma, neurons.get());
  }
  ~WorkerRig() {
    ctrl->shutdown_flag.store(1);
    for (auto& t : threads) t.join();
    std::free(dma);
    delete ctrl;
  }
  WorkerRig(const WorkerRig&) = delete;
  WorkerRig& operator=(const WorkerRig&) = delete;
};

enum class GateTiming { BeforeStart, RightAfterStart, LongAfterStart };

// Runs one FFN step the way Engine::Impl drives it and returns the summed partials.
void run_step(WorkerRig& rig, int layer, const XBatch& x, const float (*gates)[D_FFN_CPU_SLICE], GateTiming timing, float (*y)[D_MODEL]) {
  const int s = rig.step++;
  std::memcpy(rig.dma->x_q8, x, sizeof(XBatch));
  for (auto& row : rig.dma->gate_vals)
    for (float& v : row) v = NAN;  // a worker that reads gates before gate_ready poisons y
  auto publish_gates = [&] {
    std::memcpy(rig.dma->gate_vals, gates, sizeof(rig.dma->gate_vals));
    rig.ctrl->gate_ready.store(s, std::memory_order_release);
  };
  rig.ctrl->job = CpuJob::Ffn;
  rig.ctrl->ffn_layer = layer;
  rig.ctrl->cpu_done_count.store(0, std::memory_order_relaxed);
  if (timing == GateTiming::BeforeStart) publish_gates();
  rig.ctrl->cpu_start_layer.store(s, std::memory_order_release);
  if (timing == GateTiming::LongAfterStart) std::this_thread::sleep_for(std::chrono::milliseconds(20));
  if (timing != GateTiming::BeforeStart) publish_gates();
  while (rig.ctrl->cpu_done_count.load(std::memory_order_acquire) < kWorkers) _mm_pause();
  for (int t = 0; t < NT; ++t)
    for (int i = 0; i < D_MODEL; ++i) {
      float sum = 0;
      for (int c = 0; c < kWorkers; ++c) sum += rig.dma->y_cpu_partials[c][t][i];
      y[t][i] = sum;
    }
}

void worker_cases() {
  std::mt19937 rng(11);
  WorkerRig rig;
  random_packets(rng, rig.neurons.get(), size_t(kLayers) * D_FFN_CPU_SLICE, 1.0f);

  static float gates[NT][D_FFN_CPU_SLICE];
  for (int t = 0; t < NT; ++t)
    for (int j = 0; j < D_FFN_CPU_SLICE; ++j) {
      // Zero, filtered and live gates in every worker's slice, and a fully gated-off token 3.
      const int r = int(rng() % 8);
      gates[t][j] = t == 3 || r == 0 ? 0.0f : r == 1 ? 1e-12f : 0.02f * float(r - 4);
    }

  struct Step {
    const char* name;
    int layer;
    GateTiming timing;
    unsigned x_seed;
  };
  const Step steps[] = {
      {"workers: gate before start, layer 1", 1, GateTiming::BeforeStart, 1},
      {"workers: gate right after start, layer 0", 0, GateTiming::RightAfterStart, 2},
      {"workers: gate 20 ms after start, layer 1", 1, GateTiming::LongAfterStart, 3},
      {"workers: same layer, new activations", 1, GateTiming::RightAfterStart, 4},
  };
  for (const Step& st : steps) {
    alignas(64) static XBatch x;
    std::mt19937 xr(st.x_seed);
    for (int t = 0; t < NT; ++t) make_x(xr, x[t], t == 1 ? XKind::Extremes : XKind::Random);
    alignas(64) static float y[NT][D_MODEL];
    run_step(rig, st.layer, x, gates, st.timing, y);
    const NeuronPacket* layer = rig.neurons.get() + size_t(st.layer) * D_FFN_CPU_SLICE;
    compare(st.name, reference(layer, 8 * NEURONS_PER_CORE, x, [](int t, int j) { return gates[t][j]; }), y);
  }
}

}  // namespace

int main() {
  kernel_cases();
  batch_independence_case();
  worker_cases();
  return qwen38_test::finish();
}
