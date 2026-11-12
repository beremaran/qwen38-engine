// Check for the decode DeltaNet recurrence and its rollback replay (src/gpu/deltanet_48.cu).
// One N_SPEC_DRAFT-slot decode step runs on a middle layer with random weights, then:
//   - replaying every slot from state_prev must give the live state bit for bit;
//   - replaying up to each slot s must match a double-precision CPU recurrence that starts
//     from state_prev and takes q/k/v from the post-conv buffers and alpha/beta from the
//     BF16 projections, so it does not trust the kernel's own log.
// Heads cover alpha near 0 and near 1, the softplus linear branch (x > 20) and saturated beta.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "../include/qwen38_arch.cuh"

using namespace qwen38;

#define CUDA_OK(call)                                                                 \
  do {                                                                                \
    cudaError_t e_ = (call);                                                          \
    if (e_ != cudaSuccess) {                                                          \
      std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
      std::exit(1);                                                                   \
    }                                                                                 \
  } while (0)

namespace {

constexpr int NT = N_SPEC_DRAFT;
constexpr int HD = DELTANET_HEAD_DIM;
constexpr int H = DELTANET_V_HEADS;
constexpr int kLayer = 5;  // not 0, so the per-layer offsets are exercised
constexpr size_t kLayerState = (size_t)H * HD * HD;
constexpr size_t kLayerHist = (size_t)DELTANET_QKV_DIM * (CONV_KERNEL - 1);

uint16_t to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return uint16_t(u >> 16);
}
float from_bf16(uint16_t h) {
  const uint32_t u = uint32_t(h) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

template <typename T>
T* upload(const std::vector<T>& v) {
  T* d;
  CUDA_OK(cudaMalloc(&d, v.size() * sizeof(T)));
  CUDA_OK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return d;
}

template <typename T>
std::vector<T> download(const T* d, size_t n) {
  std::vector<T> v(n);
  CUDA_OK(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
  return v;
}

}  // namespace

int main() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
    std::printf("no CUDA device, skipped\n");
    return 77;
  }
  std::mt19937 rng(3);
  std::normal_distribution<float> n01(0.0f, 1.0f);

  auto* w = new GPUDeltaNetWeights();
  for (float& v : w->input_layernorm) v = 0.1f * n01(rng);
  for (auto* blocks : {w->in_proj_qkv, w->in_proj_z}) {
    const size_t nb = blocks == w->in_proj_qkv ? std::size(w->in_proj_qkv) : std::size(w->in_proj_z);
    for (size_t i = 0; i < nb; ++i) {
      auto* raw = reinterpret_cast<uint8_t*>(&blocks[i]);
      for (size_t j = 0; j < sizeof(block_q4_K); ++j) raw[j] = uint8_t(rng());
      blocks[i].d = _cvtss_sh(0.0004f, 0);
      blocks[i].dmin = _cvtss_sh(0.0006f, 0);
    }
  }
  // Per head: A_log spans alpha near 1 to near 0; heads 0-2 have dt_bias 30 (softplus x > 20);
  // heads 3-5 get a b row 40x larger, so beta saturates.
  for (int h = 0; h < H; ++h) {
    w->A_log[h] = -4.0f + 6.0f * float(h) / float(H - 1);
    w->dt_bias[h] = h < 3 ? 30.0f : 0.5f * n01(rng);
    const float b_scale = h >= 3 && h < 6 ? 0.4f : 0.01f;
    for (int i = 0; i < D_MODEL; ++i) {
      w->in_proj_a[h * D_MODEL + i] = to_bf16(0.01f * n01(rng));
      w->in_proj_b[h * D_MODEL + i] = to_bf16(b_scale * n01(rng));
    }
  }
  for (float& v : w->conv1d_weight) v = 0.5f * n01(rng);
  for (float& v : w->norm_weight) v = 1.0f + 0.1f * n01(rng);
  GPUDeltaNetWeights* d_w;
  CUDA_OK(cudaMalloc(&d_w, sizeof(GPUDeltaNetWeights)));
  CUDA_OK(cudaMemcpy(d_w, w, sizeof(GPUDeltaNetWeights), cudaMemcpyHostToDevice));

  SpecBuffers b{};
  for (int t = 0; t < NT; ++t) {
    std::vector<float> x(D_MODEL);
    for (float& v : x) v = n01(rng);
    x[17] = 40.0f;  // an outlier channel, as real hidden states have
    b.x.p[t] = upload(x);
    CUDA_OK(cudaMalloc(&b.x_norm.p[t], D_MODEL * sizeof(float)));
    CUDA_OK(cudaMalloc(&b.qkv.p[t], ATTN_QZ_DIM * sizeof(float)));
    CUDA_OK(cudaMalloc(&b.z.p[t], DELTANET_Z_DIM * sizeof(float)));
    CUDA_OK(cudaMalloc(&b.attn_out.p[t], ATTN_Q_DIM * sizeof(float)));
    CUDA_OK(cudaMalloc(&b.x_q8.p[t], BLOCKS_PER_COL * sizeof(block_q8_K)));
    CUDA_OK(cudaMalloc(&b.attn_q8.p[t], BLOCKS_ATTN_OUT * sizeof(block_q8_K)));
  }

  DeltaNetState dn{};
  std::vector<float> state0(DELTANET_LAYERS * kLayerState), hist0(DELTANET_LAYERS * kLayerHist);
  for (float& v : state0) v = 0.05f * n01(rng);
  for (float& v : hist0) v = n01(rng);
  dn.state = upload(state0);
  dn.state_prev = upload(std::vector<float>(state0.size(), NAN));
  dn.hist = upload(hist0);
  for (auto& p : dn.hist_snap) CUDA_OK(cudaMalloc(&p, hist0.size() * sizeof(float)));
  CUDA_OK(cudaMalloc(&dn.log, DELTANET_LAYERS * sizeof(DeltaNetStepLog)));
  CUDA_OK(cudaMemset(dn.log, 0, DELTANET_LAYERS * sizeof(DeltaNetStepLog)));

  launch_deltanet_layer_batch(nullptr, d_w, b, dn, kLayer);
  CUDA_OK(cudaDeviceSynchronize());

  const float* layer_state = dn.state + kLayer * kLayerState;
  const std::vector<float> live = download(layer_state, kLayerState);
  const std::vector<float> prev = download(dn.state_prev + kLayer * kLayerState, kLayerState);
  int failures = 0;
  if (std::memcmp(prev.data(), state0.data() + kLayer * kLayerState, kLayerState * sizeof(float)) != 0) {
    std::printf("state_prev is not the state before the step: FAIL\n");
    ++failures;
  }

  std::vector<float> x_norm[NT], qkv[NT];
  for (int t = 0; t < NT; ++t) {
    x_norm[t] = download(b.x_norm[t], D_MODEL);
    qkv[t] = download(b.qkv[t], DELTANET_QKV_DIM);
  }

  // CPU recurrence in double, from state_prev.
  std::vector<double> ref(prev.begin(), prev.end());
  for (int s = 0; s < NT; ++s) {
    for (int h = 0; h < H; ++h) {
      double a = 0, bb = 0;
      for (int i = 0; i < D_MODEL; ++i) {
        a += double(from_bf16(w->in_proj_a[h * D_MODEL + i])) * x_norm[s][i];
        bb += double(from_bf16(w->in_proj_b[h * D_MODEL + i])) * x_norm[s][i];
      }
      const double x_sp = a + w->dt_bias[h];
      const double sp = x_sp > 20.0 ? x_sp : std::log1p(std::exp(x_sp));
      const double alpha = std::exp(-std::exp(double(w->A_log[h])) * sp);
      const double beta = 1.0 / (1.0 + std::exp(-bb));
      const float* k = &qkv[s][2048 + (h / 3) * HD];
      const float* v = &qkv[s][4096 + h * HD];
      for (int col = 0; col < HD; ++col) {
        double* st = &ref[(size_t)h * HD * HD + (size_t)col * HD];
        double pred = 0;
        for (int i = 0; i < HD; ++i) pred += st[i] * k[i];
        const double delta = beta * (v[col] - alpha * pred);  // the state decays before the rule reads it
        for (int i = 0; i < HD; ++i) st[i] = alpha * st[i] + k[i] * delta;
      }
    }
    launch_deltanet_replay(nullptr, dn, s);
    CUDA_OK(cudaDeviceSynchronize());
    const std::vector<float> got = download(layer_state, kLayerState);
    double max_err = 0, max_abs = 0;
    for (size_t i = 0; i < kLayerState; ++i) {
      max_abs = std::max(max_abs, std::fabs(ref[i]));
      max_err = std::max(max_err, std::fabs(got[i] - ref[i]));
    }
    const bool ok = std::isfinite(max_err) && max_err <= 1e-4 * std::max(max_abs, 1.0);
    std::printf("replay to slot %d vs CPU recurrence: max error %.3g of %.3g %s\n", s, max_err, max_abs, ok ? "ok" : "FAIL");
    failures += !ok;
    if (s == NT - 1) {
      const bool same = std::memcmp(got.data(), live.data(), kLayerState * sizeof(float)) == 0;
      std::printf("replay of every slot vs the forward state: %s\n", same ? "bit-identical, ok" : "differs, FAIL");
      failures += !same;
    }
  }
  std::printf(failures ? "%d check(s) failed\n" : "all checks passed\n", failures);
  return failures ? 1 : 0;
}
