// Standalone numeric check for the Gated DeltaNet conv1d pre-pass kernel used by
// prefill (cuda_prefill_deltanet_conv_bounds_kernel + cuda_prefill_deltanet_conv_kernel), which
// advance a whole batch of tokens per launch in parallel chunks of kConvChunk tokens. Feeds a short deterministic sequence of per-channel
// "raw qkv_mixed" values across several launches of different batch sizes and simulated token positions (so the causal conv1d ring buffer
// actually gets exercised across timesteps, not just a single call against zero history) and compares against a plain CPU implementation of
// the same math: 4-tap causal FIR, SiLU, then L2-norm (x / sqrt(sum(x^2) + eps), no weight) on the Q and K head-blocks only, V left
// un-normed.

#include <cmath>
#include <cstdio>
#include <vector>

#include "../src/prefill/prefill_kernels.cuh"

using namespace qwen38;

#define CUDA_CHECK(call)                                                                                  \
  do {                                                                                                    \
    cudaError_t err = call;                                                                               \
    if (err != cudaSuccess) {                                                                             \
      fprintf(stderr, "\n[FATAL CUDA ERROR] %s:%d -> %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
      exit(1);                                                                                            \
    }                                                                                                     \
  } while (0)

static float rnd(int i) {
  return std::sin((float)(i + 1) * 12.9898f) * 43758.5453f - (int)(std::sin((float)(i + 1) * 12.9898f) * 43758.5453f) - 0.5f;
}

constexpr int N_BLOCKS = DELTANET_QKV_DIM / 128;  // 80: 16 Q heads, 16 K heads, 48 V heads

// Replicates cuda_deltanet_conv_prep_kernel's math exactly, head-block by
// head-block, mutating host_hist (the CPU-side shadow of d_conv_history) the
// same way the kernel mutates its device copy.
static void cpu_conv_prep_step(const std::vector<float>& weight,
                               std::vector<float>& qkv,  // in: raw current; out: conv+silu(+l2norm)
                               std::vector<float>& hist  // [DELTANET_QKV_DIM * 3], updated in place
) {
  for (int blk = 0; blk < N_BLOCKS; ++blk) {
    float silu_vals[128];
    for (int t = 0; t < 128; ++t) {
      const int c = blk * 128 + t;
      const float cur_raw = qkv[c];
      float* h = &hist[(size_t)c * 3];
      const float conv_out = weight[c * 4 + 0] * h[0] + weight[c * 4 + 1] * h[1] + weight[c * 4 + 2] * h[2] + weight[c * 4 + 3] * cur_raw;
      silu_vals[t] = conv_out / (1.0f + std::exp(-conv_out));
      h[0] = h[1];
      h[1] = h[2];
      h[2] = cur_raw;
    }
    if (blk < 2 * DELTANET_QK_HEADS) {
      double sum_sq = 0.0;
      for (int t = 0; t < 128; ++t) sum_sq += (double)silu_vals[t] * silu_vals[t];
      const float inv_norm = 1.0f / std::sqrt((float)sum_sq + RMS_NORM_EPS);
      for (int t = 0; t < 128; ++t) silu_vals[t] *= inv_norm;
    }
    for (int t = 0; t < 128; ++t) qkv[blk * 128 + t] = silu_vals[t];
  }
}

int main() {
  std::vector<float> h_weight(DELTANET_QKV_DIM * CONV_KERNEL);
  for (size_t i = 0; i < h_weight.size(); ++i) h_weight[i] = rnd((int)i) * 0.5f;

  std::vector<float> h_hist_cpu(DELTANET_QKV_DIM * 3, 0.0f);

  constexpr int kBatches[] = {
      1,  2, 3,   63, 64,
      65, 1, 130, 200};  // 1-3: less than the history depth, so slots rotate across launches; 63-65, 130, 200: kConvChunk edges
  constexpr int kMaxBatch = 200;
  float* d_bounds;
  CUDA_CHECK(cudaMalloc(&d_bounds, (size_t)((kMaxBatch + kConvChunk - 1) / kConvChunk) * DELTANET_QKV_DIM * 3 * sizeof(float)));
  float *d_weight, *d_qkv, *d_hist;
  CUDA_CHECK(cudaMalloc(&d_weight, h_weight.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_qkv, (size_t)kMaxBatch * DELTANET_QKV_DIM * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_hist, DELTANET_QKV_DIM * 3 * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_weight, h_weight.data(), h_weight.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_hist, 0, DELTANET_QKV_DIM * 3 * sizeof(float)));

  float max_abs_diff = 0.0f;
  int max_diff_step = -1, max_diff_chan = -1;
  int step = 0;
  for (int batch : kBatches) {
    std::vector<std::vector<float>> h_qkv_cpu(batch, std::vector<float>(DELTANET_QKV_DIM));
    std::vector<float> h_qkv_gpu((size_t)batch * DELTANET_QKV_DIM);
    for (int t = 0; t < batch; ++t)
      for (int c = 0; c < DELTANET_QKV_DIM; ++c) {
        h_qkv_cpu[t][c] = rnd((step + t) * 100003 + c) * 2.0f;
        h_qkv_gpu[(size_t)t * DELTANET_QKV_DIM + c] = h_qkv_cpu[t][c];
      }
    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv_gpu.data(), h_qkv_gpu.size() * sizeof(float), cudaMemcpyHostToDevice));

    cuda_prefill_deltanet_conv_bounds_kernel<<<N_BLOCKS, 128>>>(d_qkv, d_hist, d_bounds, batch);
    cuda_prefill_deltanet_conv_kernel<<<dim3(N_BLOCKS, (batch + kConvChunk - 1) / kConvChunk), 128>>>(d_weight, d_qkv, d_bounds, batch);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_qkv_gpu.data(), d_qkv, h_qkv_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));

    for (int t = 0; t < batch; ++t) {
      cpu_conv_prep_step(h_weight, h_qkv_cpu[t], h_hist_cpu);
      for (int c = 0; c < DELTANET_QKV_DIM; ++c) {
        float diff = std::fabs(h_qkv_gpu[(size_t)t * DELTANET_QKV_DIM + c] - h_qkv_cpu[t][c]);
        if (diff > max_abs_diff) {
          max_abs_diff = diff;
          max_diff_step = step + t;
          max_diff_chan = c;
        }
      }
    }
    step += batch;
    printf("[launch of %d tokens] max abs diff so far: %.3e (at token=%d chan=%d)\n", batch, max_abs_diff, max_diff_step, max_diff_chan);
  }

  std::vector<float> h_hist_gpu(DELTANET_QKV_DIM * 3);
  CUDA_CHECK(cudaMemcpy(h_hist_gpu.data(), d_hist, DELTANET_QKV_DIM * 3 * sizeof(float), cudaMemcpyDeviceToHost));
  float max_hist_diff = 0.0f;
  for (size_t i = 0; i < h_hist_gpu.size(); ++i) max_hist_diff = std::max(max_hist_diff, std::fabs(h_hist_gpu[i] - h_hist_cpu[i]));
  printf("final ring-buffer history max abs diff: %.3e\n", max_hist_diff);

  const bool pass = max_abs_diff < 1e-4f && max_hist_diff < 1e-4f;
  printf("%s (output max diff %.3e, history max diff %.3e)\n", pass ? "PASS" : "FAIL", max_abs_diff, max_hist_diff);
  return pass ? 0 : 1;
}
