// Standalone numeric check for the native MTP draft head
// (launch_mtp_draft_step, include/qwen38_mtp_kernels.cuh). Feeds a single
// deterministic draft call (hidden_in, embed_in at sequence position 0, so
// the lone KV-cache slot is also freshly written and read within this same
// call) through the real GPU pipeline and an independent from-scratch CPU
// reimplementation of the same math: (1+w) norm on pre_fc inputs, Q5_K fc
// matvec, (1+w) attn input/post norms, PLAIN-multiply q/k norm (the
// documented divergence from the main model's full-attention layers),
// partial RoPE, single-position causal self-attention, sigmoid gate,
// dense SiLU-gated FFN over the full 17408 neurons. Weights are generated
// as real Q5_K blocks (quantize_block_q5_K) so the comparison is CPU vs GPU
// on bit-identical already-quantized values, not CPU-fp32 vs GPU-quantized.

#include <omp.h>

#include <cmath>
#include <cstdio>
#include <vector>

#include "../include/qwen38_mtp_kernels.cuh"
#include "../src/kv/kv_cache.hpp"
#include "repack_common.hpp"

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
  float x = std::sin((float)(i + 1) * 12.9898f) * 43758.5453f;
  return x - (float)(long long)x - 0.5f;
}

// Fills a [rows, cols] row-major matrix with synthetic values, quantizes
// each row to Q5_K, and fills `dequant` with the exact values the GPU's
// Q5_K warp-dot will see (so the CPU reference reads the same lossy data).
static void make_q5k_matrix(int rows, int cols, int seed, std::vector<block_q5_K>& q5k, std::vector<float>& dequant) {
  const int blocks_per_row = cols / QK_K;
  q5k.resize((size_t)rows * blocks_per_row);
  dequant.resize((size_t)rows * cols);
#pragma omp parallel for schedule(static)
  for (int r = 0; r < rows; ++r) {
    std::vector<float> row(cols);
    for (int c = 0; c < cols; ++c) row[c] = rnd(seed + r * cols + c) * 0.3f;
    for (int b = 0; b < blocks_per_row; ++b) {
      block_q5_K blk;
      quantize_block_q5_K(row.data() + b * QK_K, &blk);
      q5k[(size_t)r * blocks_per_row + b] = blk;
      dequantize_block_q5_K(&blk, dequant.data() + (size_t)r * cols + b * QK_K);
    }
  }
}

static void cpu_rmsnorm_1pw(const float* x, const float* w, int n, float* out) {
  double sq = 0;
  for (int i = 0; i < n; ++i) sq += (double)x[i] * x[i];
  float inv_rms = 1.0f / std::sqrt((float)(sq / n) + RMS_NORM_EPS);
  for (int i = 0; i < n; ++i) out[i] = x[i] * inv_rms * (1.0f + w[i]);
}

static void cpu_rmsnorm_plain(const float* x, const float* w, int n, float* out) {
  double sq = 0;
  for (int i = 0; i < n; ++i) sq += (double)x[i] * x[i];
  float inv_rms = 1.0f / std::sqrt((float)(sq / n) + RMS_NORM_EPS);
  for (int i = 0; i < n; ++i) out[i] = x[i] * inv_rms * w[i];
}

static void cpu_matvec_q5k(const float* dequant, int rows, int cols, const float* x, float* out, bool add_residual) {
#pragma omp parallel for schedule(static)
  for (int r = 0; r < rows; ++r) {
    double acc = 0;
    const float* row = dequant + (size_t)r * cols;
    for (int c = 0; c < cols; ++c) acc += (double)row[c] * x[c];
    if (add_residual)
      out[r] += (float)acc;
    else
      out[r] = (float)acc;
  }
}

int main() {
  // --- synthesize MTPHeadWeights-equivalent tensors ---
  std::vector<block_q5_K> fc_q5k, qp_q5k, kp_q5k, vp_q5k, op_q5k, gate_q5k, up_q5k, down_q5k;
  std::vector<float> fc_dq, qp_dq, kp_dq, vp_dq, op_dq, gate_dq, up_dq, down_dq;
  make_q5k_matrix(D_MODEL, MTP_FC_IN_DIM, 1, fc_q5k, fc_dq);
  make_q5k_matrix(ATTN_QZ_DIM, D_MODEL, 2, qp_q5k, qp_dq);
  make_q5k_matrix(ATTN_KV_DIM, D_MODEL, 3, kp_q5k, kp_dq);
  make_q5k_matrix(ATTN_KV_DIM, D_MODEL, 4, vp_q5k, vp_dq);
  make_q5k_matrix(D_MODEL, ATTN_Q_DIM, 5, op_q5k, op_dq);
  make_q5k_matrix(D_FFN, D_MODEL, 6, gate_q5k, gate_dq);
  make_q5k_matrix(D_FFN, D_MODEL, 7, up_q5k, up_dq);
  make_q5k_matrix(D_MODEL, D_FFN, 8, down_q5k, down_dq);

  std::vector<float> pre_fc_norm_hidden(D_MODEL), pre_fc_norm_embedding(D_MODEL);
  std::vector<float> input_layernorm(D_MODEL), post_attn_layernorm(D_MODEL);
  std::vector<float> q_norm(ATTN_HEAD_DIM), k_norm(ATTN_HEAD_DIM);
  for (int i = 0; i < D_MODEL; ++i) {
    pre_fc_norm_hidden[i] = rnd(100 + i) * 0.3f;
    pre_fc_norm_embedding[i] = rnd(200 + i) * 0.3f;
    input_layernorm[i] = rnd(300 + i) * 0.3f;
    post_attn_layernorm[i] = rnd(400 + i) * 0.3f;
  }
  for (int i = 0; i < ATTN_HEAD_DIM; ++i) {
    q_norm[i] = 0.8f + rnd(500 + i) * 0.5f;  // mean ~0.8, matches the real plain-multiply signature
    k_norm[i] = 0.8f + rnd(600 + i) * 0.5f;
  }

  std::vector<float> hidden_in(D_MODEL), embed_in(D_MODEL);
  for (int i = 0; i < D_MODEL; ++i) {
    hidden_in[i] = rnd(700 + i);
    embed_in[i] = rnd(800 + i);
  }

  // --- GPU: build an MTPHeadWeights on the device piecewise ---
  MTPHeadWeights* w;
  CUDA_CHECK(cudaMalloc(&w, sizeof(MTPHeadWeights)));
  CUDA_CHECK(cudaMemcpy(&w->pre_fc_norm_hidden, pre_fc_norm_hidden.data(), D_MODEL * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(&w->pre_fc_norm_embedding, pre_fc_norm_embedding.data(), D_MODEL * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(w->fc_weight, fc_q5k.data(), fc_q5k.size() * sizeof(block_q5_K), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(&w->attn.input_layernorm, input_layernorm.data(), D_MODEL * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(&w->attn.post_attn_layernorm, post_attn_layernorm.data(), D_MODEL * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(w->attn.q_proj, qp_q5k.data(), qp_q5k.size() * sizeof(block_q5_K), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(w->attn.k_proj, kp_q5k.data(), kp_q5k.size() * sizeof(block_q5_K), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(w->attn.v_proj, vp_q5k.data(), vp_q5k.size() * sizeof(block_q5_K), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(w->attn.o_proj, op_q5k.data(), op_q5k.size() * sizeof(block_q5_K), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(&w->attn.q_norm, q_norm.data(), ATTN_HEAD_DIM * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(&w->attn.k_norm, k_norm.data(), ATTN_HEAD_DIM * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(w->ffn.gate_proj, gate_q5k.data(), gate_q5k.size() * sizeof(block_q5_K), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(w->ffn.up_proj, up_q5k.data(), up_q5k.size() * sizeof(block_q5_K), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(w->ffn.down_proj, down_q5k.data(), down_q5k.size() * sizeof(block_q5_K), cudaMemcpyHostToDevice));

  float *d_hidden_in, *d_embed_in, *d_concat_buf, *d_cur, *d_cur_norm, *d_qz_buf, *d_kv_buf;
  float *d_attn_out, *d_mid_buf, *d_out;
  block_q8_K *d_concat_q8, *d_scratch_q8_5120, *d_cur_q8, *d_attn_q8, *d_mid_q8;
  CUDA_CHECK(cudaMalloc(&d_hidden_in, D_MODEL * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_embed_in, D_MODEL * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_concat_buf, MTP_FC_IN_DIM * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_cur, D_MODEL * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_cur_norm, D_MODEL * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_qz_buf, ATTN_QZ_DIM * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_kv_buf, 2 * ATTN_KV_DIM * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_attn_out, ATTN_Q_DIM * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_mid_buf, D_FFN * sizeof(float)));
  KvCache kv_cache({/*max_pos=*/8, /*window=*/8}, [](const CpuAttnJob&) {});
  CUDA_CHECK(cudaMalloc(&d_out, D_MODEL * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_concat_q8, BLOCKS_MTP_FC_IN * sizeof(block_q8_K)));
  CUDA_CHECK(cudaMalloc(&d_scratch_q8_5120, BLOCKS_PER_COL * sizeof(block_q8_K)));
  CUDA_CHECK(cudaMalloc(&d_cur_q8, BLOCKS_PER_COL * sizeof(block_q8_K)));
  CUDA_CHECK(cudaMalloc(&d_attn_q8, BLOCKS_ATTN_OUT * sizeof(block_q8_K)));
  CUDA_CHECK(cudaMalloc(&d_mid_q8, (D_FFN / QK_K) * sizeof(block_q8_K)));

  CUDA_CHECK(cudaMemcpy(d_hidden_in, hidden_in.data(), D_MODEL * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_embed_in, embed_in.data(), D_MODEL * sizeof(float), cudaMemcpyHostToDevice));

  launch_mtp_draft_step(0, w, d_hidden_in, d_embed_in, d_concat_buf, d_concat_q8, d_scratch_q8_5120, d_cur, d_cur_norm, d_cur_q8, d_qz_buf,
                        d_kv_buf, d_attn_out, d_attn_q8, d_mid_buf, d_mid_q8, kv_cache, /*pos=*/0, d_out);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> gpu_out(D_MODEL);
  CUDA_CHECK(cudaMemcpy(gpu_out.data(), d_out, D_MODEL * sizeof(float), cudaMemcpyDeviceToHost));

  // --- CPU reference, independent of the kernel code ---
  std::vector<float> normed_hidden(D_MODEL), normed_embed(D_MODEL), concat(MTP_FC_IN_DIM), cur(D_MODEL);
  cpu_rmsnorm_1pw(hidden_in.data(), pre_fc_norm_hidden.data(), D_MODEL, normed_hidden.data());
  cpu_rmsnorm_1pw(embed_in.data(), pre_fc_norm_embedding.data(), D_MODEL, normed_embed.data());
  // The HF MTP head concatenates [normed embedding, normed hidden], in that order.
  std::copy(normed_embed.begin(), normed_embed.end(), concat.begin());
  std::copy(normed_hidden.begin(), normed_hidden.end(), concat.begin() + D_MODEL);
  cpu_matvec_q5k(fc_dq.data(), D_MODEL, MTP_FC_IN_DIM, concat.data(), cur.data(), false);

  std::vector<float> cur_norm(D_MODEL);
  cpu_rmsnorm_1pw(cur.data(), input_layernorm.data(), D_MODEL, cur_norm.data());

  std::vector<float> qz(ATTN_QZ_DIM), kv(2 * ATTN_KV_DIM);
  cpu_matvec_q5k(qp_dq.data(), ATTN_QZ_DIM, D_MODEL, cur_norm.data(), qz.data(), false);
  cpu_matvec_q5k(kp_dq.data(), ATTN_KV_DIM, D_MODEL, cur_norm.data(), kv.data(), false);
  cpu_matvec_q5k(vp_dq.data(), ATTN_KV_DIM, D_MODEL, cur_norm.data(), kv.data() + ATTN_KV_DIM, false);

  // plain-multiply q/k norm + partial RoPE at pos 0 (angle always 0, RoPE is a no-op at pos 0,
  // so this also exercises the norm but not the rotation itself -- acceptable: RoPE's rotation
  // math is shared, unmodified code already proven in check_attn_decode.cu).
  std::vector<float> k_final(ATTN_KV_DIM), v_final(ATTN_KV_DIM);
  for (int h = 0; h < ATTN_KV_HEADS; ++h) {
    float buf[ATTN_HEAD_DIM];
    for (int d = 0; d < ATTN_HEAD_DIM; ++d) buf[d] = kv[h * ATTN_HEAD_DIM + d];
    float tmp[ATTN_HEAD_DIM];
    cpu_rmsnorm_plain(buf, k_norm.data(), ATTN_HEAD_DIM, tmp);
    for (int d = 0; d < ATTN_HEAD_DIM; ++d) k_final[h * ATTN_HEAD_DIM + d] = tmp[d];
    for (int d = 0; d < ATTN_HEAD_DIM; ++d) v_final[h * ATTN_HEAD_DIM + d] = kv[ATTN_KV_DIM + h * ATTN_HEAD_DIM + d];
  }
  std::vector<float> q_final(ATTN_Q_DIM);
  for (int h = 0; h < ATTN_Q_HEADS; ++h) {
    float buf[ATTN_HEAD_DIM];
    for (int d = 0; d < ATTN_HEAD_DIM; ++d) buf[d] = qz[h * 512 + d];
    float tmp[ATTN_HEAD_DIM];
    cpu_rmsnorm_plain(buf, q_norm.data(), ATTN_HEAD_DIM, tmp);
    for (int d = 0; d < ATTN_HEAD_DIM; ++d) q_final[h * ATTN_HEAD_DIM + d] = tmp[d];
  }

  // single cached position (0): causal self-attention over itself is a no-op softmax (weight 1.0)
  std::vector<float> attn_out(ATTN_Q_DIM);
  for (int h = 0; h < ATTN_Q_HEADS; ++h) {
    int kv_head = h / (ATTN_Q_HEADS / ATTN_KV_HEADS);
    for (int d = 0; d < ATTN_HEAD_DIM; ++d) {
      float v = v_final[kv_head * ATTN_HEAD_DIM + d];
      float z_raw = qz[h * 512 + ATTN_HEAD_DIM + d];
      float gate = 1.0f / (1.0f + std::exp(-z_raw));
      attn_out[h * ATTN_HEAD_DIM + d] = v * gate;
    }
  }
  cpu_matvec_q5k(op_dq.data(), D_MODEL, ATTN_Q_DIM, attn_out.data(), cur.data(), true);

  cpu_rmsnorm_1pw(cur.data(), post_attn_layernorm.data(), D_MODEL, cur_norm.data());
  std::vector<float> gate_v(D_FFN), up_v(D_FFN), mid(D_FFN);
  cpu_matvec_q5k(gate_dq.data(), D_FFN, D_MODEL, cur_norm.data(), gate_v.data(), false);
  cpu_matvec_q5k(up_dq.data(), D_FFN, D_MODEL, cur_norm.data(), up_v.data(), false);
  for (int i = 0; i < D_FFN; ++i) mid[i] = (gate_v[i] / (1.0f + std::exp(-gate_v[i]))) * up_v[i];
  cpu_matvec_q5k(down_dq.data(), D_MODEL, D_FFN, mid.data(), cur.data(), true);

  float max_diff = 0.0f;
  int worst = -1;
  for (int i = 0; i < D_MODEL; ++i) {
    float d = std::fabs(gpu_out[i] - cur[i]);
    if (d > max_diff) {
      max_diff = d;
      worst = i;
    }
  }
  float ref_scale = 0.0f;
  for (int i = 0; i < D_MODEL; ++i) ref_scale = std::max(ref_scale, std::fabs(cur[i]));
  printf("max abs diff: %.5f  (at dim %d, gpu=%.5f cpu=%.5f)  reference max magnitude: %.5f\n", max_diff, worst, gpu_out[worst], cur[worst],
         ref_scale);

  const bool pass = max_diff < 1e-2f * std::max(1.0f, ref_scale);
  printf("%s\n", pass ? "PASS" : "FAIL");
  return pass ? 0 : 1;
}
