// Packs lm_head, embed_tokens, final_norm, and the native MTP draft head.
// Supports --model-dir DIR, --out-dir DIR, --imatrix FILE, and --lm-head-q8 (Q8_32 lm_head).

#include <chrono>
#include <optional>
#include <string>

#include "../include/qwen38_imatrix.hpp"
#include "repack_common.hpp"

namespace qwen38 {

template <typename BlockT>
void verify_qw_matrix(const char* name, const uint16_t* bf16_src, int rows, int n_blocks, const BlockT* packed, const float* x) {
  const int cols = n_blocks * QK_K;
  double dot = 0.0, norm_ref = 0.0, norm_test = 0.0, diff_sq = 0.0;

#pragma omp parallel for schedule(static) reduction(+ : dot) reduction(+ : norm_ref) reduction(+ : norm_test) reduction(+ : diff_sq)
  for (int r = 0; r < rows; ++r) {
    const uint16_t* row = bf16_src + (size_t)r * cols;
    double ref = 0.0;
    for (int i = 0; i < cols; ++i) ref += (double)bf16_to_fp32(row[i]) * x[i];

    const BlockT* row_qw = packed + (size_t)r * n_blocks;
    double test = 0.0;
    float dequant[QK_K];
    for (int b = 0; b < n_blocks; ++b) {
      dequantize_block(&row_qw[b], dequant);
      const float* xb = x + (size_t)b * QK_K;
      for (int i = 0; i < QK_K; ++i) test += (double)dequant[i] * xb[i];
    }

    dot += ref * test;
    norm_ref += ref * ref;
    norm_test += test * test;
    double d = ref - test;
    diff_sq += d * d;
  }

  double cos_sim = dot / (std::sqrt(norm_ref) * std::sqrt(norm_test));
  double rel_err = std::sqrt(diff_sq / norm_ref);
  printf("  %-30s rows=%7d cosine_sim=%.6f rel_L2=%.5f\n", name, rows, cos_sim, rel_err);
}

}  // namespace qwen38

int main(int argc, char** argv) {
  using namespace qwen38;
  std::string model_dir = "./model";
  std::string out_dir = kRepackedDir;
  std::string imatrix_path;
  bool lm_head_q8 = false;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--model-dir" && i + 1 < argc)
      model_dir = argv[++i];
    else if (a == "--out-dir" && i + 1 < argc)
      out_dir = argv[++i];
    else if (a == "--imatrix" && i + 1 < argc)
      imatrix_path = argv[++i];
    else if (a == "--lm-head-q8")
      lm_head_q8 = true;
  }

  printf("=== Qwen 3.8 27B lm_head (%s) + embed_tokens + MTP draft head (%s) repacker ===\n\n", lm_head_q8 ? "Q8_32" : QWEN38_QUANT_NAME,
         QWEN38_QUANT_NAME);

  std::optional<ImatrixData> imatrix;
  std::vector<float> imp_final;
  if (!imatrix_path.empty()) {
    imatrix = ImatrixData::load(imatrix_path);
    imp_final = imatrix->mean_sq(imatrix->final_norm.data(), D_MODEL);
    printf("Loaded imatrix: %s (%llu tokens)\n", imatrix_path.c_str(), static_cast<unsigned long long>(imatrix->n_tokens));
  }

  make_dirs(out_dir);

  MultiShardLoader loader;
  if (!loader.init(model_dir, 18)) return 1;
  printf("[1/4] Mapped all 18 Safetensors shards.\n");

  auto t0 = std::chrono::high_resolution_clock::now();

  const uint16_t* bf16_lm_head = loader.must_get("lm_head.weight");
  std::vector<block_qw> lm_head_qw;
  std::vector<block_q8_32> lm_head_q8_buf;
  FILE* f_lm_head = fopen((out_dir + "/qwen38_lm_head.bin").c_str(), "wb");
  if (!f_lm_head) {
    fprintf(stderr, "Failed to open qwen38_lm_head.bin\n");
    return 1;
  }
  if (lm_head_q8) {
    lm_head_q8_buf.resize((size_t)VOCAB_SIZE * BLOCKS_PER_COL);
    quantize_matrix_bf16_to_q8_32(bf16_lm_head, VOCAB_SIZE, D_MODEL, lm_head_q8_buf.data());
    fwrite(lm_head_q8_buf.data(), sizeof(block_q8_32), lm_head_q8_buf.size(), f_lm_head);
    printf("[2/4] Packed lm_head: %d x %d -> %.2f GiB Q8_32.\n", VOCAB_SIZE, D_MODEL,
           lm_head_q8_buf.size() * sizeof(block_q8_32) / (1024.0 * 1024.0 * 1024.0));
  } else {
    lm_head_qw.resize((size_t)VOCAB_SIZE * BLOCKS_PER_COL);
    quantize_matrix_bf16_to_qw(bf16_lm_head, VOCAB_SIZE, D_MODEL, lm_head_qw.data(), imatrix ? imp_final.data() : nullptr);
    fwrite(lm_head_qw.data(), sizeof(block_qw), lm_head_qw.size(), f_lm_head);
    printf("[2/4] Packed lm_head: %d x %d -> %.2f GiB %s.\n", VOCAB_SIZE, D_MODEL,
           lm_head_qw.size() * sizeof(block_qw) / (1024.0 * 1024.0 * 1024.0), QWEN38_QUANT_NAME);
  }
  fclose(f_lm_head);

  const uint16_t* bf16_embed = loader.must_get("model.language_model.embed_tokens.weight");
  FILE* f_embed = fopen((out_dir + "/qwen38_embed_tokens.bin").c_str(), "wb");
  if (!f_embed) {
    fprintf(stderr, "Failed to open qwen38_embed_tokens.bin\n");
    return 1;
  }
  fwrite(bf16_embed, sizeof(uint16_t), (size_t)VOCAB_SIZE * D_MODEL, f_embed);
  fclose(f_embed);
  printf("[3/4] Copied embed_tokens: %d x %d BF16 (%.2f GiB, lossless).\n", VOCAB_SIZE, D_MODEL,
         (size_t)VOCAB_SIZE * D_MODEL * sizeof(uint16_t) / (1024.0 * 1024.0 * 1024.0));

  float final_norm[D_MODEL];
  convert_bf16_to_fp32_array(loader.must_get("model.language_model.norm.weight"), D_MODEL, final_norm);
  FILE* f_norm = fopen((out_dir + "/qwen38_final_norm.bin").c_str(), "wb");
  if (!f_norm) {
    fprintf(stderr, "Failed to open qwen38_final_norm.bin\n");
    return 1;
  }
  fwrite(final_norm, sizeof(float), D_MODEL, f_norm);
  fclose(f_norm);

  MTPHeadWeights* mtp = new MTPHeadWeights();
  convert_bf16_to_fp32_array(loader.must_get("mtp.norm.weight"), D_MODEL, mtp->norm_weight);
  convert_bf16_to_fp32_array(loader.must_get("mtp.pre_fc_norm_embedding.weight"), D_MODEL, mtp->pre_fc_norm_embedding);
  convert_bf16_to_fp32_array(loader.must_get("mtp.pre_fc_norm_hidden.weight"), D_MODEL, mtp->pre_fc_norm_hidden);
  quantize_matrix_bf16_to_qw(loader.must_get("mtp.fc.weight"), D_MODEL, MTP_FC_IN_DIM, mtp->fc_weight);

  convert_bf16_to_fp32_array(loader.must_get("mtp.layers.0.input_layernorm.weight"), D_MODEL, mtp->attn.input_layernorm);
  convert_bf16_to_fp32_array(loader.must_get("mtp.layers.0.post_attention_layernorm.weight"), D_MODEL, mtp->attn.post_attn_layernorm);
  quantize_matrix_bf16_to_qw(loader.must_get("mtp.layers.0.self_attn.q_proj.weight"), ATTN_QZ_DIM, D_MODEL, mtp->attn.q_proj);
  quantize_matrix_bf16_to_qw(loader.must_get("mtp.layers.0.self_attn.k_proj.weight"), ATTN_KV_DIM, D_MODEL, mtp->attn.k_proj);
  quantize_matrix_bf16_to_qw(loader.must_get("mtp.layers.0.self_attn.v_proj.weight"), ATTN_KV_DIM, D_MODEL, mtp->attn.v_proj);
  quantize_matrix_bf16_to_qw(loader.must_get("mtp.layers.0.self_attn.o_proj.weight"), D_MODEL, ATTN_Q_DIM, mtp->attn.o_proj);
  convert_bf16_to_fp32_array(loader.must_get("mtp.layers.0.self_attn.q_norm.weight"), ATTN_HEAD_DIM, mtp->attn.q_norm);
  convert_bf16_to_fp32_array(loader.must_get("mtp.layers.0.self_attn.k_norm.weight"), ATTN_HEAD_DIM, mtp->attn.k_norm);

  quantize_matrix_bf16_to_qw(loader.must_get("mtp.layers.0.mlp.gate_proj.weight"), D_FFN, D_MODEL, mtp->ffn.gate_proj);
  quantize_matrix_bf16_to_qw(loader.must_get("mtp.layers.0.mlp.up_proj.weight"), D_FFN, D_MODEL, mtp->ffn.up_proj);
  quantize_matrix_bf16_to_qw(loader.must_get("mtp.layers.0.mlp.down_proj.weight"), D_MODEL, D_FFN, mtp->ffn.down_proj);

  FILE* f_mtp = fopen((out_dir + "/qwen38_mtp_head.bin").c_str(), "wb");
  if (!f_mtp) {
    fprintf(stderr, "Failed to open qwen38_mtp_head.bin\n");
    return 1;
  }
  fwrite(mtp, sizeof(MTPHeadWeights), 1, f_mtp);
  fclose(f_mtp);
  printf("[4/4] Packed MTP draft head: %.2f MiB.\n", sizeof(MTPHeadWeights) / (1024.0 * 1024.0));

  auto t1 = std::chrono::high_resolution_clock::now();
  printf("\n=== Repack complete in %.2f sec. Verifying against lossless BF16... ===\n", std::chrono::duration<double>(t1 - t0).count());

  std::vector<float> x(D_FFN);
  for (int i = 0; i < D_FFN; ++i) x[i] = std::sin(i * 0.13f) * 0.5f;

  printf("\nlm_head:\n");
  if (lm_head_q8)
    verify_qw_matrix("lm_head.weight (Q8_32)", bf16_lm_head, VOCAB_SIZE, BLOCKS_PER_COL, lm_head_q8_buf.data(), x.data());
  else
    verify_qw_matrix("lm_head.weight", bf16_lm_head, VOCAB_SIZE, BLOCKS_PER_COL, lm_head_qw.data(), x.data());

  delete mtp;
  return 0;
}
