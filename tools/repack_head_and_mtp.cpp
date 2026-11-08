// Packs the three pieces milestone 7 never shipped with: lm_head, the raw
// embed_tokens table, and the native multi-token-prediction (MTP) draft
// head. All three are CPU-resident (see MTPHeadWeights in qwen38_common.hpp
// for why), written to repacked/qwen38_{lm_head,embed_tokens,mtp_head}.bin.

#include "repack_common.hpp"
#include <chrono>

namespace qwen38 {

// Verifies one Q5_K-packed matrix against its lossless BF16 source by
// comparing dot products with a fixed dense fp32 activation, in double
// precision. Deliberately skips Q8_K activation quantization so this
// isolates repacking error from the (already-characterized elsewhere)
// activation-quantization error.
void verify_q5k_matrix(const char* name, const uint16_t* bf16_src, int rows, int n_blocks,
                        const block_q5_K* packed, const float* x) {
    const int cols = n_blocks * QK_K;
    double dot = 0.0, norm_ref = 0.0, norm_test = 0.0, diff_sq = 0.0;

    #pragma omp parallel for schedule(static) reduction(+:dot) reduction(+:norm_ref) reduction(+:norm_test) reduction(+:diff_sq)
    for (int r = 0; r < rows; ++r) {
        const uint16_t* row = bf16_src + (size_t)r * cols;
        double ref = 0.0;
        for (int i = 0; i < cols; ++i) ref += (double)bf16_to_fp32(row[i]) * x[i];

        const block_q5_K* row_q5 = packed + (size_t)r * n_blocks;
        double test = 0.0;
        float dequant[QK_K];
        for (int b = 0; b < n_blocks; ++b) {
            dequantize_block_q5_K(&row_q5[b], dequant);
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

} // namespace qwen38

int main() {
    using namespace qwen38;
    printf("=== Qwen 3.8 27B lm_head + embed_tokens + MTP draft head repacker ===\n\n");

    mkdir("./repacked", 0755);

    MultiShardLoader loader;
    if (!loader.init("./model", 18)) return 1;
    printf("[1/4] Mapped all 18 Safetensors shards.\n");

    auto t0 = std::chrono::high_resolution_clock::now();

    // --- lm_head: [VOCAB_SIZE, D_MODEL] Q5_K, same shape of work as a cold FFN neuron row ---
    const uint16_t* bf16_lm_head = loader.must_get("lm_head.weight");
    std::vector<block_q5_K> lm_head_q5k((size_t)VOCAB_SIZE * BLOCKS_PER_COL);
    quantize_matrix_bf16_to_q5K(bf16_lm_head, VOCAB_SIZE, D_MODEL, lm_head_q5k.data());

    FILE* f_lm_head = fopen("./repacked/qwen38_lm_head.bin", "wb");
    if (!f_lm_head) { fprintf(stderr, "Failed to open qwen38_lm_head.bin\n"); return 1; }
    fwrite(lm_head_q5k.data(), sizeof(block_q5_K), lm_head_q5k.size(), f_lm_head);
    fclose(f_lm_head);
    printf("[2/4] Packed lm_head: %d x %d -> %.2f GiB Q5_K.\n",
           VOCAB_SIZE, D_MODEL, lm_head_q5k.size() * sizeof(block_q5_K) / (1024.0 * 1024.0 * 1024.0));

    // --- embed_tokens: raw BF16 passthrough, it's only ever a per-token row gather ---
    const uint16_t* bf16_embed = loader.must_get("model.language_model.embed_tokens.weight");
    FILE* f_embed = fopen("./repacked/qwen38_embed_tokens.bin", "wb");
    if (!f_embed) { fprintf(stderr, "Failed to open qwen38_embed_tokens.bin\n"); return 1; }
    fwrite(bf16_embed, sizeof(uint16_t), (size_t)VOCAB_SIZE * D_MODEL, f_embed);
    fclose(f_embed);
    printf("[3/4] Copied embed_tokens: %d x %d BF16 (%.2f GiB, lossless).\n",
           VOCAB_SIZE, D_MODEL, (size_t)VOCAB_SIZE * D_MODEL * sizeof(uint16_t) / (1024.0 * 1024.0 * 1024.0));

    // --- final norm, applied right before lm_head; milestone 7b never packed this either ---
    float final_norm[D_MODEL];
    convert_bf16_to_fp32_array(loader.must_get("model.language_model.norm.weight"), D_MODEL, final_norm);
    FILE* f_norm = fopen("./repacked/qwen38_final_norm.bin", "wb");
    if (!f_norm) { fprintf(stderr, "Failed to open qwen38_final_norm.bin\n"); return 1; }
    fwrite(final_norm, sizeof(float), D_MODEL, f_norm);
    fclose(f_norm);

    // --- MTP draft head ---
    MTPHeadWeights* mtp = new MTPHeadWeights();

    convert_bf16_to_fp32_array(loader.must_get("mtp.norm.weight"), D_MODEL, mtp->norm_weight);
    convert_bf16_to_fp32_array(loader.must_get("mtp.pre_fc_norm_embedding.weight"), D_MODEL, mtp->pre_fc_norm_embedding);
    convert_bf16_to_fp32_array(loader.must_get("mtp.pre_fc_norm_hidden.weight"), D_MODEL, mtp->pre_fc_norm_hidden);
    quantize_matrix_bf16_to_q5K(loader.must_get("mtp.fc.weight"), D_MODEL, MTP_FC_IN_DIM, mtp->fc_weight);

    convert_bf16_to_fp32_array(loader.must_get("mtp.layers.0.input_layernorm.weight"), D_MODEL, mtp->attn.input_layernorm);
    convert_bf16_to_fp32_array(loader.must_get("mtp.layers.0.post_attention_layernorm.weight"), D_MODEL, mtp->attn.post_attn_layernorm);
    quantize_matrix_bf16_to_q5K(loader.must_get("mtp.layers.0.self_attn.q_proj.weight"), ATTN_QZ_DIM, D_MODEL, mtp->attn.q_proj);
    quantize_matrix_bf16_to_q5K(loader.must_get("mtp.layers.0.self_attn.k_proj.weight"), ATTN_KV_DIM, D_MODEL, mtp->attn.k_proj);
    quantize_matrix_bf16_to_q5K(loader.must_get("mtp.layers.0.self_attn.v_proj.weight"), ATTN_KV_DIM, D_MODEL, mtp->attn.v_proj);
    quantize_matrix_bf16_to_q5K(loader.must_get("mtp.layers.0.self_attn.o_proj.weight"), D_MODEL, ATTN_Q_DIM, mtp->attn.o_proj);
    convert_bf16_to_fp32_array(loader.must_get("mtp.layers.0.self_attn.q_norm.weight"), ATTN_HEAD_DIM, mtp->attn.q_norm);
    convert_bf16_to_fp32_array(loader.must_get("mtp.layers.0.self_attn.k_norm.weight"), ATTN_HEAD_DIM, mtp->attn.k_norm);

    quantize_matrix_bf16_to_q5K(loader.must_get("mtp.layers.0.mlp.gate_proj.weight"), D_FFN, D_MODEL, mtp->ffn.gate_proj);
    quantize_matrix_bf16_to_q5K(loader.must_get("mtp.layers.0.mlp.up_proj.weight"), D_FFN, D_MODEL, mtp->ffn.up_proj);
    quantize_matrix_bf16_to_q5K(loader.must_get("mtp.layers.0.mlp.down_proj.weight"), D_MODEL, D_FFN, mtp->ffn.down_proj);

    FILE* f_mtp = fopen("./repacked/qwen38_mtp_head.bin", "wb");
    if (!f_mtp) { fprintf(stderr, "Failed to open qwen38_mtp_head.bin\n"); return 1; }
    fwrite(mtp, sizeof(MTPHeadWeights), 1, f_mtp);
    fclose(f_mtp);
    printf("[4/4] Packed MTP draft head: %.2f MiB.\n", sizeof(MTPHeadWeights) / (1024.0 * 1024.0));

    auto t1 = std::chrono::high_resolution_clock::now();
    printf("\n=== Repack complete in %.2f sec. Verifying against lossless BF16... ===\n",
           std::chrono::duration<double>(t1 - t0).count());

    // --- Verification: a fixed dense activation, reused at whatever width each tensor needs ---
    std::vector<float> x(D_FFN); // widest input any tensor below takes is D_FFN (down_proj)
    for (int i = 0; i < D_FFN; ++i) x[i] = std::sin(i * 0.13f) * 0.5f;

    printf("\nlm_head / embed_tokens:\n");
    verify_q5k_matrix("lm_head.weight", bf16_lm_head, VOCAB_SIZE, BLOCKS_PER_COL, lm_head_q5k.data(), x.data());

    bool embed_ok = true;
    for (int sample : {0, 1, 12345, VOCAB_SIZE / 2, VOCAB_SIZE - 1}) {
        const uint16_t* src_row = bf16_embed + (size_t)sample * D_MODEL;
        std::vector<uint16_t> readback(D_MODEL);
        FILE* f = fopen("./repacked/qwen38_embed_tokens.bin", "rb");
        fseek(f, (long)sample * D_MODEL * sizeof(uint16_t), SEEK_SET);
        size_t nread = fread(readback.data(), sizeof(uint16_t), D_MODEL, f);
        fclose(f);
        if (nread != (size_t)D_MODEL || std::memcmp(src_row, readback.data(), D_MODEL * sizeof(uint16_t)) != 0) embed_ok = false;
    }
    printf("  embed_tokens.weight            5 sampled rows, byte-exact readback: %s\n", embed_ok ? "PASS" : "FAIL");

    printf("\nMTP draft head (vs. lossless BF16):\n");
    verify_q5k_matrix("mtp.fc.weight", loader.must_get("mtp.fc.weight"), D_MODEL, BLOCKS_MTP_FC_IN, mtp->fc_weight, x.data());
    verify_q5k_matrix("mtp.self_attn.q_proj", loader.must_get("mtp.layers.0.self_attn.q_proj.weight"), ATTN_QZ_DIM, BLOCKS_PER_COL, mtp->attn.q_proj, x.data());
    verify_q5k_matrix("mtp.self_attn.k_proj", loader.must_get("mtp.layers.0.self_attn.k_proj.weight"), ATTN_KV_DIM, BLOCKS_PER_COL, mtp->attn.k_proj, x.data());
    verify_q5k_matrix("mtp.self_attn.v_proj", loader.must_get("mtp.layers.0.self_attn.v_proj.weight"), ATTN_KV_DIM, BLOCKS_PER_COL, mtp->attn.v_proj, x.data());
    verify_q5k_matrix("mtp.self_attn.o_proj", loader.must_get("mtp.layers.0.self_attn.o_proj.weight"), D_MODEL, BLOCKS_ATTN_OUT, mtp->attn.o_proj, x.data());
    verify_q5k_matrix("mtp.mlp.gate_proj", loader.must_get("mtp.layers.0.mlp.gate_proj.weight"), D_FFN, BLOCKS_PER_COL, mtp->ffn.gate_proj, x.data());
    verify_q5k_matrix("mtp.mlp.up_proj", loader.must_get("mtp.layers.0.mlp.up_proj.weight"), D_FFN, BLOCKS_PER_COL, mtp->ffn.up_proj, x.data());
    verify_q5k_matrix("mtp.mlp.down_proj", loader.must_get("mtp.layers.0.mlp.down_proj.weight"), D_MODEL, D_FFN / QK_K, mtp->ffn.down_proj, x.data());

    delete mtp;
    return embed_ok ? 0 : 1;
}
