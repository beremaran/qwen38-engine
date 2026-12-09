#include <sys/stat.h>

#include <chrono>
#include <numeric>
#include <optional>
#include <string>

#include "../include/qwen38_imatrix.hpp"
#include "repack_common.hpp"

int main(int argc, char** argv) {
  using namespace qwen38;
  int max_layers = N_LAYERS;
  std::string out_dir = kRepackedDir;
  std::string model_dir = "./model";
  std::string imatrix_path;
  bool write_high_prec = false;

  int pos_arg = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--model-dir" && i + 1 < argc)
      model_dir = argv[++i];
    else if (a == "--out-dir" && i + 1 < argc)
      out_dir = argv[++i];
    else if (a == "--imatrix" && i + 1 < argc)
      imatrix_path = argv[++i];
    else if (a == "--high-prec-overlay")
      write_high_prec = true;
    else if (pos_arg == 0) {
      max_layers = std::atoi(argv[i]);
      ++pos_arg;
    } else if (pos_arg == 1) {
      out_dir = argv[i];
      ++pos_arg;
    }
  }

  printf("=== Qwen 3.8 27B Multi-Shard Offline Repacker (%s, %d / %d Layers%s%s) ===\n", QWEN38_QUANT_NAME, max_layers, N_LAYERS,
         imatrix_path.empty() ? "" : ", imatrix", write_high_prec ? ", +Q8_32 overlay" : "");

  std::optional<ImatrixData> imatrix;
  if (!imatrix_path.empty()) {
    imatrix = ImatrixData::load(imatrix_path);
    printf("Loaded imatrix: %s (%llu calibration tokens)\n", imatrix_path.c_str(), static_cast<unsigned long long>(imatrix->n_tokens));
  }

  make_dirs(out_dir);

  MultiShardLoader loader;
  if (!loader.init(model_dir, 18)) return 1;
  printf("[1/3] Mapped all 18 Safetensors shards cleanly (Vision tower ignored).\n");

  FILE* f_gpu = fopen((out_dir + "/qwen38_gpu_weights.bin").c_str(), "wb");
  FILE* f_cpu = fopen((out_dir + "/qwen38_cpu_neurons.bin").c_str(), "wb");
  FILE* f_down = fopen((out_dir + "/qwen38_cold_down.bin").c_str(), "wb");
  FILE* f_hp = write_high_prec ? fopen((out_dir + "/qwen38_high_prec.bin").c_str(), "wb") : nullptr;
  if (!f_gpu || !f_cpu || !f_down || (write_high_prec && !f_hp)) {
    fprintf(stderr, "Failed to open output files in %s\n", out_dir.c_str());
    return 1;
  }

  std::vector<NeuronPacket> layer_cpu_packets(D_FFN_CPU_SLICE);
  GPUFFNWeights* layer_gpu_ffn = new GPUFFNWeights();
  GPUDeltaNetWeights* deltanet_w = new GPUDeltaNetWeights();
  GPUFullAttnWeights* fullattn_w = new GPUFullAttnWeights();

  size_t total_gpu_bytes = 0;
  size_t total_cpu_bytes = 0;
  size_t total_hp_bytes = 0;
  auto t_start = std::chrono::high_resolution_clock::now();

  for (int l = 0; l < max_layers; ++l) {
    auto t_l0 = std::chrono::high_resolution_clock::now();
    std::string pfx = "model.language_model.layers." + std::to_string(l) + ".";
    bool is_full_attn = ((l + 1) % 4 == 0);  // Layers 3, 7, 11, ..., 63

    std::vector<float> imp_in, imp_attn, imp_post, imp_mid;
    if (imatrix) {
      imp_in = imatrix->mean_sq(imatrix->in_norm.data() + (size_t)l * D_MODEL, D_MODEL);
      imp_attn = imatrix->mean_sq(imatrix->attn_out.data() + (size_t)l * DELTANET_Z_DIM, DELTANET_Z_DIM);
      imp_post = imatrix->mean_sq(imatrix->post_norm.data() + (size_t)l * D_MODEL, D_MODEL);
      imp_mid = imatrix->mean_sq(imatrix->mlp_mid.data() + (size_t)l * D_FFN, D_FFN);
    }
    const float* p_in = imatrix ? imp_in.data() : nullptr;
    const float* p_attn = imatrix ? imp_attn.data() : nullptr;
    const float* p_post = imatrix ? imp_post.data() : nullptr;
    const float* p_mid = imatrix ? imp_mid.data() : nullptr;

    // PART A: Pack Attention / Gated DeltaNet Weights for Layer `l`
    if (!is_full_attn) {
      convert_bf16_to_fp32_array(loader.must_get(pfx + "input_layernorm.weight"), D_MODEL, deltanet_w->input_layernorm);
      convert_bf16_to_fp32_array(loader.must_get(pfx + "post_attention_layernorm.weight"), D_MODEL, deltanet_w->post_attn_layernorm);

      const uint16_t* bf16_qkv = loader.must_get(pfx + "linear_attn.in_proj_qkv.weight");
      quantize_matrix_bf16_to_qw(bf16_qkv, DELTANET_QKV_DIM, D_MODEL, deltanet_w->in_proj_qkv, p_in);
      quantize_matrix_bf16_to_qw(loader.must_get(pfx + "linear_attn.in_proj_z.weight"), DELTANET_Z_DIM, D_MODEL, deltanet_w->in_proj_z,
                                 p_in);
      quantize_matrix_bf16_to_qw(loader.must_get(pfx + "linear_attn.out_proj.weight"), D_MODEL, DELTANET_Z_DIM, deltanet_w->out_proj,
                                 p_attn);

      std::memcpy(deltanet_w->in_proj_a, loader.must_get(pfx + "linear_attn.in_proj_a.weight"), sizeof(deltanet_w->in_proj_a));
      std::memcpy(deltanet_w->in_proj_b, loader.must_get(pfx + "linear_attn.in_proj_b.weight"), sizeof(deltanet_w->in_proj_b));

      convert_bf16_to_fp32_array(loader.must_get(pfx + "linear_attn.conv1d.weight"), DELTANET_QKV_DIM * CONV_KERNEL,
                                 deltanet_w->conv1d_weight);
      convert_bf16_to_fp32_array(loader.must_get(pfx + "linear_attn.A_log"), DELTANET_V_HEADS, deltanet_w->A_log);
      convert_bf16_to_fp32_array(loader.must_get(pfx + "linear_attn.dt_bias"), DELTANET_V_HEADS, deltanet_w->dt_bias);
      convert_bf16_to_fp32_array(loader.must_get(pfx + "linear_attn.norm.weight"), DELTANET_HEAD_DIM, deltanet_w->norm_weight);

      fwrite(deltanet_w, sizeof(GPUDeltaNetWeights), 1, f_gpu);
      total_gpu_bytes += sizeof(GPUDeltaNetWeights);

      // High-precision overlay: every even DeltaNet layer's in_proj_qkv in Q8_32 (24 layers).
      if (f_hp && (l % 2 == 0)) {
        std::vector<block_q8_32> hp_qkv((size_t)DELTANET_QKV_DIM * BLOCKS_PER_COL);
        quantize_matrix_bf16_to_q8_32(bf16_qkv, DELTANET_QKV_DIM, D_MODEL, hp_qkv.data());
        fwrite(hp_qkv.data(), sizeof(block_q8_32), hp_qkv.size(), f_hp);
        total_hp_bytes += hp_qkv.size() * sizeof(block_q8_32);
      }
    } else {
      convert_bf16_to_fp32_array(loader.must_get(pfx + "input_layernorm.weight"), D_MODEL, fullattn_w->input_layernorm);
      convert_bf16_to_fp32_array(loader.must_get(pfx + "post_attention_layernorm.weight"), D_MODEL, fullattn_w->post_attn_layernorm);

      quantize_matrix_bf16_to_qw(loader.must_get(pfx + "self_attn.q_proj.weight"), ATTN_QZ_DIM, D_MODEL, fullattn_w->q_proj, p_in);
      quantize_matrix_bf16_to_qw(loader.must_get(pfx + "self_attn.k_proj.weight"), ATTN_KV_DIM, D_MODEL, fullattn_w->k_proj, p_in);
      const uint16_t* bf16_v = loader.must_get(pfx + "self_attn.v_proj.weight");
      quantize_matrix_bf16_to_qw(bf16_v, ATTN_KV_DIM, D_MODEL, fullattn_w->v_proj, p_in);
      quantize_matrix_bf16_to_qw(loader.must_get(pfx + "self_attn.o_proj.weight"), D_MODEL, ATTN_Q_DIM, fullattn_w->o_proj, p_attn);

      convert_bf16_to_fp32_array(loader.must_get(pfx + "self_attn.q_norm.weight"), ATTN_HEAD_DIM, fullattn_w->q_norm);
      convert_bf16_to_fp32_array(loader.must_get(pfx + "self_attn.k_norm.weight"), ATTN_HEAD_DIM, fullattn_w->k_norm);

      fwrite(fullattn_w, sizeof(GPUFullAttnWeights), 1, f_gpu);
      total_gpu_bytes += sizeof(GPUFullAttnWeights);

      // High-precision overlay: all 16 FullAttn layers' v_proj in Q8_32.
      if (f_hp) {
        std::vector<block_q8_32> hp_v((size_t)ATTN_KV_DIM * BLOCKS_PER_COL);
        quantize_matrix_bf16_to_q8_32(bf16_v, ATTN_KV_DIM, D_MODEL, hp_v.data());
        fwrite(hp_v.data(), sizeof(block_q8_32), hp_v.size(), f_hp);
        total_hp_bytes += hp_v.size() * sizeof(block_q8_32);
      }
    }

    // PART B: Hot-Sort & Pack the 17,408 MLP Neurons
    const uint16_t* bf16_gate = loader.must_get(pfx + "mlp.gate_proj.weight");
    const uint16_t* bf16_up = loader.must_get(pfx + "mlp.up_proj.weight");
    const uint16_t* bf16_down = loader.must_get(pfx + "mlp.down_proj.weight");

    std::vector<float> scores(D_FFN);
#pragma omp parallel for schedule(static)
    for (int j = 0; j < D_FFN; ++j) {
      double g_sq = 0.0, u_sq = 0.0, d_sq = 0.0;
      const uint16_t* g_row = bf16_gate + (size_t)j * D_MODEL;
      const uint16_t* u_row = bf16_up + (size_t)j * D_MODEL;
      for (int i = 0; i < D_MODEL; i += 4) {
        float g = bf16_to_fp32(g_row[i]);
        float u = bf16_to_fp32(u_row[i]);
        float d = bf16_to_fp32(bf16_down[(size_t)i * D_FFN + j]);
        g_sq += g * g;
        u_sq += u * u;
        d_sq += d * d;
      }
      scores[j] = (float)(std::sqrt(g_sq) * std::sqrt(u_sq) * std::sqrt(d_sq));
    }

    std::vector<int> perm(D_FFN);
    std::iota(perm.begin(), perm.end(), 0);
    std::sort(perm.begin(), perm.end(), [&](int a, int b) { return scores[a] > scores[b]; });

    // 1. Hot FFN neurons
#pragma omp parallel for schedule(static)
    for (int s = 0; s < D_FFN_GPU_SLICE; ++s) {
      int orig_j = perm[s];
      float buf[QK_K];
      const uint16_t* g_row = bf16_gate + (size_t)orig_j * D_MODEL;
      const uint16_t* u_row = bf16_up + (size_t)orig_j * D_MODEL;
      for (int b = 0; b < BLOCKS_PER_COL; ++b) {
        for (int k = 0; k < QK_K; ++k) buf[k] = bf16_to_fp32(g_row[b * QK_K + k]);
        quantize_block(buf, &layer_gpu_ffn->w_gate_gpu[s * BLOCKS_PER_COL + b], p_post ? p_post + b * QK_K : nullptr);

        for (int k = 0; k < QK_K; ++k) buf[k] = bf16_to_fp32(u_row[b * QK_K + k]);
        quantize_block(buf, &layer_gpu_ffn->w_up_gpu[s * BLOCKS_PER_COL + b], p_post ? p_post + b * QK_K : nullptr);
      }
    }

    // GPU W_down [5120 rows, D_FFN_GPU_SLICE hot columns] row-major
#pragma omp parallel for schedule(static)
    for (int r = 0; r < D_MODEL; ++r) {
      float buf[QK_K];
      const uint16_t* d_row = bf16_down + (size_t)r * D_FFN;
      for (int b = 0; b < BLOCKS_GPU_SLICE; ++b) {
        for (int k = 0; k < QK_K; ++k) buf[k] = bf16_to_fp32(d_row[perm[b * QK_K + k]]);
        quantize_block(buf, &layer_gpu_ffn->w_down_gpu[r * BLOCKS_GPU_SLICE + b], p_mid ? p_mid + b * QK_K : nullptr);
      }
    }

    // 2. Cold FFN neurons
#pragma omp parallel for schedule(static)
    for (int rank = 0; rank < D_FFN_CPU_SLICE; ++rank) {
      int orig_j = perm[D_FFN_GPU_SLICE + rank];
      const int striped_idx = rank;
      float buf[QK_K];
      const uint16_t* g_row = bf16_gate + (size_t)orig_j * D_MODEL;
      const uint16_t* u_row = bf16_up + (size_t)orig_j * D_MODEL;
      for (int b = 0; b < BLOCKS_PER_COL; ++b) {
        for (int k = 0; k < QK_K; ++k) buf[k] = bf16_to_fp32(g_row[b * QK_K + k]);
        quantize_block(buf, &layer_gpu_ffn->w_gate_cpu[striped_idx * BLOCKS_PER_COL + b], p_post ? p_post + b * QK_K : nullptr);

        for (int k = 0; k < QK_K; ++k) buf[k] = bf16_to_fp32(u_row[b * QK_K + k]);
        quantize_block(buf, &layer_cpu_packets[striped_idx].w_up_row[b], p_post ? p_post + b * QK_K : nullptr);

        for (int k = 0; k < QK_K; ++k) {
          int row_idx = b * QK_K + k;
          buf[k] = bf16_to_fp32(bf16_down[(size_t)row_idx * D_FFN + orig_j]);
        }
        quantize_block(buf, &layer_cpu_packets[striped_idx].w_down_col[b]);
      }
    }

    // 3. Cold down_proj quantized along K (cold neurons in perm order)
    std::vector<block_qw> cold_down((size_t)D_MODEL * BLOCKS_CPU_SLICE);
#pragma omp parallel for schedule(static)
    for (int r = 0; r < D_MODEL; ++r) {
      float buf[QK_K];
      const uint16_t* d_row = bf16_down + (size_t)r * D_FFN;
      for (int b = 0; b < BLOCKS_CPU_SLICE; ++b) {
        for (int k = 0; k < QK_K; ++k) buf[k] = bf16_to_fp32(d_row[perm[D_FFN_GPU_SLICE + b * QK_K + k]]);
        quantize_block(buf, &cold_down[(size_t)r * BLOCKS_CPU_SLICE + b], p_mid ? p_mid + (D_FFN_GPU_SLICE + b * QK_K) : nullptr);
      }
    }

    // High-precision overlay: every even layer's full down_proj [D_MODEL, D_FFN] in Q8_32 (32 layers).
    if (f_hp && (l % 2 == 0)) {
      std::vector<block_q8_32> hp_down((size_t)D_MODEL * BLOCKS_FULL_FFN);
#pragma omp parallel for schedule(static)
      for (int r = 0; r < D_MODEL; ++r) {
        float buf[QK_K];
        const uint16_t* d_row = bf16_down + (size_t)r * D_FFN;
        for (int b = 0; b < BLOCKS_FULL_FFN; ++b) {
          for (int k = 0; k < QK_K; ++k) buf[k] = bf16_to_fp32(d_row[perm[b * QK_K + k]]);
          quantize_block_q8_32(buf, &hp_down[(size_t)r * BLOCKS_FULL_FFN + b]);
        }
      }
      fwrite(hp_down.data(), sizeof(block_q8_32), hp_down.size(), f_hp);
      total_hp_bytes += hp_down.size() * sizeof(block_q8_32);
    }

    fwrite(layer_gpu_ffn, sizeof(GPUFFNWeights), 1, f_gpu);
    fwrite(layer_cpu_packets.data(), sizeof(NeuronPacket), D_FFN_CPU_SLICE, f_cpu);
    fwrite(cold_down.data(), sizeof(block_qw), cold_down.size(), f_down);
    total_gpu_bytes += sizeof(GPUFFNWeights);
    total_cpu_bytes += D_FFN_CPU_SLICE * sizeof(NeuronPacket);

    auto t_l1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t_l1 - t_l0).count();
    printf("  Layer %2d/%2d [%-10s] repacked in %5.1f ms | GPU Blob: %6.2f GB | CPU Blob: %6.2f GB\n", l + 1, max_layers,
           is_full_attn ? "FullAttn" : "DeltaNet", ms, total_gpu_bytes / (1024.0 * 1024.0 * 1024.0),
           total_cpu_bytes / (1024.0 * 1024.0 * 1024.0));
  }

  fclose(f_gpu);
  fclose(f_cpu);
  fclose(f_down);
  if (f_hp) fclose(f_hp);
  auto t_end = std::chrono::high_resolution_clock::now();
  double total_sec = std::chrono::duration<double>(t_end - t_start).count();

  printf("\n=== Repack Complete in %.2f seconds! ===\n", total_sec);
  printf("VRAM Weight Blob (%s/qwen38_gpu_weights.bin) : %.2f GiB\n", out_dir.c_str(), total_gpu_bytes / (1024.0 * 1024.0 * 1024.0));
  printf("DDR5 Neuron Blob (%s/qwen38_cpu_neurons.bin) : %.2f GiB\n", out_dir.c_str(), total_cpu_bytes / (1024.0 * 1024.0 * 1024.0));
  if (write_high_prec) {
    printf("Q8_32 Overlay    (%s/qwen38_high_prec.bin)   : %.2f GiB\n", out_dir.c_str(), total_hp_bytes / (1024.0 * 1024.0 * 1024.0));
  }
  return 0;
}
