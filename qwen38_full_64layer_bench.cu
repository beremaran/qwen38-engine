#include "qwen38_common.hpp"
#include "include/qwen38_mtp_kernels.cuh"
#include "include/zen4_kernels.hpp"
#include <array>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <thread>
#include <vector>
#include <algorithm>
#include <omp.h>

#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "\n[FATAL CUDA ERROR] at %s:%d -> %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        fflush(stderr); \
        exit(1); \
    } \
} while(0)

namespace qwen38 {

static __global__ void cuda_argmax_248320_kernel(
    const float* __restrict__ d_logits,
    int* __restrict__ d_best_id
) {
    __shared__ float s_val[256];
    __shared__ int   s_idx[256];

    const int tid = threadIdx.x;
    float best_v = -1e30f;
    int   best_i = 0;

    for (int i = tid; i < VOCAB_SIZE; i += 256) {
        float v = d_logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_val[tid + stride] > s_val[tid]) {
                s_val[tid] = s_val[tid + stride];
                s_idx[tid] = s_idx[tid + stride];
            }
        }
        __syncthreads();
    }
    if (tid == 0) *d_best_id = s_idx[0];
}

} // namespace qwen38

struct Vocab {
    std::vector<uint8_t> blob;
    std::vector<std::pair<uint32_t, uint32_t>> offsets;

    bool load(const char* path) {
        FILE* f = fopen(path, "rb");
        if (!f) return false;
        uint32_t count;
        if (fread(&count, sizeof(count), 1, f) != 1) { fclose(f); return false; }
        offsets.resize(count);
        fseek(f, 0, SEEK_END);
        long total = ftell(f);
        fseek(f, 0, SEEK_SET);
        blob.resize((size_t)total);
        if (fread(blob.data(), 1, (size_t)total, f) != (size_t)total) { fclose(f); return false; }
        fclose(f);

        size_t pos = sizeof(uint32_t);
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t len;
            std::memcpy(&len, blob.data() + pos, sizeof(len));
            offsets[i] = {(uint32_t)(pos + sizeof(len)), len};
            pos += sizeof(len) + len;
        }
        return true;
    }

    void print_token(int id) const {
        if (id < 0 || (size_t)id >= offsets.size()) return;
        fwrite(blob.data() + offsets[id].first, 1, offsets[id].second, stdout);
    }
};

int main() {
    using namespace qwen38;
    printf("=== Qwen 3.8 27B FULL 64-LAYER ENGINE (Batched GPU+CPU Co-Execution) ===\n\n");

    FILE* f_cpu = fopen("./repacked/qwen38_cpu_neurons.bin", "rb");
    if (!f_cpu) return 1;
    const size_t total_cpu_packets = (size_t)N_LAYERS * D_FFN_CPU_SLICE;
    const size_t total_cpu_bytes   = total_cpu_packets * sizeof(NeuronPacket_Q5K);

    auto t_ram0 = std::chrono::high_resolution_clock::now();
    NeuronPacket_Q5K* ram_cpu_neurons = (NeuronPacket_Q5K*)aligned_alloc(2 * 1024 * 1024, total_cpu_bytes);
    madvise(ram_cpu_neurons, total_cpu_bytes, MADV_HUGEPAGE);

    for (int l = 0; l < N_LAYERS; ++l) {
        if (fread(ram_cpu_neurons + (size_t)l * D_FFN_CPU_SLICE, sizeof(NeuronPacket_Q5K), D_FFN_CPU_SLICE, f_cpu) != D_FFN_CPU_SLICE) return 1;
    }
    fclose(f_cpu);
    auto t_ram1 = std::chrono::high_resolution_clock::now();
    printf("[1/3] Loaded 5.59 GiB of CPU Neurons into Physical DDR5 HugePages in %.2f sec!\n",
           std::chrono::duration<double>(t_ram1 - t_ram0).count());

    FILE* f_gpu = fopen("./repacked/qwen38_gpu_weights.bin", "rb");
    if (!f_gpu) return 1;

    std::vector<GPUDeltaNetWeights*> d_deltanet_layers(N_LAYERS, nullptr);
    std::vector<GPUFullAttnWeights*> d_fullattn_layers(N_LAYERS, nullptr);
    std::vector<GPUFFNWeights*>      d_ffn_layers(N_LAYERS, nullptr);

    GPUDeltaNetWeights* tmp_dn  = new GPUDeltaNetWeights();
    GPUFullAttnWeights* tmp_fa  = new GPUFullAttnWeights();
    GPUFFNWeights*      tmp_ffn = new GPUFFNWeights();

    auto t_load0 = std::chrono::high_resolution_clock::now();
    for (int l = 0; l < N_LAYERS; ++l) {
        bool is_full_attn = ((l + 1) % 4 == 0);
        if (!is_full_attn) {
            if (fread(tmp_dn, sizeof(GPUDeltaNetWeights), 1, f_gpu) != 1) exit(1);
            CUDA_CHECK(cudaMalloc(&d_deltanet_layers[l], sizeof(GPUDeltaNetWeights)));
            CUDA_CHECK(cudaMemcpy(d_deltanet_layers[l], tmp_dn, sizeof(GPUDeltaNetWeights), cudaMemcpyHostToDevice));
        } else {
            if (fread(tmp_fa, sizeof(GPUFullAttnWeights), 1, f_gpu) != 1) exit(1);
            CUDA_CHECK(cudaMalloc(&d_fullattn_layers[l], sizeof(GPUFullAttnWeights)));
            CUDA_CHECK(cudaMemcpy(d_fullattn_layers[l], tmp_fa, sizeof(GPUFullAttnWeights), cudaMemcpyHostToDevice));
        }
        if (fread(tmp_ffn, sizeof(GPUFFNWeights), 1, f_gpu) != 1) exit(1);
        CUDA_CHECK(cudaMalloc(&d_ffn_layers[l], sizeof(GPUFFNWeights)));
        CUDA_CHECK(cudaMemcpy(d_ffn_layers[l], tmp_ffn, sizeof(GPUFFNWeights), cudaMemcpyHostToDevice));
    }
    fclose(f_gpu);
    delete tmp_dn; delete tmp_fa; delete tmp_ffn;

    auto t_load1 = std::chrono::high_resolution_clock::now();
    printf("[2/3] Loaded 10.04 GiB of 64-Layer GPU Weights into RTX 4070 Ti Super in %.2f sec!\n",
           std::chrono::duration<double>(t_load1 - t_load0).count());

    auto t_head0 = std::chrono::high_resolution_clock::now();

    block_q5_K* d_lm_head_q5k = nullptr;
    {
        std::vector<block_q5_K> lm_head_q5k((size_t)VOCAB_SIZE * BLOCKS_PER_COL);
        FILE* f = fopen("./repacked/qwen38_lm_head.bin", "rb");
        if (!f) return 1;
        if (fread(lm_head_q5k.data(), sizeof(block_q5_K), lm_head_q5k.size(), f) != lm_head_q5k.size()) return 1;
        fclose(f);
        CUDA_CHECK(cudaMalloc(&d_lm_head_q5k, lm_head_q5k.size() * sizeof(block_q5_K)));
        CUDA_CHECK(cudaMemcpy(d_lm_head_q5k, lm_head_q5k.data(), lm_head_q5k.size() * sizeof(block_q5_K), cudaMemcpyHostToDevice));
    }

    std::vector<uint16_t> embed_tokens_bf16((size_t)VOCAB_SIZE * D_MODEL);
    {
        FILE* f = fopen("./repacked/qwen38_embed_tokens.bin", "rb");
        if (!f) return 1;
        if (fread(embed_tokens_bf16.data(), sizeof(uint16_t), embed_tokens_bf16.size(), f) != embed_tokens_bf16.size()) return 1;
        fclose(f);
    }

    float *d_final_norm_1pw, *d_mtp_norm_1pw;
    CUDA_CHECK(cudaMalloc(&d_final_norm_1pw, D_MODEL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mtp_norm_1pw,   D_MODEL * sizeof(float)));
    {
        std::vector<float> final_norm(D_MODEL);
        FILE* f = fopen("./repacked/qwen38_final_norm.bin", "rb");
        if (!f) return 1;
        if (fread(final_norm.data(), sizeof(float), D_MODEL, f) != (size_t)D_MODEL) return 1;
        fclose(f);
        CUDA_CHECK(cudaMemcpy(d_final_norm_1pw, final_norm.data(), D_MODEL * sizeof(float), cudaMemcpyHostToDevice));
    }

    Vocab vocab;
    if (!vocab.load("./repacked/qwen38_vocab.bin")) return 1;

    MTPHeadWeights* d_mtp = nullptr;
    {
        MTPHeadWeights* tmp_mtp = new MTPHeadWeights();
        FILE* f = fopen("./repacked/qwen38_mtp_head.bin", "rb");
        if (!f) return 1;
        if (fread(tmp_mtp, sizeof(MTPHeadWeights), 1, f) != 1) return 1;
        fclose(f);
        CUDA_CHECK(cudaMemcpy(d_mtp_norm_1pw, tmp_mtp->norm_weight, D_MODEL * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_mtp, sizeof(MTPHeadWeights)));
        CUDA_CHECK(cudaMemcpy(d_mtp, tmp_mtp, sizeof(MTPHeadWeights), cudaMemcpyHostToDevice));
        delete tmp_mtp;
    }

    auto t_head1 = std::chrono::high_resolution_clock::now();
    printf("[2b/3] Loaded lm_head (0.81 GiB to VRAM) + embed_tokens (2.37 GiB RAM) + MTP in %.2f sec.\n",
           std::chrono::duration<double>(t_head1 - t_head0).count());

    float *d_x, *d_x_norm, *d_qkv_z_buf, *d_z_buf, *d_attn_out, *d_mid_gpu, *d_gate_vals_3x, *d_cpu_partials;
    float *d_deltanet_states, *d_deltanet_conv_history, *d_kv_cache, *d_logits;
    int   *d_best_id;
    block_q8_K *d_x_q8, *d_attn_q8, *d_mid_q8;
    uint64_t *d_active_bitmask;

    CUDA_CHECK(cudaMalloc(&d_x,               D_MODEL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x_norm,          D_MODEL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qkv_z_buf,       ATTN_QZ_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_z_buf,           DELTANET_Z_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_attn_out,        ATTN_Q_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mid_gpu,         D_FFN_GPU_SLICE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gate_vals_3x,    N_SPEC_DRAFT * D_FFN_CPU_SLICE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cpu_partials,    8 * D_MODEL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_deltanet_states, (size_t)48 * 48 * 128 * 128 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_deltanet_conv_history, (size_t)48 * DELTANET_QKV_DIM * (CONV_KERNEL - 1) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kv_cache,        (size_t)FULL_ATTN_LAYERS * KV_MAX_POS * 2 * ATTN_KV_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_logits,          VOCAB_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_best_id,         sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_x_q8,            BLOCKS_PER_COL * sizeof(block_q8_K)));
    CUDA_CHECK(cudaMalloc(&d_attn_q8,         BLOCKS_ATTN_OUT * sizeof(block_q8_K)));
    CUDA_CHECK(cudaMalloc(&d_mid_q8,          BLOCKS_GPU_SLICE * sizeof(block_q8_K)));
    CUDA_CHECK(cudaMalloc(&d_active_bitmask,  TOTAL_MASK_WORDS * sizeof(uint64_t)));

    CUDA_CHECK(cudaMemset(d_deltanet_states, 0, (size_t)48 * 48 * 128 * 128 * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_deltanet_conv_history, 0, (size_t)48 * DELTANET_QKV_DIM * (CONV_KERNEL - 1) * sizeof(float)));

    float*      d_x_spec[N_SPEC_DRAFT];
    block_q8_K* d_x_q8_spec[N_SPEC_DRAFT];
    float*      d_mid_spec[N_SPEC_DRAFT];
    block_q8_K* d_mid_q8_spec[N_SPEC_DRAFT];
    for (int t = 0; t < N_SPEC_DRAFT; ++t) {
        CUDA_CHECK(cudaMalloc(&d_x_spec[t],      D_MODEL * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_x_q8_spec[t],   BLOCKS_PER_COL * sizeof(block_q8_K)));
        CUDA_CHECK(cudaMalloc(&d_mid_spec[t],    D_FFN_GPU_SLICE * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_mid_q8_spec[t], BLOCKS_GPU_SLICE * sizeof(block_q8_K)));
    }
    float* d_cpu_partials_spec;
    CUDA_CHECK(cudaMalloc(&d_cpu_partials_spec, 8 * N_SPEC_DRAFT * D_MODEL * sizeof(float)));

    float *d_deltanet_states_snap0, *d_deltanet_states_snap1;
    float *d_deltanet_hist_snap0,   *d_deltanet_hist_snap1;
    CUDA_CHECK(cudaMalloc(&d_deltanet_states_snap0, (size_t)48 * 48 * 128 * 128 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_deltanet_states_snap1, (size_t)48 * 48 * 128 * 128 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_deltanet_hist_snap0,   (size_t)48 * DELTANET_QKV_DIM * (CONV_KERNEL - 1) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_deltanet_hist_snap1,   (size_t)48 * DELTANET_QKV_DIM * (CONV_KERNEL - 1) * sizeof(float)));

    float *d_mtp_concat, *d_mtp_cur, *d_mtp_cur_norm, *d_mtp_qz, *d_mtp_kv, *d_mtp_attn_out, *d_mtp_mid;
    float *d_mtp_kv_cache, *d_mtp_scratch_kv, *d_mtp_hidden_chain0, *d_mtp_hidden_chain1, *d_mtp_embed_in;
    block_q8_K *d_mtp_concat_q8, *d_mtp_scratch_q8_5120, *d_mtp_cur_q8, *d_mtp_attn_q8, *d_mtp_mid_q8;
    CUDA_CHECK(cudaMalloc(&d_mtp_concat,    MTP_FC_IN_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mtp_cur,       D_MODEL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mtp_cur_norm,  D_MODEL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mtp_qz,        ATTN_QZ_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mtp_kv,        2 * ATTN_KV_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mtp_attn_out,  ATTN_Q_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mtp_mid,       D_FFN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mtp_kv_cache,  (size_t)KV_MAX_POS * 2 * ATTN_KV_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mtp_scratch_kv,2 * ATTN_KV_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mtp_hidden_chain0, D_MODEL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mtp_hidden_chain1, D_MODEL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mtp_embed_in,  D_MODEL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mtp_concat_q8,         BLOCKS_MTP_FC_IN * sizeof(block_q8_K)));
    CUDA_CHECK(cudaMalloc(&d_mtp_scratch_q8_5120,   BLOCKS_PER_COL * sizeof(block_q8_K)));
    CUDA_CHECK(cudaMalloc(&d_mtp_cur_q8,            BLOCKS_PER_COL * sizeof(block_q8_K)));
    CUDA_CHECK(cudaMalloc(&d_mtp_attn_q8,           BLOCKS_ATTN_OUT * sizeof(block_q8_K)));
    CUDA_CHECK(cudaMalloc(&d_mtp_mid_q8,            (D_FFN / QK_K) * sizeof(block_q8_K)));

    const int PROMPT_IDS[] = {760, 6511, 314, 9338, 369}; // "The capital of France is"
    constexpr int PROMPT_LEN = sizeof(PROMPT_IDS) / sizeof(PROMPT_IDS[0]);
    constexpr int NUM_GENERATE = 12;
    constexpr float ADAPTIVE_GATE_FACTOR = 1.15f;

    std::vector<float> h_x_stage(D_MODEL);
    std::vector<int> generated_ids;

    CpuSpinControl* ctrl = new CpuSpinControl();
    const size_t dma_aligned_size = (sizeof(PinnedDmaData) + 4095) & ~size_t(4095);
    PinnedDmaData* dma = (PinnedDmaData*)aligned_alloc(4096, dma_aligned_size);
    std::memset(dma, 0, dma_aligned_size);
    CUDA_CHECK(cudaHostRegister(dma, dma_aligned_size, cudaHostRegisterDefault));

    std::vector<std::thread> workers;
    for (int c = 0; c < 8; ++c) {
        workers.emplace_back(zen4_full_engine_worker, c, ctrl, dma, ram_cpu_neurons);
    }

    cudaStream_t stream_main;
    CUDA_CHECK(cudaStreamCreate(&stream_main));
    std::this_thread::sleep_for(std::chrono::milliseconds(10));

    printf("[3/3] Running MTP Speculative Decode (1-Read Batched GPU FFN/Gate + Concurrent CPU Overlap)...\n\n");
    fflush(stdout);

    int global_step = 0;
    long long total_active_cpu_neurons = 0;
    long long total_layer_dispatches = 0;

    auto embed_to_device = [&](int token_id, float* d_target) {
        for (int i = 0; i < D_MODEL; ++i) {
            h_x_stage[i] = bf16_to_fp32(embed_tokens_bf16[(size_t)token_id * D_MODEL + i]);
        }
        CUDA_CHECK(cudaMemcpy(d_target, h_x_stage.data(), D_MODEL * sizeof(float), cudaMemcpyHostToDevice));
    };

    auto gpu_lm_head_argmax = [&](float* d_hidden, const float* d_norm_w) -> int {
        cuda_rmsnorm_and_quant_q8K_kernel<<<1, 256, 0, stream_main>>>(d_hidden, d_norm_w, d_x_norm, d_x_q8);
        cuda_matvec_q5K_kernel<BLOCKS_PER_COL><<<VOCAB_SIZE / 8, 256, 0, stream_main>>>(
            d_lm_head_q5k, d_x_q8, d_logits, VOCAB_SIZE, false
        );
        cuda_argmax_248320_kernel<<<1, 256, 0, stream_main>>>(d_logits, d_best_id);
        int best_id = 0;
        CUDA_CHECK(cudaMemcpyAsync(&best_id, d_best_id, sizeof(int), cudaMemcpyDeviceToHost, stream_main));
        CUDA_CHECK(cudaStreamSynchronize(stream_main));
        return best_id;
    };
    auto lm_head_argmax     = [&](float* d_hidden) { return gpu_lm_head_argmax(d_hidden, d_final_norm_1pw); };
    auto mtp_lm_head_argmax = [&](float* d_hidden) { return gpu_lm_head_argmax(d_hidden, d_mtp_norm_1pw); };

    auto mtp_draft_at_pos = [&](const float* d_hidden_prev, int next_token_id, int mtp_pos, float* d_hidden_out, bool compute_argmax) -> int {
        embed_to_device(next_token_id, d_mtp_embed_in);
        launch_mtp_draft_step(
            stream_main, d_mtp, d_hidden_prev, d_mtp_embed_in,
            d_mtp_concat, d_mtp_concat_q8, d_mtp_scratch_q8_5120,
            d_mtp_cur, d_mtp_cur_norm, d_mtp_cur_q8,
            d_mtp_qz, d_mtp_kv,
            d_mtp_attn_out, d_mtp_attn_q8,
            d_mtp_mid, d_mtp_mid_q8,
            /*d_kv_cache_base=*/d_mtp_kv_cache,
            /*kv_num_pos=*/mtp_pos + 1,
            /*write_pos=*/mtp_pos,
            /*d_scratch_kv_slot=*/d_mtp_scratch_kv,
            /*rope_pos=*/mtp_pos,
            d_hidden_out
        );
        if (!compute_argmax) {
            CUDA_CHECK(cudaStreamSynchronize(stream_main));
            return -1;
        }
        return mtp_lm_head_argmax(d_hidden_out);
    };

    auto run_single_token_pass = [&](int pos, int token_id, float* d_xt) {
        embed_to_device(token_id, d_xt);
        dma->batch_mode = 1;
        int dn_idx = 0, fa_idx = 0;
        for (int l = 0; l < N_LAYERS; ++l) {
            const bool is_full_attn = ((l + 1) % 4 == 0);
            if (!is_full_attn) {
                launch_deltanet_layer(
                    stream_main, d_deltanet_layers[l], d_xt, d_x_norm, d_x_q8, d_qkv_z_buf, d_z_buf,
                    d_deltanet_states + (size_t)dn_idx * (48 * 128 * 128),
                    d_deltanet_conv_history + (size_t)dn_idx * (DELTANET_QKV_DIM * (CONV_KERNEL - 1)),
                    d_attn_out, d_attn_q8
                );
                dn_idx++;
            } else {
                float* d_kv_layer = d_kv_cache + (size_t)fa_idx * (size_t)KV_MAX_POS * 2 * ATTN_KV_DIM;
                launch_full_attn_layer(
                    stream_main, d_fullattn_layers[l], d_xt, d_x_norm, d_x_q8, d_qkv_z_buf, d_z_buf,
                    d_kv_layer, pos, d_attn_out, d_attn_q8
                );
                fa_idx++;
            }

            GPUFFNWeights* w_ffn = d_ffn_layers[l];
            const float* post_norm_w = is_full_attn ? d_fullattn_layers[l]->post_attn_layernorm
                                                     : d_deltanet_layers[l]->post_attn_layernorm;
            cuda_rmsnorm_and_quant_q8K_kernel<<<1, 256, 0, stream_main>>>(d_xt, post_norm_w, d_x_norm, d_x_q8);

            launch_ffn_gate_kernel(stream_main, w_ffn->w_gate_cpu, d_x_q8, d_gate_vals_3x, d_active_bitmask, ADAPTIVE_GATE_FACTOR);
            CUDA_CHECK(cudaMemcpyAsync(dma->x_q8[0],        d_x_q8,           sizeof(dma->x_q8[0]),        cudaMemcpyDeviceToHost, stream_main));
            CUDA_CHECK(cudaMemcpyAsync(dma->active_bitmask, d_active_bitmask, sizeof(dma->active_bitmask), cudaMemcpyDeviceToHost, stream_main));
            CUDA_CHECK(cudaMemcpyAsync(dma->gate_vals[0],   d_gate_vals_3x,   sizeof(dma->gate_vals[0]),   cudaMemcpyDeviceToHost, stream_main));
            CUDA_CHECK(cudaStreamSynchronize(stream_main));

            ctrl->cpu_done_count.store(0, std::memory_order_relaxed);
            ctrl->cpu_start_layer.store(global_step++, std::memory_order_release);

            launch_ffn_gpu_hot_kernel(stream_main, w_ffn->w_gate_gpu, w_ffn->w_up_gpu, d_x_q8, d_mid_gpu);
            cuda_quantize_vec_to_q8K_kernel<BLOCKS_GPU_SLICE><<<1, 32, 0, stream_main>>>(d_mid_gpu, d_mid_q8);
            cuda_matvec_q5K_kernel<BLOCKS_GPU_SLICE><<<640, 256, 0, stream_main>>>(
                w_ffn->w_down_gpu, d_mid_q8, d_xt, D_MODEL, true
            );

            while (ctrl->cpu_done_count.load(std::memory_order_acquire) < 8) _mm_pause();
            for (int c = 0; c < 8; ++c) {
                CUDA_CHECK(cudaMemcpyAsync(d_cpu_partials + (size_t)c * D_MODEL, dma->y_cpu_partials[c][0],
                                            D_MODEL * sizeof(float), cudaMemcpyHostToDevice, stream_main));
            }
            cuda_add_cpu_partials_kernel<<<20, 256, 0, stream_main>>>(d_xt, d_cpu_partials);
            CUDA_CHECK(cudaStreamSynchronize(stream_main));

            for (int w = 0; w < TOTAL_MASK_WORDS; ++w) total_active_cpu_neurons += __builtin_popcountll(dma->active_bitmask[w]);
            total_layer_dispatches++;
        }
    };

    // OPTIMIZED 3-TOKEN SPECULATIVE BATCH:
    // 1. Evaluates Attention/DeltaNet for t=0..2.
    // 2. Reads w_gate_cpu ONCE from VRAM for all 3 tokens (launch_ffn_gate_batch3_kernel).
    // 3. Wakes the 7800X3D immediately!
    // 4. CONCURRENTLY while 7800X3D runs: GPU reads w_gate_gpu, w_up_gpu, and w_down_gpu ONCE from VRAM for all 3 tokens!
    auto run_speculative_batch = [&](const int pos[N_SPEC_DRAFT], const int tok_ids[N_SPEC_DRAFT]) -> std::array<int, N_SPEC_DRAFT> {
        for (int t = 0; t < N_SPEC_DRAFT; ++t) embed_to_device(tok_ids[t], d_x_spec[t]);
        dma->batch_mode = N_SPEC_DRAFT;

        int dn_idx = 0, fa_idx = 0;
        for (int l = 0; l < N_LAYERS; ++l) {
            const bool is_full_attn = ((l + 1) % 4 == 0);

            for (int t = 0; t < N_SPEC_DRAFT; ++t) {
                if (!is_full_attn) {
                    float* state_slice = d_deltanet_states        + (size_t)dn_idx * (48 * 128 * 128);
                    float* hist_slice  = d_deltanet_conv_history   + (size_t)dn_idx * (DELTANET_QKV_DIM * (CONV_KERNEL - 1));
                    launch_deltanet_layer(
                        stream_main, d_deltanet_layers[l], d_x_spec[t], d_x_norm, d_x_q8, d_qkv_z_buf, d_z_buf,
                        state_slice, hist_slice, d_attn_out, d_attn_q8
                    );
                    if (t == 0) {
                        CUDA_CHECK(cudaMemcpyAsync(d_deltanet_states_snap0 + (size_t)dn_idx * (48 * 128 * 128), state_slice,
                                                    48 * 128 * 128 * sizeof(float), cudaMemcpyDeviceToDevice, stream_main));
                        CUDA_CHECK(cudaMemcpyAsync(d_deltanet_hist_snap0 + (size_t)dn_idx * (DELTANET_QKV_DIM * (CONV_KERNEL - 1)), hist_slice,
                                                    DELTANET_QKV_DIM * (CONV_KERNEL - 1) * sizeof(float), cudaMemcpyDeviceToDevice, stream_main));
                    } else if (t == 1) {
                        CUDA_CHECK(cudaMemcpyAsync(d_deltanet_states_snap1 + (size_t)dn_idx * (48 * 128 * 128), state_slice,
                                                    48 * 128 * 128 * sizeof(float), cudaMemcpyDeviceToDevice, stream_main));
                        CUDA_CHECK(cudaMemcpyAsync(d_deltanet_hist_snap1 + (size_t)dn_idx * (DELTANET_QKV_DIM * (CONV_KERNEL - 1)), hist_slice,
                                                    DELTANET_QKV_DIM * (CONV_KERNEL - 1) * sizeof(float), cudaMemcpyDeviceToDevice, stream_main));
                    }
                } else {
                    float* d_kv_layer = d_kv_cache + (size_t)fa_idx * (size_t)KV_MAX_POS * 2 * ATTN_KV_DIM;
                    launch_full_attn_layer(
                        stream_main, d_fullattn_layers[l], d_x_spec[t], d_x_norm, d_x_q8, d_qkv_z_buf, d_z_buf,
                        d_kv_layer, pos[t], d_attn_out, d_attn_q8
                    );
                }
            }

            GPUFFNWeights* w_ffn = d_ffn_layers[l];
            const float* post_norm_w = is_full_attn ? d_fullattn_layers[l]->post_attn_layernorm
                                                     : d_deltanet_layers[l]->post_attn_layernorm;

            // 1. RMSNorm + Q8_K quantize all 3 tokens
            for (int t = 0; t < N_SPEC_DRAFT; ++t) {
                cuda_rmsnorm_and_quant_q8K_kernel<<<1, 256, 0, stream_main>>>(d_x_spec[t], post_norm_w, d_x_norm, d_x_q8_spec[t]);
            }

            // 2. Read w_gate_cpu ONCE from VRAM for all 3 tokens!
            launch_ffn_gate_batch3_kernel(
                stream_main, w_ffn->w_gate_cpu,
                d_x_q8_spec[0], d_x_q8_spec[1], d_x_q8_spec[2],
                d_gate_vals_3x, d_active_bitmask, ADAPTIVE_GATE_FACTOR
            );

            // 3. Single DMA burst + Single sync to wake the 7800X3D immediately!
            for (int t = 0; t < N_SPEC_DRAFT; ++t) {
                CUDA_CHECK(cudaMemcpyAsync(dma->x_q8[t], d_x_q8_spec[t], sizeof(dma->x_q8[t]), cudaMemcpyDeviceToHost, stream_main));
            }
            CUDA_CHECK(cudaMemcpyAsync(dma->active_bitmask, d_active_bitmask, sizeof(dma->active_bitmask), cudaMemcpyDeviceToHost, stream_main));
            CUDA_CHECK(cudaMemcpyAsync(dma->gate_vals,      d_gate_vals_3x,   sizeof(dma->gate_vals),      cudaMemcpyDeviceToHost, stream_main));
            CUDA_CHECK(cudaStreamSynchronize(stream_main));

            ctrl->cpu_done_count.store(0, std::memory_order_relaxed);
            ctrl->cpu_start_layer.store(global_step++, std::memory_order_release);

            // 4. CONCURRENTLY on GPU while 7800X3D streams DDR5:
            //    Read w_gate_gpu, w_up_gpu, and w_down_gpu ONCE from VRAM for all 3 tokens!
            launch_ffn_gpu_hot_batch3_kernel(
                stream_main, w_ffn->w_gate_gpu, w_ffn->w_up_gpu,
                d_x_q8_spec[0], d_x_q8_spec[1], d_x_q8_spec[2],
                d_mid_spec[0], d_mid_spec[1], d_mid_spec[2]
            );
            for (int t = 0; t < N_SPEC_DRAFT; ++t) {
                cuda_quantize_vec_to_q8K_kernel<BLOCKS_GPU_SLICE><<<1, 32, 0, stream_main>>>(d_mid_spec[t], d_mid_q8_spec[t]);
            }
            cuda_matvec_q5K_batch3_kernel<BLOCKS_GPU_SLICE><<<640, 256, 0, stream_main>>>(
                w_ffn->w_down_gpu,
                d_mid_q8_spec[0], d_mid_q8_spec[1], d_mid_q8_spec[2],
                d_x_spec[0], d_x_spec[1], d_x_spec[2],
                D_MODEL, true
            );

            // 5. Wait for 7800X3D to finish and merge all 3 tokens!
            while (ctrl->cpu_done_count.load(std::memory_order_acquire) < 8) _mm_pause();

            CUDA_CHECK(cudaMemcpyAsync(d_cpu_partials_spec, dma->y_cpu_partials, sizeof(dma->y_cpu_partials), cudaMemcpyHostToDevice, stream_main));
            cuda_add_cpu_partials_batch_kernel<<<20, 256, 0, stream_main>>>(d_x_spec[0], d_x_spec[1], d_x_spec[2], d_cpu_partials_spec);
            CUDA_CHECK(cudaStreamSynchronize(stream_main));

            for (int w = 0; w < TOTAL_MASK_WORDS; ++w) total_active_cpu_neurons += __builtin_popcountll(dma->active_bitmask[w]);
            total_layer_dispatches++;

            if (!is_full_attn) dn_idx++; else fa_idx++;
        }

        return { lm_head_argmax(d_x_spec[0]), lm_head_argmax(d_x_spec[1]), lm_head_argmax(d_x_spec[2]) };
    };

    auto restore_deltanet_snapshot = [&](int which) {
        float* snap_state = (which == 0) ? d_deltanet_states_snap0 : d_deltanet_states_snap1;
        float* snap_hist  = (which == 0) ? d_deltanet_hist_snap0   : d_deltanet_hist_snap1;
        CUDA_CHECK(cudaMemcpyAsync(d_deltanet_states, snap_state,
                                    (size_t)48 * 48 * 128 * 128 * sizeof(float), cudaMemcpyDeviceToDevice, stream_main));
        CUDA_CHECK(cudaMemcpyAsync(d_deltanet_conv_history, snap_hist,
                                    (size_t)48 * DELTANET_QKV_DIM * (CONV_KERNEL - 1) * sizeof(float), cudaMemcpyDeviceToDevice, stream_main));
        CUDA_CHECK(cudaStreamSynchronize(stream_main));
    };

    for (int p = 0; p < PROMPT_LEN - 1; ++p) {
        run_single_token_pass(p, PROMPT_IDS[p], d_x);
        if (p + 1 < PROMPT_LEN - 1) {
            mtp_draft_at_pos(d_x, PROMPT_IDS[p + 1], p, d_mtp_hidden_chain0, /*compute_argmax=*/false);
        }
        printf("  [Prefill pos %d] fed token %d (\"", p, PROMPT_IDS[p]);
        vocab.print_token(PROMPT_IDS[p]);
        printf("\")\n");
    }
    fflush(stdout);

    int cur_pos    = PROMPT_LEN - 1;
    int tok_anchor = PROMPT_IDS[PROMPT_LEN - 1];
    int num_steps  = 0;
    int total_drafts_accepted = 0;

    auto t_gen0 = std::chrono::high_resolution_clock::now();

    while ((int)generated_ids.size() < NUM_GENERATE) {
        int draft0 = mtp_draft_at_pos(d_x, tok_anchor, cur_pos - 1, d_mtp_hidden_chain0, /*compute_argmax=*/true);
        int draft1 = mtp_draft_at_pos(d_mtp_hidden_chain0, draft0, cur_pos, d_mtp_hidden_chain1, /*compute_argmax=*/true);

        const int pos3[N_SPEC_DRAFT]  = {cur_pos, cur_pos + 1, cur_pos + 2};
        const int toks3[N_SPEC_DRAFT] = {tok_anchor, draft0, draft1};
        std::array<int, N_SPEC_DRAFT> real_next = run_speculative_batch(pos3, toks3);

        int K = 0;
        if (real_next[0] == draft0) {
            K = 1;
            if (real_next[1] == draft1) {
                K = 2;
            }
        }
        total_drafts_accepted += K;

        printf("  [Step %2d @ pos %2d] K=%d/2 | draft=[%d, %d] vs real=[%d, %d, %d] -> emitted: \"",
               num_steps, cur_pos, K, draft0, draft1, real_next[0], real_next[1], real_next[2]);

        for (int i = 0; i <= K && (int)generated_ids.size() < NUM_GENERATE; ++i) {
            generated_ids.push_back(real_next[i]);
            vocab.print_token(real_next[i]);
        }
        printf("\"\n");
        fflush(stdout);

        if (K < 2) {
            restore_deltanet_snapshot(K);
        }
        CUDA_CHECK(cudaMemcpy(d_x, d_x_spec[K], D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice));

        if (K >= 1) {
            mtp_draft_at_pos(d_x_spec[0], draft0, cur_pos, d_mtp_hidden_chain0, /*compute_argmax=*/false);
        }
        if (K == 2) {
            mtp_draft_at_pos(d_x_spec[1], draft1, cur_pos + 1, d_mtp_hidden_chain0, /*compute_argmax=*/false);
        }

        tok_anchor = real_next[K];
        cur_pos   += (K + 1);
        num_steps++;
    }

    auto t_gen1 = std::chrono::high_resolution_clock::now();
    double total_token_ms = std::chrono::duration<double, std::milli>(t_gen1 - t_gen0).count();

    printf("\n=== Full generated text ===\n\"The capital of France is");
    for (int id : generated_ids) vocab.print_token(id);
    printf("\"\n");

    ctrl->shutdown_flag.store(1, std::memory_order_relaxed);
    ctrl->cpu_start_layer.store(global_step + 100, std::memory_order_release);
    for (auto& th : workers) th.join();

    double avg_tok_ms = total_token_ms / (double)generated_ids.size();
    double avg_active = (double)total_active_cpu_neurons / (double)total_layer_dispatches;

    printf("\n=== MTP Speculative Decode Summary (Real Qwen 3.8 27B Weights) ===\n");
    printf("Generation steps : %d for %zu tokens (%.2f tokens/step average, %d/%d drafts accepted)\n",
           num_steps, generated_ids.size(), (double)generated_ids.size() / num_steps,
           total_drafts_accepted, num_steps * 2);
    printf("Avg Active Cold CPU Neurons / Layer-Dispatch : %.0f / %d (%.1f%% Cold Slice)\n",
           avg_active, D_FFN_CPU_SLICE, 100.0 * avg_active / D_FFN_CPU_SLICE);
    printf("End-to-End Generation Latency   : %.2f ms total, %.2f ms/token (%.1f tok/s)\n",
           total_token_ms, avg_tok_ms, 1000.0 / avg_tok_ms);

    CUDA_CHECK(cudaHostUnregister(dma));
    free(dma);
    delete ctrl;
    free(ram_cpu_neurons);
    return 0;
}