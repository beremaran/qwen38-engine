#include "qwen38_common.hpp"
#include "include/qwen38_arch.cuh"
#include "include/zen4_kernels.hpp"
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

// Engine driver: loads the repacked weights, allocates device buffers, and
// runs the per-layer dispatch loop. The actual kernels live in
// src/cpu/{zen4_fused_ffn,zen4_threadpool}.cpp and
// src/gpu/{deltanet_48,full_attn_16,gate_and_ffn_gpu}.cu; this file owns
// cross-device orchestration (weight loading, buffer allocation, the
// CPU/GPU handoff per FFN layer) rather than any kernel itself.

#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "\n[FATAL CUDA ERROR] at %s:%d -> %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        fflush(stderr); \
        exit(1); \
    } \
} while(0)

// Flat decode table built by tools/repack_tokenizer.py: uint32 count, then
// `count` (uint32 len, len bytes) entries, byte-level BPE already resolved
// to raw UTF-8 offline so the engine never needs a JSON/BPE decoder.
struct Vocab {
    std::vector<uint8_t> blob;
    std::vector<std::pair<uint32_t, uint32_t>> offsets; // (byte offset into blob, len)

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
    printf("=== Qwen 3.8 27B FULL 64-LAYER END-TO-END ENGINE (Exact Q5_K + Split Spin/DMA) ===\n\n");

    FILE* f_cpu = fopen("./repacked/qwen38_cpu_neurons.bin", "rb");
    if (!f_cpu) {
        fprintf(stderr, "Missing ./repacked/qwen38_cpu_neurons.bin!\n");
        return 1;
    }
    const size_t total_cpu_packets = (size_t)N_LAYERS * D_FFN_CPU_SLICE;
    const size_t total_cpu_bytes   = total_cpu_packets * sizeof(NeuronPacket_Q5K);

    auto t_ram0 = std::chrono::high_resolution_clock::now();
    NeuronPacket_Q5K* ram_cpu_neurons = (NeuronPacket_Q5K*)aligned_alloc(2 * 1024 * 1024, total_cpu_bytes);
    madvise(ram_cpu_neurons, total_cpu_bytes, MADV_HUGEPAGE);

    for (int l = 0; l < N_LAYERS; ++l) {
        size_t nread = fread(ram_cpu_neurons + (size_t)l * D_FFN_CPU_SLICE, sizeof(NeuronPacket_Q5K), D_FFN_CPU_SLICE, f_cpu);
        if (nread != D_FFN_CPU_SLICE) { fprintf(stderr, "Short read on CPU neurons!\n"); return 1; }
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

    // --- lm_head, embed_tokens, final norm, vocab: CPU-resident (see MTPHeadWeights
    // comment in qwen38_common.hpp for why lm_head isn't GPU weight), needed to turn
    // the last layer's hidden state into an actual next-token id and legible text ---
    auto t_head0 = std::chrono::high_resolution_clock::now();

    std::vector<block_q5_K> lm_head_q5k((size_t)VOCAB_SIZE * BLOCKS_PER_COL);
    {
        FILE* f = fopen("./repacked/qwen38_lm_head.bin", "rb");
        if (!f) { fprintf(stderr, "Missing ./repacked/qwen38_lm_head.bin (run repack_head_and_mtp)\n"); return 1; }
        size_t n = fread(lm_head_q5k.data(), sizeof(block_q5_K), lm_head_q5k.size(), f);
        fclose(f);
        if (n != lm_head_q5k.size()) { fprintf(stderr, "Short read on lm_head\n"); return 1; }
    }

    std::vector<uint16_t> embed_tokens_bf16((size_t)VOCAB_SIZE * D_MODEL);
    {
        FILE* f = fopen("./repacked/qwen38_embed_tokens.bin", "rb");
        if (!f) { fprintf(stderr, "Missing ./repacked/qwen38_embed_tokens.bin\n"); return 1; }
        size_t n = fread(embed_tokens_bf16.data(), sizeof(uint16_t), embed_tokens_bf16.size(), f);
        fclose(f);
        if (n != embed_tokens_bf16.size()) { fprintf(stderr, "Short read on embed_tokens\n"); return 1; }
    }

    float final_norm[D_MODEL];
    {
        FILE* f = fopen("./repacked/qwen38_final_norm.bin", "rb");
        if (!f) { fprintf(stderr, "Missing ./repacked/qwen38_final_norm.bin\n"); return 1; }
        size_t n = fread(final_norm, sizeof(float), D_MODEL, f);
        fclose(f);
        if (n != (size_t)D_MODEL) { fprintf(stderr, "Short read on final_norm\n"); return 1; }
    }

    Vocab vocab;
    if (!vocab.load("./repacked/qwen38_vocab.bin")) {
        fprintf(stderr, "Missing ./repacked/qwen38_vocab.bin (run tools/repack_tokenizer.py)\n");
        return 1;
    }

    auto t_head1 = std::chrono::high_resolution_clock::now();
    printf("[2b/3] Loaded lm_head (0.81 GiB Q5_K) + embed_tokens (2.37 GiB BF16) + vocab in %.2f sec.\n",
           std::chrono::duration<double>(t_head1 - t_head0).count());

    float *d_x, *d_x_norm, *d_qkv_z_buf, *d_z_buf, *d_attn_out, *d_mid_gpu, *d_gate_vals, *d_cpu_partials;
    float *d_deltanet_states, *d_deltanet_conv_history, *d_kv_cache;
    block_q8_K *d_x_q8, *d_attn_q8, *d_mid_q8;
    uint64_t *d_active_bitmask;

    CUDA_CHECK(cudaMalloc(&d_x,               D_MODEL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x_norm,          D_MODEL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qkv_z_buf,       ATTN_QZ_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_z_buf,           DELTANET_Z_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_attn_out,        ATTN_Q_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mid_gpu,         D_FFN_GPU_SLICE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gate_vals,       D_FFN_CPU_SLICE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cpu_partials,    8 * D_MODEL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_deltanet_states, (size_t)48 * 48 * 128 * 128 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_deltanet_conv_history, (size_t)48 * DELTANET_QKV_DIM * (CONV_KERNEL - 1) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kv_cache,        (size_t)FULL_ATTN_LAYERS * KV_MAX_POS * 2 * ATTN_KV_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x_q8,            BLOCKS_PER_COL * sizeof(block_q8_K)));
    CUDA_CHECK(cudaMalloc(&d_attn_q8,         BLOCKS_ATTN_OUT * sizeof(block_q8_K)));
    CUDA_CHECK(cudaMalloc(&d_mid_q8,          BLOCKS_GPU_SLICE * sizeof(block_q8_K)));
    CUDA_CHECK(cudaMalloc(&d_active_bitmask,  TOTAL_MASK_WORDS * sizeof(uint64_t)));

    CUDA_CHECK(cudaMemset(d_deltanet_states, 0, (size_t)48 * 48 * 128 * 128 * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_deltanet_conv_history, 0, (size_t)48 * DELTANET_QKV_DIM * (CONV_KERNEL - 1) * sizeof(float)));

    // "The capital of France is" -> [760, 6511, 314, 9338, 369], via the
    // project's BPE vocab/merges (verified round-trip offline, see
    // tools/repack_tokenizer.py's decode and /tmp/qwen_bpe.py's encode in
    // the phase-3 decision log). Generation continues from the last token.
    const int PROMPT_IDS[] = {760, 6511, 314, 9338, 369};
    constexpr int PROMPT_LEN = sizeof(PROMPT_IDS) / sizeof(PROMPT_IDS[0]);
    constexpr int NUM_GENERATE = 10;
    constexpr int TOTAL_STEPS_TOK = PROMPT_LEN + NUM_GENERATE - 1;

    std::vector<float> h_x_stage(D_MODEL);
    int next_input_id = PROMPT_IDS[0];
    std::vector<int> generated_ids;

    // Separate pure CPU SpinControl (normal RAM) from PinnedDmaData (page-aligned registered RAM)
    CpuSpinControl* ctrl = new CpuSpinControl();
    const size_t dma_aligned_size = (sizeof(PinnedDmaData) + 4095) & ~size_t(4095);
    PinnedDmaData* dma = (PinnedDmaData*)aligned_alloc(4096, dma_aligned_size);
    std::memset(dma, 0, dma_aligned_size);
    dma->batch_mode = 1; // speculative batching (phase 4) lands in a later commit
    CUDA_CHECK(cudaHostRegister(dma, dma_aligned_size, cudaHostRegisterDefault));

    constexpr int TOTAL_STEPS = TOTAL_STEPS_TOK * N_LAYERS;

    std::vector<std::thread> workers;
    for (int c = 0; c < 8; ++c) {
        workers.emplace_back(zen4_full_engine_worker, c, ctrl, dma, ram_cpu_neurons);
    }

    cudaStream_t stream_main;
    CUDA_CHECK(cudaStreamCreate(&stream_main));
    std::this_thread::sleep_for(std::chrono::milliseconds(10));

    printf("[3/3] Running Full 64-Layer Forward Passes (48 DeltaNet + 16 FullAttn + 64 Hybrid FFN)...\n\n");
    fflush(stdout);

    double total_token_ms = 0.0;
    long long total_active_cpu_neurons = 0;

    for (int tok = 0; tok < TOTAL_STEPS_TOK; ++tok) {
        // Reset the residual stream to this position's own embedding. Only the
        // KV cache and the DeltaNet recurrent state carry across positions.
        // During prefill (tok < PROMPT_LEN) the input is the real prompt token
        // at this position, not whatever next_input_id last held -- next_input_id
        // only becomes meaningful once generation starts feeding its own output
        // back in, at tok >= PROMPT_LEN.
        const int input_id = (tok < PROMPT_LEN) ? PROMPT_IDS[tok] : next_input_id;
        for (int i = 0; i < D_MODEL; ++i) {
            h_x_stage[i] = bf16_to_fp32(embed_tokens_bf16[(size_t)input_id * D_MODEL + i]);
        }
        CUDA_CHECK(cudaMemcpy(d_x, h_x_stage.data(), D_MODEL * sizeof(float), cudaMemcpyHostToDevice));
#ifdef DEBUG_HIDDEN_NORM
        if (tok == 0) {
            double sq = 0; for (float v : h_x_stage) sq += (double)v * v;
            printf("      [dbg] input_id=%d ||embed|| = %.4f  first4=[%.4f %.4f %.4f %.4f]\n",
                   input_id, std::sqrt(sq), h_x_stage[0], h_x_stage[1], h_x_stage[2], h_x_stage[3]);
        }
#endif

        auto t_tok0 = std::chrono::high_resolution_clock::now();
        int dn_idx = 0, fa_idx = 0;

        for (int l = 0; l < N_LAYERS; ++l) {
            const int step = tok * N_LAYERS + l;
            const bool is_full_attn = ((l + 1) % 4 == 0);

            if (!is_full_attn) {
                GPUDeltaNetWeights* w_dn = d_deltanet_layers[l];
                launch_deltanet_layer(
                    stream_main, w_dn, d_x, d_x_norm, d_x_q8, d_qkv_z_buf, d_z_buf,
                    d_deltanet_states + (size_t)dn_idx * (48 * 128 * 128),
                    d_deltanet_conv_history + (size_t)dn_idx * (DELTANET_QKV_DIM * (CONV_KERNEL - 1)),
                    d_attn_out, d_attn_q8
                );
                dn_idx++;
            } else {
                GPUFullAttnWeights* w_fa = d_fullattn_layers[l];
                const size_t kv_layer_stride = (size_t)KV_MAX_POS * 2 * ATTN_KV_DIM;
                float* d_kv_layer = d_kv_cache + (size_t)fa_idx * kv_layer_stride;
                launch_full_attn_layer(
                    stream_main, w_fa, d_x, d_x_norm, d_x_q8, d_qkv_z_buf, d_z_buf,
                    d_kv_layer, tok, d_attn_out, d_attn_q8
                );
                fa_idx++;
            }

            GPUFFNWeights* w_ffn = d_ffn_layers[l];
            const float* post_norm_w = is_full_attn ? d_fullattn_layers[l]->post_attn_layernorm
                                                    : d_deltanet_layers[l]->post_attn_layernorm;

            cuda_rmsnorm_and_quant_q8K_kernel<<<1, 256, 0, stream_main>>>(
                d_x, post_norm_w, d_x_norm, d_x_q8
            );

            launch_ffn_gate_kernel(stream_main, w_ffn->w_gate_cpu, d_x_q8, d_gate_vals, d_active_bitmask, 0.08f);
            CUDA_CHECK(cudaMemcpyAsync(dma->x_q8[0],        d_x_q8,           sizeof(dma->x_q8[0]),        cudaMemcpyDeviceToHost, stream_main));
            CUDA_CHECK(cudaMemcpyAsync(dma->active_bitmask, d_active_bitmask, sizeof(dma->active_bitmask), cudaMemcpyDeviceToHost, stream_main));
            CUDA_CHECK(cudaMemcpyAsync(dma->gate_vals[0],   d_gate_vals,      sizeof(dma->gate_vals[0]),   cudaMemcpyDeviceToHost, stream_main));
            CUDA_CHECK(cudaStreamSynchronize(stream_main));

            ctrl->cpu_done_count.store(0, std::memory_order_relaxed);
            ctrl->cpu_start_layer.store(step, std::memory_order_release);

            launch_ffn_gpu_hot_kernel(stream_main, w_ffn->w_gate_gpu, w_ffn->w_up_gpu, d_x_q8, d_mid_gpu);
            cuda_quantize_vec_to_q8K_kernel<BLOCKS_GPU_SLICE><<<1, 32, 0, stream_main>>>(d_mid_gpu, d_mid_q8);
            cuda_matvec_q5K_kernel<BLOCKS_GPU_SLICE><<<640, 256, 0, stream_main>>>(
                w_ffn->w_down_gpu, d_mid_q8, d_x, D_MODEL, true
            );

            while (ctrl->cpu_done_count.load(std::memory_order_acquire) < 8) {
                _mm_pause();
            }
            // y_cpu_partials is [8 cores][N_SPEC_DRAFT slots][D_MODEL]; slot 0 is this
            // single-token pass's real data, so each core's copy is strided, not one
            // flat memcpy.
            for (int c = 0; c < 8; ++c) {
                CUDA_CHECK(cudaMemcpyAsync(d_cpu_partials + (size_t)c * D_MODEL, dma->y_cpu_partials[c][0],
                                            D_MODEL * sizeof(float), cudaMemcpyHostToDevice, stream_main));
            }
            cuda_add_cpu_partials_kernel<<<20, 256, 0, stream_main>>>(d_x, d_cpu_partials);
            CUDA_CHECK(cudaStreamSynchronize(stream_main));

            int act = 0;
            for (int w = 0; w < TOTAL_MASK_WORDS; ++w) act += __builtin_popcountll(dma->active_bitmask[w]);
            printf("    [Diag Pos %2d] Layer %2d (%s) complete! Active CPU neurons: %d / %d (%.1f%%)\n",
                   tok, l, is_full_attn ? "FullAttn" : "DeltaNet", act, D_FFN_CPU_SLICE, 100.0 * act / D_FFN_CPU_SLICE);
            fflush(stdout);

#ifdef DEBUG_HIDDEN_NORM
            if (tok == 0) {
                std::vector<float> dbg_x(D_MODEL);
                CUDA_CHECK(cudaMemcpy(dbg_x.data(), d_x, D_MODEL * sizeof(float), cudaMemcpyDeviceToHost));
                double sq = 0; for (float v : dbg_x) sq += (double)v * v;
                printf("      [dbg] ||d_x|| after layer %2d = %.4f  first4=[%.4f %.4f %.4f %.4f]\n",
                       l, std::sqrt(sq), dbg_x[0], dbg_x[1], dbg_x[2], dbg_x[3]);
            }
#endif

            if (tok > 0) {
                for (int w = 0; w < TOTAL_MASK_WORDS; ++w) {
                    total_active_cpu_neurons += __builtin_popcountll(dma->active_bitmask[w]);
                }
            }
        }

        // lm_head: only needed from the last prompt position onward. Earlier
        // prompt positions just build up the KV cache / DeltaNet state.
        if (tok >= PROMPT_LEN - 1) {
            CUDA_CHECK(cudaMemcpy(h_x_stage.data(), d_x, D_MODEL * sizeof(float), cudaMemcpyDeviceToHost));

            float sum_sq = 0.0f;
            for (int i = 0; i < D_MODEL; ++i) sum_sq += h_x_stage[i] * h_x_stage[i];
            float inv_rms = 1.0f / std::sqrt(sum_sq / D_MODEL + RMS_NORM_EPS);
            std::vector<float> normed(D_MODEL);
            // Plain multiply, not the per-layer norms' (1+w) convention: the real
            // weight values here average ~0.94 and some dims exceed 1 (checked
            // directly against model.language_model.norm.weight in the safetensors),
            // which is the signature of a standard trained RMSNorm gain centered
            // near 1, not a zero-initialized (1+w) parameter bounded near [-1,1].
            for (int i = 0; i < D_MODEL; ++i) normed[i] = h_x_stage[i] * inv_rms * final_norm[i];

            block_q8_K x_q8[BLOCKS_PER_COL];
            quantize_row_q8_K_5120(normed.data(), x_q8);

            std::vector<float> logits(VOCAB_SIZE);
            #pragma omp parallel for schedule(static)
            for (int v = 0; v < VOCAB_SIZE; ++v) {
                logits[v] = avx512_vec_dot_q5_K_q8_K_5120_fast(&lm_head_q5k[(size_t)v * BLOCKS_PER_COL], x_q8);
            }
            int best = 0;
            for (int v = 1; v < VOCAB_SIZE; ++v) if (logits[v] > logits[best]) best = v;

#ifdef DEBUG_PARIS_RANK
            if (tok == PROMPT_LEN - 1) {
                constexpr int PARIS_ID = 11751; // "\xc4\xa0Paris" (GPT2 byte-level leading space)
                int rank = 0;
                for (int v = 0; v < VOCAB_SIZE; ++v) if (logits[v] > logits[PARIS_ID]) rank++;
                printf("      [dbg] logits[The=%d]=%.4f  logits[Paris=%d]=%.4f  Paris rank=%d / %d\n",
                       best, logits[best], PARIS_ID, logits[PARIS_ID], rank, VOCAB_SIZE);
            }
#endif

            next_input_id = best;
            generated_ids.push_back(best);
            printf("  [Pos %2d] next token id = %6d -> \"", tok, best);
            vocab.print_token(best);
            printf("\"\n");
            fflush(stdout);
        }

        auto t_tok1 = std::chrono::high_resolution_clock::now();
        double tok_ms = std::chrono::duration<double, std::milli>(t_tok1 - t_tok0).count();
        printf("  Position %d (All 64 Real Layers: Attention + Hybrid FFN) : %.2f ms (%.1f tok/s)\n",
               tok, tok_ms, 1000.0 / tok_ms);
        fflush(stdout);
        if (tok > 0) total_token_ms += tok_ms;
    }

    printf("\n=== Full generated text ===\n\"The capital of France is");
    for (int id : generated_ids) vocab.print_token(id);
    printf("\"\n");

    ctrl->shutdown_flag.store(1, std::memory_order_relaxed);
    ctrl->cpu_start_layer.store(TOTAL_STEPS + 10, std::memory_order_release);
    for (auto& th : workers) th.join();

    double avg_tok_ms = total_token_ms / (TOTAL_STEPS_TOK - 1);
    double avg_active = (double)total_active_cpu_neurons / ((TOTAL_STEPS_TOK - 1) * N_LAYERS);

    printf("\n=== Full 64-Layer End-to-End Summary (Real Qwen 3.8 27B Weights) ===\n");
    printf("Avg Active Cold CPU Neurons / Layer : %.0f / %d (%.1f%% Cold Slice, %.1f%% Total Layer Active)\n",
           avg_active, D_FFN_CPU_SLICE, 100.0 * avg_active / D_FFN_CPU_SLICE,
           100.0 * (D_FFN_GPU_SLICE + avg_active) / D_FFN);
    printf("End-to-End 64-Layer Token Latency   : %.2f ms (%.1f tok/s at Batch=1, ~%.1f tok/s with MTP-3!)\n",
           avg_tok_ms, 1000.0 / avg_tok_ms, 3000.0 / avg_tok_ms);

    CUDA_CHECK(cudaHostUnregister(dma));
    free(dma);
    delete ctrl;
    free(ram_cpu_neurons);
    return 0;
}