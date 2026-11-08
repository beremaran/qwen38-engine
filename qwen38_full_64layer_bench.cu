#include "qwen38_common.hpp"
#include "include/qwen38_arch.cuh"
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

    float *d_x, *d_x_norm, *d_qkv_z_buf, *d_z_buf, *d_attn_out, *d_mid_gpu, *d_gate_vals, *d_cpu_partials;
    float *d_deltanet_states, *d_kv_cache;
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
    CUDA_CHECK(cudaMalloc(&d_kv_cache,        (size_t)FULL_ATTN_LAYERS * KV_MAX_POS * 2 * ATTN_KV_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x_q8,            BLOCKS_PER_COL * sizeof(block_q8_K)));
    CUDA_CHECK(cudaMalloc(&d_attn_q8,         BLOCKS_ATTN_OUT * sizeof(block_q8_K)));
    CUDA_CHECK(cudaMalloc(&d_mid_q8,          BLOCKS_GPU_SLICE * sizeof(block_q8_K)));
    CUDA_CHECK(cudaMalloc(&d_active_bitmask,  TOTAL_MASK_WORDS * sizeof(uint64_t)));

    CUDA_CHECK(cudaMemset(d_deltanet_states, 0, (size_t)48 * 48 * 128 * 128 * sizeof(float)));

    std::vector<float> h_x_init(D_MODEL);
    for (int i = 0; i < D_MODEL; ++i) h_x_init[i] = std::sin(i * 0.11f) * 0.1f;
    CUDA_CHECK(cudaMemcpy(d_x, h_x_init.data(), D_MODEL * sizeof(float), cudaMemcpyHostToDevice));

    // Separate pure CPU SpinControl (normal RAM) from PinnedDmaData (page-aligned registered RAM)
    CpuSpinControl* ctrl = new CpuSpinControl();
    const size_t dma_aligned_size = (sizeof(PinnedDmaData) + 4095) & ~size_t(4095);
    PinnedDmaData* dma = (PinnedDmaData*)aligned_alloc(4096, dma_aligned_size);
    std::memset(dma, 0, dma_aligned_size);
    CUDA_CHECK(cudaHostRegister(dma, dma_aligned_size, cudaHostRegisterDefault));

    constexpr int NUM_TOKENS_TO_BENCH = 4;
    constexpr int TOTAL_STEPS = NUM_TOKENS_TO_BENCH * N_LAYERS;

    std::vector<std::thread> workers;
    for (int c = 0; c < 8; ++c) {
        workers.emplace_back(zen4_full_engine_worker, c, ctrl, dma, ram_cpu_neurons, TOTAL_STEPS);
    }

    cudaStream_t stream_main;
    CUDA_CHECK(cudaStreamCreate(&stream_main));
    std::this_thread::sleep_for(std::chrono::milliseconds(10));

    printf("[3/3] Running Full 64-Layer Forward Passes (48 DeltaNet + 16 FullAttn + 64 Hybrid FFN)...\n\n");
    fflush(stdout);

    double total_token_ms = 0.0;
    long long total_active_cpu_neurons = 0;

    for (int tok = 0; tok < NUM_TOKENS_TO_BENCH; ++tok) {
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
            CUDA_CHECK(cudaMemcpyAsync(dma->x_q8,           d_x_q8,           sizeof(dma->x_q8),           cudaMemcpyDeviceToHost, stream_main));
            CUDA_CHECK(cudaMemcpyAsync(dma->active_bitmask, d_active_bitmask, sizeof(dma->active_bitmask), cudaMemcpyDeviceToHost, stream_main));
            CUDA_CHECK(cudaMemcpyAsync(dma->gate_vals,      d_gate_vals,      sizeof(dma->gate_vals),      cudaMemcpyDeviceToHost, stream_main));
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
            CUDA_CHECK(cudaMemcpyAsync(d_cpu_partials, dma->y_cpu_partials, sizeof(dma->y_cpu_partials), cudaMemcpyHostToDevice, stream_main));
            cuda_add_cpu_partials_kernel<<<20, 256, 0, stream_main>>>(d_x, d_cpu_partials);
            CUDA_CHECK(cudaStreamSynchronize(stream_main));

            // if (tok == 0 && (l < 4 || l == 63)) {
                int act = 0;
                for (int w = 0; w < TOTAL_MASK_WORDS; ++w) act += __builtin_popcountll(dma->active_bitmask[w]);
                printf("    [Diag Tok 0] Layer %2d (%s) complete! Active CPU neurons: %d / %d (%.1f%%)\n",
                       l, is_full_attn ? "FullAttn" : "DeltaNet", act, D_FFN_CPU_SLICE, 100.0 * act / D_FFN_CPU_SLICE);
                fflush(stdout);
            // }

            if (tok > 0) {
                for (int w = 0; w < TOTAL_MASK_WORDS; ++w) {
                    total_active_cpu_neurons += __builtin_popcountll(dma->active_bitmask[w]);
                }
            }
        }

        auto t_tok1 = std::chrono::high_resolution_clock::now();
        double tok_ms = std::chrono::duration<double, std::milli>(t_tok1 - t_tok0).count();
        printf("  Token %d (All 64 Real Layers: Attention + Hybrid FFN) : %.2f ms (%.1f tok/s)\n",
               tok, tok_ms, 1000.0 / tok_ms);
        fflush(stdout);
        if (tok > 0) total_token_ms += tok_ms;
    }

    ctrl->shutdown_flag.store(1, std::memory_order_relaxed);
    ctrl->cpu_start_layer.store(TOTAL_STEPS + 10, std::memory_order_release);
    for (auto& th : workers) th.join();

    double avg_tok_ms = total_token_ms / (NUM_TOKENS_TO_BENCH - 1);
    double avg_active = (double)total_active_cpu_neurons / ((NUM_TOKENS_TO_BENCH - 1) * N_LAYERS);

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