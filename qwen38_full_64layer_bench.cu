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

    // Native MTP draft head (phase 4). mtp->norm_weight is kept host-side too:
    // the MTP draft's own final norm (plain multiply, same signature as
    // final_norm -- see include/qwen38_mtp_kernels.cuh) runs on the host right
    // before sharing the main model's lm_head, same as final_norm already does.
    MTPHeadWeights* d_mtp = nullptr;
    float mtp_norm_weight[D_MODEL];
    {
        MTPHeadWeights* tmp_mtp = new MTPHeadWeights();
        FILE* f = fopen("./repacked/qwen38_mtp_head.bin", "rb");
        if (!f) { fprintf(stderr, "Missing ./repacked/qwen38_mtp_head.bin (run repack_head_and_mtp)\n"); return 1; }
        if (fread(tmp_mtp, sizeof(MTPHeadWeights), 1, f) != 1) { fprintf(stderr, "Short read on mtp_head\n"); return 1; }
        fclose(f);
        std::memcpy(mtp_norm_weight, tmp_mtp->norm_weight, sizeof(mtp_norm_weight));
        CUDA_CHECK(cudaMalloc(&d_mtp, sizeof(MTPHeadWeights)));
        CUDA_CHECK(cudaMemcpy(d_mtp, tmp_mtp, sizeof(MTPHeadWeights), cudaMemcpyHostToDevice));
        delete tmp_mtp;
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

    // --- phase 4: MTP speculative decode scratch/state ---
    // 3 candidate positions' own residual streams for the speculative verify
    // batch (anchor, draft_0, draft_1 -- see .audit/roadmap-completion.tsv for
    // the accept/commit derivation). Everything else per-layer (d_x_norm,
    // d_qkv_z_buf, d_mid_gpu, ...) is transient within one position's launch
    // sequence, so the single-token buffers above are reused across the 3
    // positions in turn; only the persistent-across-layers residual stream
    // needs its own copy per position.
    float* d_x_spec[N_SPEC_DRAFT];
    for (int t = 0; t < N_SPEC_DRAFT; ++t) {
        CUDA_CHECK(cudaMalloc(&d_x_spec[t], D_MODEL * sizeof(float)));
    }
    float* d_cpu_partials_spec;
    CUDA_CHECK(cudaMalloc(&d_cpu_partials_spec, 8 * N_SPEC_DRAFT * D_MODEL * sizeof(float)));

    // DeltaNet state+history snapshots, taken mid-batch (after the anchor's
    // turn, and after draft_0's turn) so a rejected draft can roll back to
    // exactly the right point instead of discarding anchor/draft_0's
    // legitimately-confirmed state advance too. Sized exactly like the live
    // state/history buffers above.
    float *d_deltanet_states_snap0, *d_deltanet_states_snap1;
    float *d_deltanet_hist_snap0,   *d_deltanet_hist_snap1;
    CUDA_CHECK(cudaMalloc(&d_deltanet_states_snap0, (size_t)48 * 48 * 128 * 128 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_deltanet_states_snap1, (size_t)48 * 48 * 128 * 128 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_deltanet_hist_snap0,   (size_t)48 * DELTANET_QKV_DIM * (CONV_KERNEL - 1) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_deltanet_hist_snap1,   (size_t)48 * DELTANET_QKV_DIM * (CONV_KERNEL - 1) * sizeof(float)));

    // MTP draft head scratch (reused across all 3 chained draft calls per
    // step; each call fully completes before the next starts). MTP's
    // self-attention is simplified to attend only to itself (kv_num_pos=1,
    // write_pos=0 into a 1-slot scratch buffer every call, no persistent
    // cross-step MTP cache): the real model's draft/verify gate is the only
    // thing that can ever commit a wrong token, so an under-contextualized
    // draft only costs accept rate, never correctness -- see
    // .audit/roadmap-completion.tsv for why this was chosen over a sparser
    // "one entry per generation step" cache.
    float *d_mtp_concat, *d_mtp_cur, *d_mtp_cur_norm, *d_mtp_qz, *d_mtp_kv, *d_mtp_attn_out, *d_mtp_mid;
    float *d_mtp_kv_slot, *d_mtp_hidden_chain0, *d_mtp_hidden_chain1, *d_mtp_embed_in;
    block_q8_K *d_mtp_concat_q8, *d_mtp_scratch_q8_5120, *d_mtp_cur_q8, *d_mtp_attn_q8, *d_mtp_mid_q8;
    CUDA_CHECK(cudaMalloc(&d_mtp_concat,    MTP_FC_IN_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mtp_cur,       D_MODEL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mtp_cur_norm,  D_MODEL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mtp_qz,        ATTN_QZ_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mtp_kv,        2 * ATTN_KV_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mtp_attn_out,  ATTN_Q_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mtp_mid,       D_FFN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mtp_kv_slot,   2 * ATTN_KV_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mtp_hidden_chain0, D_MODEL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mtp_hidden_chain1, D_MODEL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mtp_embed_in,  D_MODEL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mtp_concat_q8,         BLOCKS_MTP_FC_IN * sizeof(block_q8_K)));
    CUDA_CHECK(cudaMalloc(&d_mtp_scratch_q8_5120,   BLOCKS_PER_COL * sizeof(block_q8_K)));
    CUDA_CHECK(cudaMalloc(&d_mtp_cur_q8,            BLOCKS_PER_COL * sizeof(block_q8_K)));
    CUDA_CHECK(cudaMalloc(&d_mtp_attn_q8,           BLOCKS_ATTN_OUT * sizeof(block_q8_K)));
    CUDA_CHECK(cudaMalloc(&d_mtp_mid_q8,            (D_FFN / QK_K) * sizeof(block_q8_K)));

    // "The capital of France is" -> [760, 6511, 314, 9338, 369], via the
    // project's BPE vocab/merges (verified round-trip offline, see
    // tools/repack_tokenizer.py's decode and /tmp/qwen_bpe.py's encode in
    // the phase-3 decision log). Generation continues from the last token.
    const int PROMPT_IDS[] = {760, 6511, 314, 9338, 369};
    constexpr int PROMPT_LEN = sizeof(PROMPT_IDS) / sizeof(PROMPT_IDS[0]);
    constexpr int NUM_GENERATE = 10;
    // Upper bound on real single-token passes: prefill, plus one speculative
    // batch's worth of layer dispatches per generated token in the worst
    // case (K=0 every step), plus slack. The CPU worker loop no longer needs
    // an exact bound (it runs until shutdown_flag), this is only for sizing
    // the shutdown handshake below.
    constexpr int TOTAL_STEPS = (PROMPT_LEN + NUM_GENERATE * (N_SPEC_DRAFT + 2)) * N_LAYERS;

    std::vector<float> h_x_stage(D_MODEL);
    std::vector<int> generated_ids;

    // Separate pure CPU SpinControl (normal RAM) from PinnedDmaData (page-aligned registered RAM)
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

    printf("[3/3] Running MTP speculative decode (48 DeltaNet + 16 FullAttn + 64 Hybrid FFN per candidate)...\n\n");
    fflush(stdout);

    int global_step = 0;
    long long total_active_cpu_neurons = 0;
    long long total_layer_dispatches = 0;
    auto t_gen0 = std::chrono::high_resolution_clock::now();

    // --- host-side helpers, all capturing the device buffers above ---

    auto embed_to_device = [&](int token_id, float* d_target) {
        for (int i = 0; i < D_MODEL; ++i) {
            h_x_stage[i] = bf16_to_fp32(embed_tokens_bf16[(size_t)token_id * D_MODEL + i]);
        }
        CUDA_CHECK(cudaMemcpy(d_target, h_x_stage.data(), D_MODEL * sizeof(float), cudaMemcpyHostToDevice));
    };

    // Shared lm_head argmax, parameterized on which norm weight to apply
    // (final_norm for the main model's hidden state, mtp_norm_weight for the
    // MTP draft head's own hidden state -- both plain multiply, see the
    // weight-statistics note by final_norm's use below).
    auto lm_head_argmax_with_norm = [&](float* d_hidden, const float* norm_w) -> int {
        CUDA_CHECK(cudaMemcpy(h_x_stage.data(), d_hidden, D_MODEL * sizeof(float), cudaMemcpyDeviceToHost));
        float sum_sq = 0.0f;
        for (int i = 0; i < D_MODEL; ++i) sum_sq += h_x_stage[i] * h_x_stage[i];
        float inv_rms = 1.0f / std::sqrt(sum_sq / D_MODEL + RMS_NORM_EPS);
        std::vector<float> normed(D_MODEL);
        for (int i = 0; i < D_MODEL; ++i) normed[i] = h_x_stage[i] * inv_rms * norm_w[i];

        block_q8_K x_q8[BLOCKS_PER_COL];
        quantize_row_q8_K_5120(normed.data(), x_q8);

        std::vector<float> logits(VOCAB_SIZE);
        #pragma omp parallel for schedule(static)
        for (int v = 0; v < VOCAB_SIZE; ++v) {
            logits[v] = avx512_vec_dot_q5_K_q8_K_5120_fast(&lm_head_q5k[(size_t)v * BLOCKS_PER_COL], x_q8);
        }
        int best = 0;
        for (int v = 1; v < VOCAB_SIZE; ++v) if (logits[v] > logits[best]) best = v;
        return best;
    };
    auto lm_head_argmax     = [&](float* d_hidden) { return lm_head_argmax_with_norm(d_hidden, final_norm); };
    auto mtp_lm_head_argmax = [&](float* d_hidden) { return lm_head_argmax_with_norm(d_hidden, mtp_norm_weight); };

    // One MTP draft call: hidden_in/embed_in -> mtp_hidden_out, then its own
    // token via the shared lm_head. Self-attention is always over itself
    // only (kv_num_pos=1, write_pos=0 into the reusable 1-slot scratch) --
    // see the scratch-buffer allocation comment above for why.
    auto mtp_draft_step = [&](const float* d_hidden_in, int input_token_id, float* d_hidden_out) -> int {
        embed_to_device(input_token_id, d_mtp_embed_in);
        launch_mtp_draft_step(
            stream_main, d_mtp, d_hidden_in, d_mtp_embed_in,
            d_mtp_concat, d_mtp_concat_q8, d_mtp_scratch_q8_5120,
            d_mtp_cur, d_mtp_cur_norm, d_mtp_cur_q8,
            d_mtp_qz, d_mtp_kv,
            d_mtp_attn_out, d_mtp_attn_q8,
            d_mtp_mid, d_mtp_mid_q8,
            /*d_kv_cache_base=*/d_mtp_kv_slot, /*kv_num_pos=*/1, /*write_pos=*/0,
            /*d_scratch_kv_slot=*/d_mtp_kv_slot, /*rope_pos=*/0,
            d_hidden_out
        );
        CUDA_CHECK(cudaStreamSynchronize(stream_main));
        return mtp_lm_head_argmax(d_hidden_out);
    };

    // Ordinary single-candidate pass: embeds token_id at absolute position
    // pos, runs all 64 real layers, leaves the result in d_xt. This is the
    // unmodified single-token path (dma->batch_mode=1): prefill and the
    // always-exactly-one-per-step correction/advance pass both use it.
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

            launch_ffn_gate_kernel(stream_main, w_ffn->w_gate_cpu, d_x_q8, d_gate_vals, d_active_bitmask, 0.08f);
            CUDA_CHECK(cudaMemcpyAsync(dma->x_q8[0],        d_x_q8,           sizeof(dma->x_q8[0]),        cudaMemcpyDeviceToHost, stream_main));
            CUDA_CHECK(cudaMemcpyAsync(dma->active_bitmask, d_active_bitmask, sizeof(dma->active_bitmask), cudaMemcpyDeviceToHost, stream_main));
            CUDA_CHECK(cudaMemcpyAsync(dma->gate_vals[0],   d_gate_vals,      sizeof(dma->gate_vals[0]),   cudaMemcpyDeviceToHost, stream_main));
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

    // The speculative verify batch: 3 candidate positions, processed
    // layer-major so the CPU cold-FFN gather sees all 3 at once (the actual
    // "1 DDR5 read = N tokens" mechanism). DeltaNet state+history is
    // snapshotted after position 0 and after position 1 complete each
    // layer's recurrence, so a rejected draft can roll back to exactly the
    // right point. Returns the real model's own argmax at each of the 3
    // positions (what commit/rollback below compares the drafts against).
    auto run_speculative_batch = [&](const int pos[N_SPEC_DRAFT], const int tok_ids[N_SPEC_DRAFT]) -> std::array<int, N_SPEC_DRAFT> {
        for (int t = 0; t < N_SPEC_DRAFT; ++t) embed_to_device(tok_ids[t], d_x_spec[t]);
        dma->batch_mode = N_SPEC_DRAFT;

        uint64_t mask_stage[N_SPEC_DRAFT][TOTAL_MASK_WORDS];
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

                GPUFFNWeights* w_ffn = d_ffn_layers[l];
                const float* post_norm_w = is_full_attn ? d_fullattn_layers[l]->post_attn_layernorm
                                                         : d_deltanet_layers[l]->post_attn_layernorm;
                cuda_rmsnorm_and_quant_q8K_kernel<<<1, 256, 0, stream_main>>>(d_x_spec[t], post_norm_w, d_x_norm, d_x_q8);

                launch_ffn_gate_kernel(stream_main, w_ffn->w_gate_cpu, d_x_q8, d_gate_vals, d_active_bitmask, 0.08f);
                CUDA_CHECK(cudaMemcpyAsync(dma->x_q8[t],      d_x_q8,           sizeof(dma->x_q8[t]),      cudaMemcpyDeviceToHost, stream_main));
                CUDA_CHECK(cudaMemcpyAsync(mask_stage[t],     d_active_bitmask, sizeof(mask_stage[t]),     cudaMemcpyDeviceToHost, stream_main));
                CUDA_CHECK(cudaMemcpyAsync(dma->gate_vals[t], d_gate_vals,      sizeof(dma->gate_vals[t]), cudaMemcpyDeviceToHost, stream_main));
                CUDA_CHECK(cudaStreamSynchronize(stream_main));

                launch_ffn_gpu_hot_kernel(stream_main, w_ffn->w_gate_gpu, w_ffn->w_up_gpu, d_x_q8, d_mid_gpu);
                cuda_quantize_vec_to_q8K_kernel<BLOCKS_GPU_SLICE><<<1, 32, 0, stream_main>>>(d_mid_gpu, d_mid_q8);
                cuda_matvec_q5K_kernel<BLOCKS_GPU_SLICE><<<640, 256, 0, stream_main>>>(
                    w_ffn->w_down_gpu, d_mid_q8, d_x_spec[t], D_MODEL, true
                );
            }

            for (int w = 0; w < TOTAL_MASK_WORDS; ++w) {
                dma->active_bitmask[w] = mask_stage[0][w] | mask_stage[1][w] | mask_stage[2][w];
            }
            ctrl->cpu_done_count.store(0, std::memory_order_relaxed);
            ctrl->cpu_start_layer.store(global_step++, std::memory_order_release);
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

    auto restore_deltanet_snapshot = [&](int which /* 0 or 1 */) {
        float* snap_state = (which == 0) ? d_deltanet_states_snap0 : d_deltanet_states_snap1;
        float* snap_hist  = (which == 0) ? d_deltanet_hist_snap0   : d_deltanet_hist_snap1;
        CUDA_CHECK(cudaMemcpyAsync(d_deltanet_states, snap_state,
                                    (size_t)48 * 48 * 128 * 128 * sizeof(float), cudaMemcpyDeviceToDevice, stream_main));
        CUDA_CHECK(cudaMemcpyAsync(d_deltanet_conv_history, snap_hist,
                                    (size_t)48 * DELTANET_QKV_DIM * (CONV_KERNEL - 1) * sizeof(float), cudaMemcpyDeviceToDevice, stream_main));
        CUDA_CHECK(cudaStreamSynchronize(stream_main));
    };

    // --- prefill: real prompt tokens, no drafting (nothing to verify yet) ---
    for (int p = 0; p < PROMPT_LEN - 1; ++p) {
        run_single_token_pass(p, PROMPT_IDS[p], d_x);
        printf("  [Prefill pos %d] fed token %d (\"", p, PROMPT_IDS[p]);
        vocab.print_token(PROMPT_IDS[p]);
        printf("\")\n");
    }
    fflush(stdout);

    // --- generation: MTP-drafts 2 tokens beyond the anchor, speculatively
    // verifies anchor+draft_0+draft_1 in one batched pass, and always runs
    // exactly one more ordinary pass to advance state past whichever token
    // (confirmed draft or real correction) that batch's last position landed
    // on. See .audit/roadmap-completion.tsv for the full accept/commit math.
    int cur_pos    = PROMPT_LEN - 1;
    int tok_anchor = PROMPT_IDS[PROMPT_LEN - 1];
    int num_steps  = 0;
    bool anchor_is_prompt_echo = true; // the seed anchor is "is" (the prompt's own
                                        // last word): real, but not a generated
                                        // token, so step 0 must not emit it

    while ((int)generated_ids.size() < NUM_GENERATE) {
        // 3 chained MTP drafts: draft[0] predicts the token after tok_anchor,
        // draft[1] after draft[0], draft[2] after draft[1]. Only draft[0] and
        // draft[1] enter the speculative batch's INPUT (positions 1 and 2);
        // draft[2] is purely a comparison target for the batch's 3rd position
        // logits, never itself run through the real model unless confirmed.
        int draft[N_SPEC_DRAFT];
        draft[0] = mtp_draft_step(d_x, tok_anchor, d_mtp_hidden_chain0);
        draft[1] = mtp_draft_step(d_mtp_hidden_chain0, draft[0], d_mtp_hidden_chain1);
        draft[2] = mtp_draft_step(d_mtp_hidden_chain1, draft[1], d_mtp_hidden_chain0);

        const int pos3[N_SPEC_DRAFT]    = {cur_pos, cur_pos + 1, cur_pos + 2};
        const int toks3[N_SPEC_DRAFT]   = {tok_anchor, draft[0], draft[1]};
        std::array<int, N_SPEC_DRAFT> real_next = run_speculative_batch(pos3, toks3);

        int K = 0;
        if (real_next[0] == draft[0]) {
            K = 1;
            if (real_next[1] == draft[1]) {
                K = 2;
                if (real_next[2] == draft[2]) K = 3;
            }
        }

        if (!anchor_is_prompt_echo) generated_ids.push_back(tok_anchor);
        for (int i = 0; i < K && (int)generated_ids.size() < NUM_GENERATE; ++i) generated_ids.push_back(draft[i]);
        anchor_is_prompt_echo = false;
        printf("  [Step %2d] K=%d anchor=%d", num_steps, K, tok_anchor);
        for (int i = 0; i < K; ++i) printf(" draft%d=%d", i, draft[i]);
        printf(" -> \"");
        vocab.print_token(tok_anchor);
        for (int i = 0; i < K; ++i) vocab.print_token(draft[i]);
        printf("\"\n");
        fflush(stdout);

        if (K < 2) restore_deltanet_snapshot(K); // K==0 -> snap0, K==1 -> snap1; K>=2 needs no restore

        const int idx = std::min(K, N_SPEC_DRAFT - 1);
        const int correction_token = real_next[idx];
        const int correction_pos   = cur_pos + 1 + idx;
        run_single_token_pass(correction_pos, correction_token, d_x);

        tok_anchor = (K < N_SPEC_DRAFT) ? correction_token : lm_head_argmax(d_x);
        cur_pos    = correction_pos;
        num_steps++;
    }

    if ((int)generated_ids.size() > NUM_GENERATE) generated_ids.resize(NUM_GENERATE);

    auto t_gen1 = std::chrono::high_resolution_clock::now();
    double total_token_ms = std::chrono::duration<double, std::milli>(t_gen1 - t_gen0).count();

    printf("\n=== Full generated text ===\n\"The capital of France is");
    for (int id : generated_ids) vocab.print_token(id);
    printf("\"\n");

    ctrl->shutdown_flag.store(1, std::memory_order_relaxed);
    ctrl->cpu_start_layer.store(TOTAL_STEPS + 10, std::memory_order_release);
    for (auto& th : workers) th.join();

    double avg_tok_ms = total_token_ms / (double)generated_ids.size();
    double avg_active = (double)total_active_cpu_neurons / (double)total_layer_dispatches;

    printf("\n=== MTP Speculative Decode Summary (Real Qwen 3.8 27B Weights) ===\n");
    printf("Generation steps : %d for %zu tokens (%.2f tokens/step average accept)\n",
           num_steps, generated_ids.size(), (double)generated_ids.size() / num_steps);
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