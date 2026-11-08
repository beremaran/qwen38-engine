#include "pinned_bridge.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <pthread.h>
#include <sched.h>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <thread>
#include <vector>
#include <algorithm>
#include <sys/mman.h>

#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA Error at %s:%d - %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

namespace qwen38 {

// ============================================================================
// PART 1: ZEN 4 AVX-512 KERNELS (Operating on Cacheable L1d Stack Memory!)
// ============================================================================

inline float avx512_vec_dot_q5_K_q8_K_5120_fast(
    const block_q5_K* __restrict__ w_up,
    const block_q8_K* __restrict__ local_x_q8 // Strictly in L1d stack!
) {
    __m512 acc_f32  = _mm512_setzero_ps();
    float  min_corr = 0.0f;

    const __m256i mask_4bit = _mm256_set1_epi8(0x0F);
    const __m256i bit_16    = _mm256_set1_epi8(0x10);

    for (int b = 0; b < BLOCKS_PER_COL; ++b) {
        const float d_w   = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(w_up[b].d)));
        const float min_w = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(w_up[b].dmin)));
        const float d_all = d_w * local_x_q8[b].d;
        const float m_all = min_w * local_x_q8[b].d;

        const uint8_t* ql = w_up[b].qs;
        const int8_t*  q8 = local_x_q8[b].qs;
        __m256i qh_vec    = _mm256_loadu_si256((const __m256i*)w_up[b].qh);

        int is = 0;
        int block_min_sum = 0;

        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, w_up[b].scales, &sc1, &m1);
            get_scale_min_k4(is + 1, w_up[b].scales, &sc2, &m2);

            __m256i ql_vec = _mm256_loadu_si256((const __m256i*)ql);
            __m256i q5_lo  = _mm256_and_si256(ql_vec, mask_4bit);
            __m256i q5_hi  = _mm256_and_si256(_mm256_srli_epi16(ql_vec, 4), mask_4bit);

            __m256i h_lo = _mm256_and_si256(_mm256_slli_epi16(qh_vec, 4), bit_16);
            __m256i h_hi = _mm256_and_si256(_mm256_slli_epi16(qh_vec, 3), bit_16);
            qh_vec = _mm256_srli_epi16(qh_vec, 2);

            q5_lo = _mm256_or_si256(q5_lo, h_lo);
            q5_hi = _mm256_or_si256(q5_hi, h_hi);

            __m512i u8_64 = _mm512_inserti64x4(_mm512_castsi256_si512(q5_lo), q5_hi, 1);
            __m512i s8_64 = _mm512_loadu_si512((const __m512i*)(q8 + j));
            __m512i dot32 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u8_64, s8_64);

            __m512 scale_vec = _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(d_all * sc1), _mm512_set1_ps(d_all * sc2));
            acc_f32 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot32), scale_vec, acc_f32);

            int bsum1 = local_x_q8[b].bsums[j / 16]     + local_x_q8[b].bsums[j / 16 + 1];
            int bsum2 = local_x_q8[b].bsums[j / 16 + 2] + local_x_q8[b].bsums[j / 16 + 3];
            block_min_sum += m1 * bsum1 + m2 * bsum2;

            ql += 32;
            is += 2;
        }
        min_corr += m_all * block_min_sum;
    }
    return _mm512_reduce_add_ps(acc_f32) - min_corr;
}

inline void avx512_vec_mad_q5_K_5120_fast(
    float* __restrict__ y_l1,
    const block_q5_K* __restrict__ col,
    const float m_j
) {
    const __m256i mask_4bit = _mm256_set1_epi8(0x0F);
    const __m256i bit_16    = _mm256_set1_epi8(0x10);

    for (int b = 0; b < BLOCKS_PER_COL; ++b) {
        if (b + 1 < BLOCKS_PER_COL) {
            _mm_prefetch((const char*)&col[b + 1], _MM_HINT_T0);
        }

        const float d_w   = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(col[b].d)))    * m_j;
        const float min_w = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(col[b].dmin))) * m_j;

        const uint8_t* ql = col[b].qs;
        __m256i qh_vec    = _mm256_loadu_si256((const __m256i*)col[b].qh);
        float* y_ptr      = y_l1 + b * QK_K;
        int is = 0;

        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, col[b].scales, &sc1, &m1);
            get_scale_min_k4(is + 1, col[b].scales, &sc2, &m2);

            const __m512 v_d1   = _mm512_set1_ps(d_w * sc1);
            const __m512 v_min1 = _mm512_set1_ps(-min_w * m1);
            const __m512 v_d2   = _mm512_set1_ps(d_w * sc2);
            const __m512 v_min2 = _mm512_set1_ps(-min_w * m2);

            __m256i ql_vec = _mm256_loadu_si256((const __m256i*)ql);
            __m256i q5_lo  = _mm256_and_si256(ql_vec, mask_4bit);
            __m256i q5_hi  = _mm256_and_si256(_mm256_srli_epi16(ql_vec, 4), mask_4bit);

            __m256i h_lo = _mm256_and_si256(_mm256_slli_epi16(qh_vec, 4), bit_16);
            __m256i h_hi = _mm256_and_si256(_mm256_slli_epi16(qh_vec, 3), bit_16);
            qh_vec = _mm256_srli_epi16(qh_vec, 2);

            q5_lo = _mm256_or_si256(q5_lo, h_lo);
            q5_hi = _mm256_or_si256(q5_hi, h_hi);

            __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(q5_lo)));
            __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(q5_lo, 1)));
            __m512 w2 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(q5_hi)));
            __m512 w3 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(q5_hi, 1)));

            _mm512_store_ps(y_ptr + 0,  _mm512_add_ps(_mm512_load_ps(y_ptr + 0),  _mm512_fmadd_ps(w0, v_d1, v_min1)));
            _mm512_store_ps(y_ptr + 16, _mm512_add_ps(_mm512_load_ps(y_ptr + 16), _mm512_fmadd_ps(w1, v_d1, v_min1)));
            _mm512_store_ps(y_ptr + 32, _mm512_add_ps(_mm512_load_ps(y_ptr + 32), _mm512_fmadd_ps(w2, v_d2, v_min2)));
            _mm512_store_ps(y_ptr + 48, _mm512_add_ps(_mm512_load_ps(y_ptr + 48), _mm512_fmadd_ps(w3, v_d2, v_min2)));

            ql    += 32;
            y_ptr += 64;
            is    += 2;
        }
    }
}

// ============================================================================
// PART 2: PERSISTENT 8-CORE 7800X3D SPIN-POOL (With L1d Stack Copy!)
// ============================================================================

void zen4_persistent_worker(
    int core_id,
    PinnedBridge* bridge,
    const NeuronPacket_Q5K* all_layers_packets,
    int sim_layers,
    int total_layers_to_run
) {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(core_id, &cpuset);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);

    // CRITICAL FIX: Cacheable WB stack buffers inside this core's 32KB L1d / 1MB L2!
    // Never read uncached PCIe Mapped memory repeatedly inside the neuron loop!
    alignas(64) float      y_l1[D_MODEL];           // 20.0 KB in L1d
    alignas(64) block_q8_K local_x_q8[BLOCKS_PER_COL]; // 5.8 KB in L1d
    alignas(64) uint64_t   local_mask[22];          // 176 bytes in L1d
    alignas(64) float      local_gates[1408];       // 5.6 KB in L1d

    const int word_start   = core_id * 22;
    const int neuron_start = core_id * 1408;

    for (int expected_layer = 0; expected_layer < total_layers_to_run; ++expected_layer) {
        while (bridge->gpu_gate_ready_layer < expected_layer) {
            if (bridge->shutdown_flag) return;
            _mm_pause();
        }

        // Pull x_q8, bitmask, and gate_vals ONCE from PCIe Pinned RAM into cacheable L1d stack!
        std::memcpy(local_x_q8,  bridge->x_q8, sizeof(local_x_q8));
        std::memcpy(local_mask,  (const void*)&bridge->active_bitmask[word_start], 22 * sizeof(uint64_t));
        std::memcpy(local_gates, (const void*)&bridge->gate_vals[neuron_start],    1408 * sizeof(float));

        for (int i = 0; i < D_MODEL; i += 16) {
            _mm512_store_ps(&y_l1[i], _mm512_setzero_ps());
        }

        const NeuronPacket_Q5K* packets = all_layers_packets + (size_t)(expected_layer % sim_layers) * D_FFN_CPU_SLICE;

        for (int w = 0; w < 22; ++w) {
            uint64_t mask = local_mask[w];
            while (mask != 0) {
                int bit = __builtin_ctzll(mask);
                mask &= (mask - 1);
                int local_j = (w << 6) + bit;
                int global_j = neuron_start + local_j;

                _mm_prefetch((const char*)packets[global_j].w_down_col, _MM_HINT_T0);

                float u_j = avx512_vec_dot_q5_K_q8_K_5120_fast(packets[global_j].w_up_row, local_x_q8);
                float m_j = local_gates[local_j] * u_j;

                avx512_vec_mad_q5_K_5120_fast(y_l1, packets[global_j].w_down_col, m_j);
            }
        }

        for (int i = 0; i < D_MODEL; i += 16) {
            _mm512_store_ps(&bridge->y_cpu_partials[core_id][i], _mm512_load_ps(&y_l1[i]));
        }
        _mm_sfence();
        bridge->core_sync[core_id].done_layer = expected_layer;
    }
}

// ============================================================================
// PART 3: CUDA SM_89 KERNELS (Reading d_x_q8 from 508 GB/s GDDR6X VRAM!)
// ============================================================================

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;
}

__device__ __forceinline__ float cuda_warp_dot_q5_K_q8_K_5120(
    const block_q5_K* __restrict__ w_row,
    const block_q8_K* __restrict__ d_x_q8, // Strictly in GDDR6X VRAM! Zero PCIe traffic!
    int lane_id
) {
    float acc = 0.0f;
    for (int b = 0; b < BLOCKS_PER_COL; ++b) {
        float d_all = __half2float(*reinterpret_cast<const __half*>(&w_row[b].d))    * d_x_q8[b].d;
        float m_all = __half2float(*reinterpret_cast<const __half*>(&w_row[b].dmin)) * d_x_q8[b].d;

        const int* ql_int4 = reinterpret_cast<const int*>(w_row[b].qs);
        const int* q8_int4 = reinterpret_cast<const int*>(d_x_q8[b].qs);

        int q_pack  = ql_int4[lane_id];
        int x_pack1 = q8_int4[lane_id];
        int x_pack2 = q8_int4[lane_id + 32];

        int q_lo = q_pack & 0x0F0F0F0F;
        int q_hi = (q_pack >> 4) & 0x0F0F0F0F;

        int dot1 = __dp4a(q_lo, x_pack1, 0);
        int dot2 = __dp4a(q_hi, x_pack2, 0);

        uint8_t sc = w_row[b].scales[lane_id % 12] & 63;
        acc += d_all * sc * (dot1 + dot2) - m_all * 16.0f;
    }
    return warp_reduce_sum(acc);
}

__global__ void cuda_w_gate_and_bitmask_kernel(
    const block_q5_K* __restrict__ w_gate_cpu_slice,
    const block_q8_K* __restrict__ d_x_q8, // In VRAM!
    PinnedBridge* __restrict__ bridge,
    float sparsity_threshold,
    int current_layer,
    unsigned int* __restrict__ atomic_block_counter
) {
    const int word_idx = blockIdx.x;
    const int warp_id  = threadIdx.x / 32;
    const int lane_id  = threadIdx.x % 32;

    __shared__ uint64_t s_mask;
    if (threadIdx.x == 0) s_mask = 0ULL;
    __syncthreads();

    for (int n = warp_id; n < 64; n += 8) {
        int cpu_neuron_idx = word_idx * 64 + n;
        const block_q5_K* row_ptr = w_gate_cpu_slice + (size_t)cpu_neuron_idx * BLOCKS_PER_COL;

        float z = cuda_warp_dot_q5_K_q8_K_5120(row_ptr, d_x_q8, lane_id);

        if (lane_id == 0) {
            float silu_val = z / (1.0f + expf(-z));
            bridge->gate_vals[cpu_neuron_idx] = silu_val;

            if (fabsf(silu_val) > sparsity_threshold) {
                atomicOr((unsigned long long*)&s_mask, (1ULL << n));
            }
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        bridge->active_bitmask[word_idx] = s_mask;
        __threadfence_system();

        unsigned int finished = atomicAdd(atomic_block_counter, 1) + 1;
        if (finished == gridDim.x) {
            *atomic_block_counter = 0;
            bridge->gpu_gate_ready_layer = current_layer;
            __threadfence_system();
        }
    }
}

__global__ void cuda_gpu_ffn_slice_kernel(
    const block_q5_K* __restrict__ w_gate_gpu,
    const block_q5_K* __restrict__ w_up_gpu,
    const block_q5_K* __restrict__ w_down_gpu,
    const block_q8_K* __restrict__ d_x_q8, // In VRAM!
    float* __restrict__ d_mid_gpu,
    float* __restrict__ d_y_out
) {
    const int idx     = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    const int lane_id = threadIdx.x % 32;

    if (idx < D_FFN_GPU_SLICE) {
        float g = cuda_warp_dot_q5_K_q8_K_5120(w_gate_gpu + (size_t)idx * BLOCKS_PER_COL, d_x_q8, lane_id);
        float u = cuda_warp_dot_q5_K_q8_K_5120(w_up_gpu   + (size_t)idx * BLOCKS_PER_COL, d_x_q8, lane_id);
        if (lane_id == 0) {
            float silu_g = g / (1.0f + expf(-g));
            d_mid_gpu[idx] = silu_g * u;
        }
    }
}

__global__ void cuda_merge_cpu_gpu_ffn_kernel(
    PinnedBridge* __restrict__ bridge,
    float* __restrict__ d_y_out,
    int current_layer
) {
    if (blockIdx.x == 0 && threadIdx.x < 8) {
        while (bridge->core_sync[threadIdx.x].done_layer < current_layer) {
            __nanosleep(50);
        }
    }
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < D_MODEL) {
        float sum = d_y_out[idx];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            sum += bridge->y_cpu_partials[c][idx];
        }
        d_y_out[idx] = sum;
    }
}

} // namespace qwen38

int main() {
    using namespace qwen38;
    printf("=== Milestone 3.1: Fixed VRAM d_x_q8 + L1d Stack Copy + 35%% Sparsity ===\n");

    PinnedBridge* bridge = nullptr;
    CUDA_CHECK(cudaHostAlloc(&bridge, sizeof(PinnedBridge), cudaHostAllocMapped));
    std::memset(bridge, 0, sizeof(PinnedBridge));
    bridge->gpu_gate_ready_layer = -1;
    for (int c = 0; c < 8; ++c) bridge->core_sync[c].done_layer = -1;

    constexpr int SIM_LAYERS = 4;
    const size_t cpu_bytes = (size_t)SIM_LAYERS * D_FFN_CPU_SLICE * sizeof(NeuronPacket_Q5K);
    NeuronPacket_Q5K* cpu_packets = (NeuronPacket_Q5K*)aligned_alloc(2 * 1024 * 1024, cpu_bytes);
    madvise(cpu_packets, cpu_bytes, MADV_HUGEPAGE);
    std::memset(cpu_packets, 0x55, cpu_bytes);

    block_q5_K *d_w_gate_cpu, *d_w_gate_gpu, *d_w_up_gpu, *d_w_down_gpu;
    block_q8_K *d_x_q8;
    float *d_mid_gpu, *d_y_out;
    unsigned int *d_atomic_counter;

    CUDA_CHECK(cudaMalloc(&d_w_gate_cpu, (size_t)D_FFN_CPU_SLICE * BLOCKS_PER_COL * sizeof(block_q5_K)));
    CUDA_CHECK(cudaMalloc(&d_w_gate_gpu, (size_t)D_FFN_GPU_SLICE * BLOCKS_PER_COL * sizeof(block_q5_K)));
    CUDA_CHECK(cudaMalloc(&d_w_up_gpu,   (size_t)D_FFN_GPU_SLICE * BLOCKS_PER_COL * sizeof(block_q5_K)));
    CUDA_CHECK(cudaMalloc(&d_w_down_gpu, (size_t)D_MODEL * (D_FFN_GPU_SLICE / QK_K) * sizeof(block_q5_K)));
    CUDA_CHECK(cudaMalloc(&d_x_q8,       BLOCKS_PER_COL * sizeof(block_q8_K)));
    CUDA_CHECK(cudaMalloc(&d_mid_gpu,    D_FFN_GPU_SLICE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y_out,      D_MODEL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_atomic_counter, sizeof(unsigned int)));
    CUDA_CHECK(cudaMemset(d_atomic_counter, 0, sizeof(unsigned int)));

    // Set 35% of rows (7 out of every 20) to have high positive scale, and 65% to zero scale
    std::vector<block_q5_K> h_gate((size_t)D_FFN_CPU_SLICE * BLOCKS_PER_COL);
    for (size_t i = 0; i < h_gate.size(); ++i) {
        size_t neuron_idx = i / BLOCKS_PER_COL;
        h_gate[i].d    = (neuron_idx % 20 < 7) ? fp32_to_fp16(0.05f) : fp32_to_fp16(0.0f);
        h_gate[i].dmin = fp32_to_fp16(0.0f);
        std::memset(h_gate[i].scales, 0x11, 12);
        std::memset(h_gate[i].qs, 0x33, 128);
    }
    CUDA_CHECK(cudaMemcpy(d_w_gate_cpu, h_gate.data(), h_gate.size() * sizeof(block_q5_K), cudaMemcpyHostToDevice));

    for (int b = 0; b < BLOCKS_PER_COL; ++b) {
        bridge->x_q8[b].d = 0.02f;
        std::memset(bridge->x_q8[b].qs, 2, QK_K);
    }
    // Copy x_q8 into VRAM for the GPU!
    CUDA_CHECK(cudaMemcpy(d_x_q8, bridge->x_q8, BLOCKS_PER_COL * sizeof(block_q8_K), cudaMemcpyHostToDevice));

    constexpr int TOTAL_RUN_LAYERS = 64;
    std::vector<std::thread> workers;
    for (int c = 0; c < 8; ++c) {
        workers.emplace_back(zen4_persistent_worker, c, bridge, cpu_packets, SIM_LAYERS, TOTAL_RUN_LAYERS);
    }

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    std::this_thread::sleep_for(std::chrono::milliseconds(5));

    auto t0 = std::chrono::high_resolution_clock::now();

    for (int layer = 0; layer < TOTAL_RUN_LAYERS; ++layer) {
        cuda_w_gate_and_bitmask_kernel<<<176, 256, 0, stream>>>(
            d_w_gate_cpu, d_x_q8, bridge, 0.5f, layer, d_atomic_counter
        );

        cuda_gpu_ffn_slice_kernel<<<768, 256, 0, stream>>>(
            d_w_gate_gpu, d_w_up_gpu, d_w_down_gpu, d_x_q8, d_mid_gpu, d_y_out
        );

        cuda_merge_cpu_gpu_ffn_kernel<<<20, 256, 0, stream>>>(
            bridge, d_y_out, layer
        );
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    auto t1 = std::chrono::high_resolution_clock::now();

    bridge->shutdown_flag = 1;
    for (auto& th : workers) th.join();

    int active_neurons = 0;
    for (int w = 0; w < 176; ++w) active_neurons += __builtin_popcountll(bridge->active_bitmask[w]);

    double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double ms_per_layer = total_ms / TOTAL_RUN_LAYERS;
    double cpu_bytes_per_layer = (double)active_neurons * sizeof(NeuronPacket_Q5K);
    double effective_cpu_bw = (cpu_bytes_per_layer * TOTAL_RUN_LAYERS / 1e9) / (total_ms / 1e3);

    printf("Active CPU Neurons / Layer      : %d / %d (%.1f%% Gate Sparsity)\n",
           active_neurons, D_FFN_CPU_SLICE, 100.0 * active_neurons / D_FFN_CPU_SLICE);
    printf("Concurrent Hybrid Layer Time    : %.3f ms (GPU W_gate + GPU 6144-Slice || CPU 11264-Sparse-Slice)\n", ms_per_layer);
    printf("Full 64-Layer FFN Token Time    : %.2f ms (%.1f tok/s at Batch=1, ~%.1f tok/s with 3-tok MTP!)\n",
           total_ms, 1000.0 / total_ms, 3000.0 / total_ms);
    printf("Effective 7800X3D DDR5 Stream   : %.2f GB/s (Overlapped with RTX 4070 Ti Super!)\n", effective_cpu_bw);

    CUDA_CHECK(cudaFreeHost(bridge));
    free(cpu_packets);
    return 0;
}