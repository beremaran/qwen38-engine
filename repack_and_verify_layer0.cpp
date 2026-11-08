#include "qwen38_common.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <numeric>
#include <algorithm>
#include <chrono>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <omp.h>

namespace qwen38 {

inline float bf16_to_fp32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

void quantize_block_q5_K(const float* __restrict__ x, block_q5_K* __restrict__ y) {
    float scales[8], mins[8];
    uint8_t L[QK_K];
    float max_scale = 0.f, max_min = 0.f;
    for (int j = 0; j < 8; ++j) {
        const float* x_sub = x + 32 * j;
        float min_val = x_sub[0], max_val = x_sub[0];
        for (int i = 1; i < 32; ++i) {
            min_val = std::min(min_val, x_sub[i]);
            max_val = std::max(max_val, x_sub[i]);
        }
        if (min_val > 0.f) min_val = 0.f;
        scales[j] = (max_val - min_val) / 31.0f;
        mins[j]   = -min_val;
        max_scale = std::max(max_scale, scales[j]);
        max_min   = std::max(max_min, mins[j]);
    }
    float inv_scale = max_scale > 0.f ? 63.f / max_scale : 0.f;
    float inv_min   = max_min   > 0.f ? 63.f / max_min   : 0.f;
    uint8_t q_scales[8], q_mins[8];
    for (int j = 0; j < 8; ++j) {
        q_scales[j] = (uint8_t)std::min(63, (int)std::round(scales[j] * inv_scale));
        q_mins[j]   = (uint8_t)std::min(63, (int)std::round(mins[j]   * inv_min));
    }
    y->d    = fp32_to_fp16(max_scale / 63.f);
    y->dmin = fp32_to_fp16(max_min   / 63.f);
    for (int j = 0; j < 4; ++j) {
        y->scales[j]     = (q_scales[j] & 63) | ((q_scales[j + 4] >> 4) << 6);
        y->scales[j + 4] = (q_mins[j]   & 63) | ((q_mins[j + 4]   >> 4) << 6);
        y->scales[j + 8] = (q_scales[j + 4] & 0x0F) | ((q_mins[j + 4] & 0x0F) << 4);
    }
    const float d_real   = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(y->d)));
    const float min_real = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(y->dmin)));
    for (int j = 0; j < 8; ++j) {
        const float d_sub = d_real * q_scales[j];
        const float m_sub = min_real * q_mins[j];
        const float id    = d_sub > 0.f ? 1.f / d_sub : 0.f;
        for (int i = 0; i < 32; ++i) {
            int l = (int)std::round((x[32 * j + i] + m_sub) * id);
            L[32 * j + i] = (uint8_t)std::clamp(l, 0, 31);
        }
    }
    std::memset(y->qh, 0, sizeof(y->qh));
    uint8_t* ql = y->qs;
    uint8_t m1 = 1, m2 = 2;
    for (int n = 0; n < QK_K; n += 64) {
        for (int j = 0; j < 32; ++j) {
            int l1 = L[n + j], l2 = L[n + j + 32];
            if (l1 > 15) { y->qh[j] |= m1; l1 -= 16; }
            if (l2 > 15) { y->qh[j] |= m2; l2 -= 16; }
            ql[j] = (uint8_t)(l1 | (l2 << 4));
        }
        ql += 32;
        m1 <<= 2;
        m2 <<= 2;
    }
}

void quantize_row_q8_K_5120(const float* __restrict__ x, block_q8_K* __restrict__ y) {
    for (int b = 0; b < BLOCKS_PER_COL; ++b) {
        const float* xb = x + b * QK_K;
        float max_abs = 0.f;
        for (int i = 0; i < QK_K; ++i) max_abs = std::max(max_abs, std::abs(xb[i]));
        const float iscale = max_abs > 0.f ? 127.f / max_abs : 0.f;
        y[b].d = max_abs / 127.f;
        for (int j = 0; j < 16; ++j) {
            int sum = 0;
            for (int i = 0; i < 16; ++i) {
                int v = std::clamp((int)std::round(xb[16 * j + i] * iscale), -127, 127);
                y[b].qs[16 * j + i] = (int8_t)v;
                sum += v;
            }
            y[b].bsums[j] = (int16_t)sum;
        }
    }
}

inline float avx512_vec_dot_q5_K_q8_K_5120_fast(const block_q5_K* __restrict__ w_up, const block_q8_K* __restrict__ x_q8) {
    __m512 acc_f32 = _mm512_setzero_ps();
    float min_corr = 0.0f;
    const __m256i mask_4bit = _mm256_set1_epi8(0x0F), bit_16 = _mm256_set1_epi8(0x10);
    for (int b = 0; b < BLOCKS_PER_COL; ++b) {
        const float d_all = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(w_up[b].d))) * x_q8[b].d;
        const float m_all = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(w_up[b].dmin))) * x_q8[b].d;
        const uint8_t* ql = w_up[b].qs;
        const int8_t*  q8 = x_q8[b].qs;
        __m256i qh_vec    = _mm256_loadu_si256((const __m256i*)w_up[b].qh);
        int is = 0, block_min_sum = 0;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, w_up[b].scales, &sc1, &m1);
            get_scale_min_k4(is + 1, w_up[b].scales, &sc2, &m2);
            __m256i ql_vec = _mm256_loadu_si256((const __m256i*)ql);
            __m256i q5_lo  = _mm256_or_si256(_mm256_and_si256(ql_vec, mask_4bit), _mm256_and_si256(_mm256_slli_epi16(qh_vec, 4), bit_16));
            __m256i q5_hi  = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql_vec, 4), mask_4bit), _mm256_and_si256(_mm256_slli_epi16(qh_vec, 3), bit_16));
            qh_vec = _mm256_srli_epi16(qh_vec, 2);
            __m512i u8_64 = _mm512_inserti64x4(_mm512_castsi256_si512(q5_lo), q5_hi, 1);
            __m512i dot32 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u8_64, _mm512_loadu_si512((const __m512i*)(q8 + j)));
            __m512 scale_vec = _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(d_all * sc1), _mm512_set1_ps(d_all * sc2));
            acc_f32 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot32), scale_vec, acc_f32);
            block_min_sum += m1 * (x_q8[b].bsums[j/16] + x_q8[b].bsums[j/16+1]) + m2 * (x_q8[b].bsums[j/16+2] + x_q8[b].bsums[j/16+3]);
            ql += 32; is += 2;
        }
        min_corr += m_all * block_min_sum;
    }
    return _mm512_reduce_add_ps(acc_f32) - min_corr;
}

inline void avx512_vec_mad_1x_q5_K_5120(float* __restrict__ y_l1, const block_q5_K* __restrict__ col0, float m0) {
    const __m256i mask_4bit = _mm256_set1_epi8(0x0F), bit_16 = _mm256_set1_epi8(0x10);
    for (int b = 0; b < BLOCKS_PER_COL; ++b) {
        const float d0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(col0[b].d))) * m0;
        const float n0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(col0[b].dmin))) * m0;
        __m256i qh0 = _mm256_loadu_si256((const __m256i*)col0[b].qh);
        const uint8_t* ql = col0[b].qs;
        float* y_ptr = y_l1 + b * QK_K;
        int is = 0;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, col0[b].scales, &sc1, &m1);
            get_scale_min_k4(is + 1, col0[b].scales, &sc2, &m2);
            const __m512 v_d1 = _mm512_set1_ps(d0 * sc1), v_min1 = _mm512_set1_ps(-n0 * m1);
            const __m512 v_d2 = _mm512_set1_ps(d0 * sc2), v_min2 = _mm512_set1_ps(-n0 * m2);
            __m256i ql_vec = _mm256_loadu_si256((const __m256i*)ql);
            __m256i q5_lo  = _mm256_or_si256(_mm256_and_si256(ql_vec, mask_4bit), _mm256_and_si256(_mm256_slli_epi16(qh0, 4), bit_16));
            __m256i q5_hi  = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql_vec, 4), mask_4bit), _mm256_and_si256(_mm256_slli_epi16(qh0, 3), bit_16));
            qh0 = _mm256_srli_epi16(qh0, 2);
            __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(q5_lo)));
            __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(q5_lo, 1)));
            __m512 w2 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(q5_hi)));
            __m512 w3 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(q5_hi, 1)));
            _mm512_store_ps(y_ptr + 0,  _mm512_add_ps(_mm512_load_ps(y_ptr + 0),  _mm512_fmadd_ps(w0, v_d1, v_min1)));
            _mm512_store_ps(y_ptr + 16, _mm512_add_ps(_mm512_load_ps(y_ptr + 16), _mm512_fmadd_ps(w1, v_d1, v_min1)));
            _mm512_store_ps(y_ptr + 32, _mm512_add_ps(_mm512_load_ps(y_ptr + 32), _mm512_fmadd_ps(w2, v_d2, v_min2)));
            _mm512_store_ps(y_ptr + 48, _mm512_add_ps(_mm512_load_ps(y_ptr + 48), _mm512_fmadd_ps(w3, v_d2, v_min2)));
            ql += 32; y_ptr += 64; is += 2;
        }
    }
}

struct MappedShard {
    int fd = -1; size_t file_size = 0;
    const uint8_t* base_ptr = nullptr; const uint8_t* data_start = nullptr;
    std::string header_json;
    bool open_shard(const std::string& path) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st; fstat(fd, &st); file_size = st.st_size;
        base_ptr = (const uint8_t*)mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        uint64_t header_len = *reinterpret_cast<const uint64_t*>(base_ptr);
        header_json.assign(reinterpret_cast<const char*>(base_ptr + 8), header_len);
        data_start = base_ptr + 8 + header_len;
        return true;
    }
    const uint16_t* get_bf16_tensor(const std::string& name) const {
        size_t pos = header_json.find("\"" + name + "\"");
        if (pos == std::string::npos) return nullptr;
        size_t off_pos = header_json.find("\"data_offsets\"", pos);
        size_t brk_open = header_json.find('[', off_pos);
        size_t comma = header_json.find(',', brk_open);
        size_t start_off = std::stoull(header_json.substr(brk_open + 1, comma - brk_open - 1));
        return reinterpret_cast<const uint16_t*>(data_start + start_off);
    }
};

} // namespace qwen38

int main() {
    using namespace qwen38;
    printf("=== Qwen 3.8 27B FULL-LAYER (6,144 GPU Hot + 11,264 CPU Sparse) Accuracy Test ===\n\n");

    MappedShard shard1;
    shard1.open_shard("./model/model-00001-of-00018.safetensors");
    const uint16_t* bf16_gate = shard1.get_bf16_tensor("model.language_model.layers.0.mlp.gate_proj.weight");
    const uint16_t* bf16_up   = shard1.get_bf16_tensor("model.language_model.layers.0.mlp.up_proj.weight");
    const uint16_t* bf16_down = shard1.get_bf16_tensor("model.language_model.layers.0.mlp.down_proj.weight");

    // 1. Score all 17,408 neurons by L2 Importance: ||gate_row|| * ||up_row|| * ||down_col||
    std::vector<float> scores(D_FFN, 0.0f);
    std::vector<float> down_col_norm_sq(D_FFN, 0.0f);

    #pragma omp parallel for schedule(static)
    for (int j = 0; j < D_FFN; ++j) {
        double g_sq = 0.0, u_sq = 0.0, d_sq = 0.0;
        const uint16_t* g_row = bf16_gate + (size_t)j * D_MODEL;
        const uint16_t* u_row = bf16_up   + (size_t)j * D_MODEL;
        for (int i = 0; i < D_MODEL; ++i) {
            float g = bf16_to_fp32(g_row[i]);
            float u = bf16_to_fp32(u_row[i]);
            float d = bf16_to_fp32(bf16_down[(size_t)i * D_FFN + j]);
            g_sq += g * g; u_sq += u * u; d_sq += d * d;
        }
        scores[j] = (float)(std::sqrt(g_sq) * std::sqrt(u_sq) * std::sqrt(d_sq));
    }

    // Sort neuron indices [0..17407] descending by Hotness Score!
    std::vector<int> perm(D_FFN);
    std::iota(perm.begin(), perm.end(), 0);
    std::sort(perm.begin(), perm.end(), [&](int a, int b) { return scores[a] > scores[b]; });

    printf("Top-1 Hottest Neuron Score : %.2f (Neuron #%d)\n", scores[perm[0]], perm[0]);
    printf("6144th Neuron Cutoff Score : %.2f (Neuron #%d -> GPU VRAM boundary)\n", scores[perm[6143]], perm[6143]);
    printf("Coldest Neuron Score       : %.2f (Neuron #%d)\n\n", scores[perm[D_FFN - 1]], perm[D_FFN - 1]);

    // 2. Repack all 17,408 neurons in Hot-Sorted Order (0..6143 = GPU 100% Dense, 6144..17407 = CPU Sparse)
    NeuronPacket_Q5K* all_packets = (NeuronPacket_Q5K*)aligned_alloc(64, (size_t)D_FFN * sizeof(NeuronPacket_Q5K));
    block_q5_K* all_w_gate_q5     = (block_q5_K*)aligned_alloc(64, (size_t)D_FFN * BLOCKS_PER_COL * sizeof(block_q5_K));

    #pragma omp parallel for schedule(static)
    for (int sorted_idx = 0; sorted_idx < D_FFN; ++sorted_idx) {
        int orig_j = perm[sorted_idx];
        float buf[QK_K];
        const uint16_t* g_row = bf16_gate + (size_t)orig_j * D_MODEL;
        const uint16_t* u_row = bf16_up   + (size_t)orig_j * D_MODEL;

        for (int b = 0; b < BLOCKS_PER_COL; ++b) {
            for (int k = 0; k < QK_K; ++k) buf[k] = bf16_to_fp32(g_row[b * QK_K + k]);
            quantize_block_q5_K(buf, &all_w_gate_q5[sorted_idx * BLOCKS_PER_COL + b]);

            for (int k = 0; k < QK_K; ++k) buf[k] = bf16_to_fp32(u_row[b * QK_K + k]);
            quantize_block_q5_K(buf, &all_packets[sorted_idx].w_up_row[b]);

            for (int k = 0; k < QK_K; ++k) {
                int row_idx = b * QK_K + k;
                buf[k] = bf16_to_fp32(bf16_down[(size_t)row_idx * D_FFN + orig_j]);
            }
            quantize_block_q5_K(buf, &all_packets[sorted_idx].w_down_col[b]);
        }
    }

    // 3. Compute Full-Layer Ground-Truth BF16 Reference (all 17,408 neurons)
    alignas(64) float x_fp32[D_MODEL];
    alignas(64) block_q8_K x_q8[BLOCKS_PER_COL];
    for (int i = 0; i < D_MODEL; ++i) x_fp32[i] = std::sin(i * 0.13f) * 0.5f;
    quantize_row_q8_K_5120(x_fp32, x_q8);

    std::vector<float> mid_bf16(D_FFN);
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < D_FFN; ++j) {
        const uint16_t* g_row = bf16_gate + (size_t)j * D_MODEL;
        const uint16_t* u_row = bf16_up   + (size_t)j * D_MODEL;
        float g = 0.f, u = 0.f;
        for (int i = 0; i < D_MODEL; ++i) {
            g += bf16_to_fp32(g_row[i]) * x_fp32[i];
            u += bf16_to_fp32(u_row[i]) * x_fp32[i];
        }
        mid_bf16[j] = (g / (1.0f + std::exp(-g))) * u;
    }

    std::vector<float> y_ref_full(D_MODEL, 0.0f);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < D_MODEL; ++r) {
        const uint16_t* d_row = bf16_down + (size_t)r * D_FFN;
        float sum = 0.f;
        for (int j = 0; j < D_FFN; ++j) sum += bf16_to_fp32(d_row[j]) * mid_bf16[j];
        y_ref_full[r] = sum;
    }

    // 4. Evaluate GPU Slice (First 6,144 Hot Neurons - 100% Dense in VRAM)
    alignas(64) float y_gpu_dense[D_MODEL] = {0};
    for (int j = 0; j < D_FFN_GPU_SLICE; ++j) {
        float g_q5 = avx512_vec_dot_q5_K_q8_K_5120_fast(&all_w_gate_q5[j * BLOCKS_PER_COL], x_q8);
        float silu_g = g_q5 / (1.0f + std::exp(-g_q5));
        float u_q5 = avx512_vec_dot_q5_K_q8_K_5120_fast(all_packets[j].w_up_row, x_q8);
        avx512_vec_mad_1x_q5_K_5120(y_gpu_dense, all_packets[j].w_down_col, silu_g * u_q5);
    }

    // 5. Evaluate CPU Slice (Remaining 11,264 Cold Neurons) at Varying Gate Sparsities
    std::vector<float> cpu_gates(D_FFN_CPU_SLICE);
    std::vector<float> cpu_gates_abs(D_FFN_CPU_SLICE);
    for (int j = 0; j < D_FFN_CPU_SLICE; ++j) {
        int s_idx = D_FFN_GPU_SLICE + j;
        float g_q5 = avx512_vec_dot_q5_K_q8_K_5120_fast(&all_w_gate_q5[s_idx * BLOCKS_PER_COL], x_q8);
        float silu_g = g_q5 / (1.0f + std::exp(-g_q5));
        cpu_gates[j] = silu_g;
        cpu_gates_abs[j] = std::abs(silu_g);
    }
    std::sort(cpu_gates_abs.begin(), cpu_gates_abs.end(), std::greater<float>());

    printf("| CPU Slice Sparsity | Total Layer Active | Full-Layer Cosine Sim vs BF16 | Rel L2 Error |\n");
    printf("|--------------------|--------------------|-------------------------------|--------------|\n");

    float cpu_ratios[] = {1.00f, 0.65f, 0.50f, 0.40f, 0.35f};
    for (float ratio : cpu_ratios) {
        int k_idx = std::min((int)(D_FFN_CPU_SLICE * ratio), D_FFN_CPU_SLICE - 1);
        float thresh = (ratio >= 1.0f) ? -1.0f : cpu_gates_abs[k_idx];

        alignas(64) float y_total[D_MODEL];
        std::memcpy(y_total, y_gpu_dense, sizeof(y_total));

        int cpu_active = 0;
        for (int j = 0; j < D_FFN_CPU_SLICE; ++j) {
            if (std::abs(cpu_gates[j]) >= thresh) {
                cpu_active++;
                int s_idx = D_FFN_GPU_SLICE + j;
                float u_j = avx512_vec_dot_q5_K_q8_K_5120_fast(all_packets[s_idx].w_up_row, x_q8);
                avx512_vec_mad_1x_q5_K_5120(y_total, all_packets[s_idx].w_down_col, cpu_gates[j] * u_j);
            }
        }

        double dot = 0.0, norm_ref = 0.0, norm_test = 0.0, diff_sq = 0.0;
        for (int i = 0; i < D_MODEL; ++i) {
            dot       += (double)y_ref_full[i] * y_total[i];
            norm_ref  += (double)y_ref_full[i] * y_ref_full[i];
            norm_test += (double)y_total[i] * y_total[i];
            double d   = (double)y_ref_full[i] - y_total[i];
            diff_sq   += d * d;
        }
        double cos_sim = dot / (std::sqrt(norm_ref) * std::sqrt(norm_test));
        double rel_err = std::sqrt(diff_sq / norm_ref);

        int total_active = D_FFN_GPU_SLICE + cpu_active;
        printf("| %16.0f%%  | %5d / 17408 (%2.0f%%) |                     %.6f  |     %.4f   |\n",
               ratio * 100.0f, total_active, 100.0f * total_active / D_FFN, cos_sim, rel_err);
    }

    free(all_packets);
    free(all_w_gate_q5);
    return 0;
}