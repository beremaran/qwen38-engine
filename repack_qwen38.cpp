#include "qwen38_common.hpp"
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <omp.h>

namespace qwen38 {

// Reference Dequantizer: 1 block_q5_K (256 weights) -> 256 floats
void dequantize_block_q5_K(const block_q5_K* b, float* y) {
    const float d   = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(b->d)));
    const float min = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(b->dmin)));

    const uint8_t* ql = b->qs;
    const uint8_t* qh = b->qh;
    int is = 0;
    uint8_t u1 = 1, u2 = 2;

    for (int j = 0; j < QK_K; j += 64) {
        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4(is + 0, b->scales, &sc1, &m1);
        get_scale_min_k4(is + 1, b->scales, &sc2, &m2);
        const float d1 = d * sc1, min1 = min * m1;
        const float d2 = d * sc2, min2 = min * m2;

        for (int l = 0; l < 32; ++l) {
            y[j + l]      = d1 * ((ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0)) - min1;
            y[j + l + 32] = d2 * ((ql[l] >>   4) + ((qh[l] & u2) ? 16 : 0)) - min2;
        }
        ql += 32;
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
}

// High-precision Q5_K Quantizer: 256 floats -> 1 block_q5_K (for transposing W_down columns)
void quantize_block_q5_K(const float* x, block_q5_K* y) {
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

    // Pack 6-bit scales & mins into 12 bytes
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

// Repacks one layer's CPU slice (11,264 neurons) from standard GGUF row-major W_up & W_down
void repack_layer_cpu_slice(
    const block_q5_K* gguf_w_up,   // Shape: [D_FFN = 17408 rows, 20 blocks/row]
    const block_q5_K* gguf_w_down, // Shape: [D_MODEL = 5120 rows, 68 blocks/row]
    NeuronPacket_Q5K* out_packets  // Output: 11,264 contiguous NeuronPacket_Q5K structs
) {
    // 1. Dequantize the CPU portion of W_down (rows 0..5119, cols 6144..17407) into a transposed buffer
    // Size: 11,264 * 5,120 * 4 bytes = 230.6 MB (easily fits in your 64GB RAM)
    std::vector<float> w_down_transposed((size_t)D_FFN_CPU_SLICE * D_MODEL);

    constexpr int BLOCKS_PER_FFN_ROW = D_FFN / QK_K;         // 68 blocks per row of W_down
    constexpr int GPU_OFFSET_BLOCKS  = D_FFN_GPU_SLICE / QK_K; // Skip first 24 blocks (6,144 cols)
    constexpr int CPU_BLOCKS         = D_FFN_CPU_SLICE / QK_K; // Process remaining 44 blocks (11,264 cols)

    #pragma omp parallel for schedule(static)
    for (int row = 0; row < D_MODEL; ++row) {
        float tmp[QK_K];
        const block_q5_K* row_ptr = gguf_w_down + (size_t)row * BLOCKS_PER_FFN_ROW + GPU_OFFSET_BLOCKS;
        for (int b = 0; b < CPU_BLOCKS; ++b) {
            dequantize_block_q5_K(&row_ptr[b], tmp);
            for (int k = 0; k < QK_K; ++k) {
                int cpu_neuron_idx = b * QK_K + k; // [0 .. 11263]
                w_down_transposed[(size_t)cpu_neuron_idx * D_MODEL + row] = tmp[k];
            }
        }
    }

    // 2. Build the 11,264 interleaved [W_up_row[j] | W_down_col[j]] packets
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < D_FFN_CPU_SLICE; ++j) {
        int global_neuron_idx = D_FFN_GPU_SLICE + j;

        // A. Direct memcpy for W_up_row[j] (already contiguous row of 20 Q5_K blocks in GGUF!)
        const block_q5_K* src_up = gguf_w_up + (size_t)global_neuron_idx * BLOCKS_PER_COL;
        std::memcpy(out_packets[j].w_up_row, src_up, BLOCKS_PER_COL * sizeof(block_q5_K));

        // B. Quantize the transposed 5,120-element column j of W_down into 20 Q5_K blocks
        const float* col_fp32 = &w_down_transposed[(size_t)j * D_MODEL];
        for (int b = 0; b < BLOCKS_PER_COL; ++b) {
            quantize_block_q5_K(col_fp32 + b * QK_K, &out_packets[j].w_down_col[b]);
        }
    }
}

} // namespace qwen38