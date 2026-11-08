#pragma once
#include "../qwen38_common.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <omp.h>

// Shared by every offline repacker tool: quantizes lossless BF16 safetensors
// weights into the engine's Q5_K/Q8_K formats and mmaps the safetensors shards.
// Canonical home for logic that used to be copy-pasted across repack_full_model.cpp,
// repack_and_verify_layer0.cpp, and the now-deleted repack_safetensors.cpp / repack_qwen38.cpp.

namespace qwen38 {

inline void quantize_block_q5_K(const float* __restrict__ x, block_q5_K* __restrict__ y) {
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
        ql += 32; m1 <<= 2; m2 <<= 2;
    }
}

// Inverse of quantize_block_q5_K. Only the repack self-checks need this;
// the hot consumption path (AVX-512/CUDA warp dot products) never
// dequantizes, it dots the packed blocks directly against Q8_K activations.
inline void dequantize_block_q5_K(const block_q5_K* __restrict__ b, float* __restrict__ y) {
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
        ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
    }
}

// Quantize any row-major BF16 matrix [rows, cols] -> Q5_K in parallel.
inline void quantize_matrix_bf16_to_q5K(const uint16_t* __restrict__ src_bf16, int rows, int cols, block_q5_K* __restrict__ dst_q5) {
    const int blocks_per_row = cols / QK_K;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        float buf[QK_K];
        const uint16_t* row_ptr = src_bf16 + (size_t)r * cols;
        block_q5_K* out_ptr     = dst_q5   + (size_t)r * blocks_per_row;
        for (int b = 0; b < blocks_per_row; ++b) {
            for (int k = 0; k < QK_K; ++k) buf[k] = bf16_to_fp32(row_ptr[b * QK_K + k]);
            quantize_block_q5_K(buf, &out_ptr[b]);
        }
    }
}

inline void convert_bf16_to_fp32_array(const uint16_t* src, int count, float* dst) {
    for (int i = 0; i < count; ++i) dst[i] = bf16_to_fp32(src[i]);
}

// Quantizes a dense D_MODEL-length fp32 activation vector to Q8_K, for repacker
// self-checks that need to replay a layer's forward pass against a reference.
inline void quantize_row_q8_K_5120(const float* __restrict__ x, block_q8_K* __restrict__ y) {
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

// Zero-dependency mmap reader for one safetensors shard's header + BF16 payload.
struct MappedShard {
    int fd = -1;
    size_t file_size = 0;
    const uint8_t* base_ptr = nullptr;
    const uint8_t* data_start = nullptr;
    std::string header_json;

    bool open_shard(const std::string& path) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st;
        fstat(fd, &st);
        file_size = st.st_size;
        base_ptr = (const uint8_t*)mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (base_ptr == MAP_FAILED) return false;
        uint64_t header_len = *reinterpret_cast<const uint64_t*>(base_ptr);
        header_json.assign(reinterpret_cast<const char*>(base_ptr + 8), header_len);
        data_start = base_ptr + 8 + header_len;
        return true;
    }

    // out_bytes, when given, reports the tensor's byte span (needed for variable-sized
    // tensors like embed_tokens/lm_head/mtp.* that aren't fixed D_MODEL/D_FFN shapes).
    const uint16_t* get_bf16_tensor(const std::string& name, size_t* out_bytes = nullptr) const {
        size_t pos = header_json.find("\"" + name + "\"");
        if (pos == std::string::npos) return nullptr;
        size_t off_pos  = header_json.find("\"data_offsets\"", pos);
        size_t brk_open = header_json.find('[', off_pos);
        size_t comma    = header_json.find(',', brk_open);
        size_t brk_close= header_json.find(']', comma);
        size_t start_off = std::stoull(header_json.substr(brk_open + 1, comma - brk_open - 1));
        if (out_bytes) {
            size_t end_off = std::stoull(header_json.substr(comma + 1, brk_close - comma - 1));
            *out_bytes = end_off - start_off;
        }
        return reinterpret_cast<const uint16_t*>(data_start + start_off);
    }
};

// Maps every shard in a safetensors directory and resolves tensor names across all of them.
struct MultiShardLoader {
    std::string model_dir;
    std::vector<MappedShard*> shards;

    bool init(const std::string& dir, int num_shards = 18) {
        model_dir = dir;
        shards.resize(num_shards, nullptr);
        for (int i = 0; i < num_shards; ++i) {
            char path[512];
            snprintf(path, sizeof(path), "%s/model-%05d-of-%05d.safetensors", dir.c_str(), i + 1, num_shards);
            shards[i] = new MappedShard();
            if (!shards[i]->open_shard(path)) {
                fprintf(stderr, "Failed to mmap shard: %s\n", path);
                return false;
            }
        }
        return true;
    }

    const uint16_t* must_get(const std::string& name, size_t* out_bytes = nullptr) const {
        for (auto* s : shards) {
            if (const uint16_t* ptr = s->get_bf16_tensor(name, out_bytes)) return ptr;
        }
        fprintf(stderr, "FATAL: Tensor not found in any shard: %s\n", name.c_str());
        exit(1);
    }
};

} // namespace qwen38
