#include "qwen38_common.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <omp.h>

namespace qwen38 {

// Lossless BF16 -> FP32 conversion (BF16 is just the upper 16 bits of an IEEE-754 FP32 float!)
inline float bf16_to_fp32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

// High-precision BF16 -> Q5_K Quantizer (256 floats -> 176-byte block_q5_K)
void quantize_block_q5_K_from_fp32(const float* __restrict__ x, block_q5_K* __restrict__ y) {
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

// Zero-dependency Safetensors Shard Mapper
struct MappedShard {
    int fd = -1;
    size_t file_size = 0;
    const uint8_t* base_ptr = nullptr;
    const uint8_t* data_Start = nullptr;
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
        data_Start = base_ptr + 8 + header_len;
        return true;
    }

    // Finds tensor byte offset [start, end] inside this shard's JSON header
    const uint16_t* get_bf16_tensor(const std::string& tensor_name, size_t* out_bytes = nullptr) const {
        std::string key = "\"" + tensor_name + "\"";
        size_t pos = header_json.find(key);
        if (pos == std::string::npos) return nullptr;

        size_t off_pos = header_json.find("\"data_offsets\"", pos);
        if (off_pos == std::string::npos) return nullptr;
        size_t brk_open = header_json.find('[', off_pos);
        size_t comma    = header_json.find(',', brk_open);
        size_t brk_close= header_json.find(']', comma);

        size_t start_off = std::stoull(header_json.substr(brk_open + 1, comma - brk_open - 1));
        size_t end_off   = std::stoull(header_json.substr(comma + 1, brk_close - comma - 1));
        if (out_bytes) *out_bytes = (end_off - start_off);
        return reinterpret_cast<const uint16_t*>(data_Start + start_off);
    }
};

// Multi-shard Safetensors Directory Loader
struct SafetensorsModel {
    std::string model_dir;
    std::unordered_map<std::string, MappedShard*> loaded_shards;

    const uint16_t* find_tensor(const std::string& name, size_t* out_bytes = nullptr) {
        for (auto& kv : loaded_shards) {
            if (auto* ptr = kv.second->get_bf16_tensor(name, out_bytes)) return ptr;
        }
        return nullptr;
    }

    bool load_all_shards(const std::string& dir, int num_shards) {
        model_dir = dir;
        for (int i = 1; i <= num_shards; ++i) {
            char buf[512];
            snprintf(buf, sizeof(buf), "%s/model-%05d-of-%05d.safetensors", dir.c_str(), i, num_shards);
            auto* shard = new MappedShard();
            if (!shard->open_shard(buf)) {
                fprintf(stderr, "Failed to open shard: %s\n", buf);
                return false;
            }
            loaded_shards[buf] = shard;
        }
        return true;
    }
};

// Repacks 1 full layer's MLP directly from lossless BF16 Safetensors into:
// 1. CPU Interleaved NeuronPacket_Q5K [11,264 neurons] (with W_down transposed once from BF16!)
// 2. GPU W_gate_cpu [11,264 rows], W_gate_gpu [6,144 rows], W_up_gpu [6,144 rows], W_down_gpu [5,120 x 6,144]
void repack_layer_from_bf16(
    const uint16_t* __restrict__ bf16_gate, // Shape: [17408, 5120] row-major BF16
    const uint16_t* __restrict__ bf16_up,   // Shape: [17408, 5120] row-major BF16
    const uint16_t* __restrict__ bf16_down, // Shape: [5120, 17408] row-major BF16
    NeuronPacket_Q5K* __restrict__ out_cpu_packets, // [11264]
    block_q5_K* __restrict__ out_gpu_gate_cpu,      // [11264 * 20]
    block_q5_K* __restrict__ out_gpu_gate_slice,    // [6144 * 20]
    block_q5_K* __restrict__ out_gpu_up_slice       // [6144 * 20]
) {
    // 1. Quantize GPU slice (first 6,144 rows of gate_proj and up_proj)
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < D_FFN_GPU_SLICE; ++r) {
        float row_fp32[D_MODEL];
        const uint16_t* g_row = bf16_gate + (size_t)r * D_MODEL;
        const uint16_t* u_row = bf16_up   + (size_t)r * D_MODEL;

        for (int b = 0; b < BLOCKS_PER_COL; ++b) {
            for (int k = 0; k < QK_K; ++k) row_fp32[k] = bf16_to_fp32(g_row[b * QK_K + k]);
            quantize_block_q5_K_from_fp32(row_fp32, &out_gpu_gate_slice[r * BLOCKS_PER_COL + b]);

            for (int k = 0; k < QK_K; ++k) row_fp32[k] = bf16_to_fp32(u_row[b * QK_K + k]);
            quantize_block_q5_K_from_fp32(row_fp32, &out_gpu_up_slice[r * BLOCKS_PER_COL + b]);
        }
    }

    // 2. Quantize CPU slice (remaining 11,264 neurons):
    //    - W_gate_cpu goes to VRAM
    //    - W_up_row[j] and Transposed W_down_col[j] go into NeuronPacket_Q5K[j] in DDR5!
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < D_FFN_CPU_SLICE; ++j) {
        const int global_j = D_FFN_GPU_SLICE + j; // [6144 .. 17407]
        float buf_fp32[QK_K];

        const uint16_t* g_row = bf16_gate + (size_t)global_j * D_MODEL;
        const uint16_t* u_row = bf16_up   + (size_t)global_j * D_MODEL;

        for (int b = 0; b < BLOCKS_PER_COL; ++b) {
            // A. W_gate_cpu row -> VRAM
            for (int k = 0; k < QK_K; ++k) buf_fp32[k] = bf16_to_fp32(g_row[b * QK_K + k]);
            quantize_block_q5_K_from_fp32(buf_fp32, &out_gpu_gate_cpu[j * BLOCKS_PER_COL + b]);

            // B. W_up_row[j] -> CPU NeuronPacket_Q5K
            for (int k = 0; k < QK_K; ++k) buf_fp32[k] = bf16_to_fp32(u_row[b * QK_K + k]);
            quantize_block_q5_K_from_fp32(buf_fp32, &out_cpu_packets[j].w_up_row[b]);

            // C. Transpose Column `global_j` directly from lossless BF16 `down_proj` [5120, 17408]!
            //    Row `r = b * 256 + k`, Col `global_j` -> element is `bf16_down[r * 17408 + global_j]`!
            for (int k = 0; k < QK_K; ++k) {
                int row_idx = b * QK_K + k;
                buf_fp32[k] = bf16_to_fp32(bf16_down[(size_t)row_idx * D_FFN + global_j]);
            }
            quantize_block_q5_K_from_fp32(buf_fp32, &out_cpu_packets[j].w_down_col[b]);
        }
    }
}

} // namespace qwen38