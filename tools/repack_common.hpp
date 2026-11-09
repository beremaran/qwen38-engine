#pragma once
#include <fcntl.h>
#include <omp.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../include/qwen38_common.hpp"

// Shared by every offline repacker tool: quantizes lossless BF16 safetensors
// weights into the engine's Q4_K/Q5_K weight formats and mmaps the safetensors shards.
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
    mins[j] = -min_val;
    max_scale = std::max(max_scale, scales[j]);
    max_min = std::max(max_min, mins[j]);
  }
  float inv_scale = max_scale > 0.f ? 63.f / max_scale : 0.f;
  float inv_min = max_min > 0.f ? 63.f / max_min : 0.f;
  uint8_t q_scales[8], q_mins[8];
  for (int j = 0; j < 8; ++j) {
    q_scales[j] = (uint8_t)std::min(63, (int)std::round(scales[j] * inv_scale));
    q_mins[j] = (uint8_t)std::min(63, (int)std::round(mins[j] * inv_min));
  }
  y->d = fp32_to_fp16(max_scale / 63.f);
  y->dmin = fp32_to_fp16(max_min / 63.f);
  for (int j = 0; j < 4; ++j) {
    y->scales[j] = (q_scales[j] & 63) | ((q_scales[j + 4] >> 4) << 6);
    y->scales[j + 4] = (q_mins[j] & 63) | ((q_mins[j + 4] >> 4) << 6);
    y->scales[j + 8] = (q_scales[j + 4] & 0x0F) | ((q_mins[j + 4] & 0x0F) << 4);
  }
  const float d_real = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(y->d)));
  const float min_real = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(y->dmin)));
  for (int j = 0; j < 8; ++j) {
    const float d_sub = d_real * q_scales[j];
    const float m_sub = min_real * q_mins[j];
    const float id = d_sub > 0.f ? 1.f / d_sub : 0.f;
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
      if (l1 > 15) {
        y->qh[j] |= m1;
        l1 -= 16;
      }
      if (l2 > 15) {
        y->qh[j] |= m2;
        l2 -= 16;
      }
      ql[j] = (uint8_t)(l1 | (l2 << 4));
    }
    ql += 32;
    m1 <<= 2;
    m2 <<= 2;
  }
}

// Inverse of quantize_block_q5_K / quantize_block_q4_K. Only the repack self-checks need this;
// the hot consumption path (AVX-512/CUDA warp dot products) never
// dequantizes, it dots the packed blocks directly against Q8_K activations.
inline void dequantize_block_q5_K(const block_q5_K* __restrict__ b, float* __restrict__ y) {
  const float d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(b->d)));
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
      y[j + l] = d1 * ((ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0)) - min1;
      y[j + l + 32] = d2 * ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - min2;
    }
    ql += 32;
    is += 2;
    u1 <<= 2;
    u2 <<= 2;
  }
}

// Fits x[i] ~ scale * L[i] - min_out with L in [0, nmax], min_out >= 0, minimizing the
// weighted squared error over a sweep of candidate scales (llama.cpp make_qkx2_quants).
// Returns scale.
inline float fit_scale_min(int n, int nmax, const float* x, const float* w, uint8_t* L, float* min_out) {
  float lo = x[0], hi = x[0], sum_w = 0.f, sum_x = 0.f;
  for (int i = 0; i < n; ++i) {
    lo = std::min(lo, x[i]);
    hi = std::max(hi, x[i]);
    sum_w += w[i];
    sum_x += w[i] * x[i];
  }
  if (lo > 0.f) lo = 0.f;
  if (hi == lo) {
    std::memset(L, 0, n);
    *min_out = -lo;
    return 0.f;
  }
  auto quant = [&](float iscale, float off, int i) { return (uint8_t)std::clamp((int)std::nearbyint(iscale * (x[i] - off)), 0, nmax); };
  float iscale = nmax / (hi - lo), scale = 1.f / iscale, best = 0.f;
  for (int i = 0; i < n; ++i) {
    L[i] = quant(iscale, lo, i);
    const float d = scale * L[i] + lo - x[i];
    best += w[i] * d * d;
  }
  uint8_t aux[QK_K];
  for (int step = 0; step <= 20; ++step) {
    iscale = (-1.f + 0.1f * step + nmax) / (hi - lo);
    float sum_l = 0.f, sum_l2 = 0.f, sum_xl = 0.f;
    for (int i = 0; i < n; ++i) {
      aux[i] = quant(iscale, lo, i);
      sum_l += w[i] * aux[i];
      sum_l2 += w[i] * aux[i] * aux[i];
      sum_xl += w[i] * aux[i] * x[i];
    }
    const float det = sum_w * sum_l2 - sum_l * sum_l;
    if (det <= 0.f) continue;
    float this_scale = (sum_w * sum_xl - sum_x * sum_l) / det;
    float this_min = (sum_l2 * sum_x - sum_l * sum_xl) / det;
    if (this_min > 0.f) {
      this_min = 0.f;
      this_scale = sum_xl / sum_l2;
    }
    float err = 0.f;
    for (int i = 0; i < n; ++i) {
      const float d = this_scale * aux[i] + this_min - x[i];
      err += w[i] * d * d;
    }
    if (err < best) {
      best = err;
      scale = this_scale;
      lo = this_min;
      std::memcpy(L, aux, n);
    }
  }
  *min_out = -lo;
  return scale;
}

inline void quantize_block_q4_K(const float* __restrict__ x, block_q4_K* __restrict__ y) {
  float sum_x2 = 0.f;
  for (int i = 0; i < QK_K; ++i) sum_x2 += x[i] * x[i];
  const float av_x = std::sqrt(sum_x2 / QK_K);
  float scales[8], mins[8], w[32], max_scale = 0.f, max_min = 0.f;
  uint8_t L[QK_K];
  for (int j = 0; j < 8; ++j) {
    for (int i = 0; i < 32; ++i) w[i] = av_x + std::fabs(x[32 * j + i]);
    scales[j] = fit_scale_min(32, 15, x + 32 * j, w, L + 32 * j, &mins[j]);
    max_scale = std::max(max_scale, scales[j]);
    max_min = std::max(max_min, mins[j]);
  }
  const float inv_scale = max_scale > 0.f ? 63.f / max_scale : 0.f;
  const float inv_min = max_min > 0.f ? 63.f / max_min : 0.f;
  uint8_t q_scales[8], q_mins[8];
  for (int j = 0; j < 8; ++j) {
    q_scales[j] = (uint8_t)std::min(63, (int)std::nearbyint(scales[j] * inv_scale));
    q_mins[j] = (uint8_t)std::min(63, (int)std::nearbyint(mins[j] * inv_min));
  }
  y->d = fp32_to_fp16(max_scale / 63.f);
  y->dmin = fp32_to_fp16(max_min / 63.f);
  for (int j = 0; j < 4; ++j) {
    y->scales[j] = (q_scales[j] & 63) | ((q_scales[j + 4] >> 4) << 6);
    y->scales[j + 4] = (q_mins[j] & 63) | ((q_mins[j + 4] >> 4) << 6);
    y->scales[j + 8] = (q_scales[j + 4] & 0x0F) | ((q_mins[j + 4] & 0x0F) << 4);
  }
  // Requantize against the stored (6-bit, fp16) scales and mins.
  const float d_real = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(y->d)));
  const float min_real = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(y->dmin)));
  for (int j = 0; j < 8; ++j) {
    const float d_sub = d_real * q_scales[j];
    const float m_sub = min_real * q_mins[j];
    for (int i = 0; i < 32; ++i)
      L[32 * j + i] = d_sub > 0.f ? (uint8_t)std::clamp((int)std::nearbyint((x[32 * j + i] + m_sub) / d_sub), 0, 15) : 0;
  }
  for (int c = 0; c < QK_K / 64; ++c)
    for (int l = 0; l < 32; ++l) y->qs[32 * c + l] = (uint8_t)(L[64 * c + l] | (L[64 * c + 32 + l] << 4));
}

inline void dequantize_block_q4_K(const block_q4_K* __restrict__ b, float* __restrict__ y) {
  const float d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(b->d)));
  const float min = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(b->dmin)));
  for (int c = 0; c < QK_K / 64; ++c) {
    uint8_t sc1, m1, sc2, m2;
    get_scale_min_k4(2 * c, b->scales, &sc1, &m1);
    get_scale_min_k4(2 * c + 1, b->scales, &sc2, &m2);
    for (int l = 0; l < 32; ++l) {
      y[64 * c + l] = d * sc1 * (b->qs[32 * c + l] & 0x0F) - min * m1;
      y[64 * c + 32 + l] = d * sc2 * (b->qs[32 * c + l] >> 4) - min * m2;
    }
  }
}

inline void quantize_block(const float* x, block_q5_K* y) {
  quantize_block_q5_K(x, y);
}
inline void quantize_block(const float* x, block_q4_K* y) {
  quantize_block_q4_K(x, y);
}
inline void dequantize_block(const block_q5_K* b, float* y) {
  dequantize_block_q5_K(b, y);
}
inline void dequantize_block(const block_q4_K* b, float* y) {
  dequantize_block_q4_K(b, y);
}

// Quantize any row-major BF16 matrix [rows, cols] in parallel.
template <class B>
inline void quantize_matrix_bf16_to_qw(const uint16_t* __restrict__ src_bf16, int rows, int cols, B* __restrict__ dst) {
  const int blocks_per_row = cols / QK_K;
#pragma omp parallel for schedule(static)
  for (int r = 0; r < rows; ++r) {
    float buf[QK_K];
    const uint16_t* row_ptr = src_bf16 + (size_t)r * cols;
    B* out_ptr = dst + (size_t)r * blocks_per_row;
    for (int b = 0; b < blocks_per_row; ++b) {
      for (int k = 0; k < QK_K; ++k) buf[k] = bf16_to_fp32(row_ptr[b * QK_K + k]);
      quantize_block(buf, &out_ptr[b]);
    }
  }
}

// mkdir -p.
inline void make_dirs(const std::string& path) {
  for (size_t i = 1; i <= path.size(); ++i)
    if (i == path.size() || path[i] == '/') mkdir(path.substr(0, i).c_str(), 0755);
}

inline void convert_bf16_to_fp32_array(const uint16_t* src, int count, float* dst) {
  for (int i = 0; i < count; ++i) dst[i] = bf16_to_fp32(src[i]);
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
    size_t off_pos = header_json.find("\"data_offsets\"", pos);
    size_t brk_open = header_json.find('[', off_pos);
    size_t comma = header_json.find(',', brk_open);
    size_t brk_close = header_json.find(']', comma);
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

}  // namespace qwen38
