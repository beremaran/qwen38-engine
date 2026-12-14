#pragma once

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "qwen38_common.hpp"

namespace qwen38 {

// Per-channel activation squared-sum importance matrix (imatrix) for weighted quantization.
// Stored in permuted FFN neuron order (matching repack_full_model.cpp's deterministic norm sort).
struct ImatrixData {
  static constexpr uint32_t kMagic = 0x5138494Du;  // "Q8IM"
  static constexpr uint32_t kVersion = 1;

  uint64_t n_tokens = 0;
  std::vector<double> in_norm;     // [N_LAYERS * D_MODEL]
  std::vector<double> attn_out;    // [N_LAYERS * DELTANET_Z_DIM] (6144 == ATTN_Q_DIM)
  std::vector<double> post_norm;   // [N_LAYERS * D_MODEL]
  std::vector<double> mlp_mid;     // [N_LAYERS * D_FFN]
  std::vector<double> final_norm;  // [D_MODEL]

  void allocate() {
    n_tokens = 0;
    in_norm.assign((size_t)N_LAYERS * D_MODEL, 0.0);
    attn_out.assign((size_t)N_LAYERS * DELTANET_Z_DIM, 0.0);
    post_norm.assign((size_t)N_LAYERS * D_MODEL, 0.0);
    mlp_mid.assign((size_t)N_LAYERS * D_FFN, 0.0);
    final_norm.assign(D_MODEL, 0.0);
  }

  void save(const std::string& path) const {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot open imatrix for write: " + path);
    const uint32_t hdr[3] = {kMagic, kVersion, static_cast<uint32_t>(N_LAYERS)};
    if (std::fwrite(hdr, sizeof(uint32_t), 3, f) != 3 || std::fwrite(&n_tokens, sizeof(uint64_t), 1, f) != 1 ||
        std::fwrite(in_norm.data(), sizeof(double), in_norm.size(), f) != in_norm.size() ||
        std::fwrite(attn_out.data(), sizeof(double), attn_out.size(), f) != attn_out.size() ||
        std::fwrite(post_norm.data(), sizeof(double), post_norm.size(), f) != post_norm.size() ||
        std::fwrite(mlp_mid.data(), sizeof(double), mlp_mid.size(), f) != mlp_mid.size() ||
        std::fwrite(final_norm.data(), sizeof(double), final_norm.size(), f) != final_norm.size()) {
      std::fclose(f);
      throw std::runtime_error("short write on imatrix: " + path);
    }
    std::fclose(f);
  }

  static ImatrixData load(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open imatrix: " + path);
    uint32_t hdr[3] = {};
    ImatrixData d;
    d.allocate();
    if (std::fread(hdr, sizeof(uint32_t), 3, f) != 3 || hdr[0] != kMagic || hdr[1] != kVersion || hdr[2] != N_LAYERS ||
        std::fread(&d.n_tokens, sizeof(uint64_t), 1, f) != 1 ||
        std::fread(d.in_norm.data(), sizeof(double), d.in_norm.size(), f) != d.in_norm.size() ||
        std::fread(d.attn_out.data(), sizeof(double), d.attn_out.size(), f) != d.attn_out.size() ||
        std::fread(d.post_norm.data(), sizeof(double), d.post_norm.size(), f) != d.post_norm.size() ||
        std::fread(d.mlp_mid.data(), sizeof(double), d.mlp_mid.size(), f) != d.mlp_mid.size() ||
        std::fread(d.final_norm.data(), sizeof(double), d.final_norm.size(), f) != d.final_norm.size()) {
      std::fclose(f);
      throw std::runtime_error("corrupt or incompatible imatrix: " + path);
    }
    std::fclose(f);
    return d;
  }

  // Returns per-channel mean squared activation as float vector for a given slice.
  std::vector<float> mean_sq(const double* src, int count) const {
    std::vector<float> out(count);
    const double inv = n_tokens > 0 ? 1.0 / static_cast<double>(n_tokens) : 1.0;
    for (int i = 0; i < count; ++i) out[i] = static_cast<float>(src[i] * inv);
    return out;
  }
};

// Device-side accumulator buffers for one pipeline stage's layers [layer_lo, layer_hi).
struct ImatrixDevice {
  double* in_norm = nullptr;              // [(layer_hi - layer_lo) * D_MODEL]
  double* attn_out = nullptr;             // [(layer_hi - layer_lo) * DELTANET_Z_DIM]
  double* post_norm = nullptr;            // [(layer_hi - layer_lo) * D_MODEL]
  double* mlp_mid = nullptr;              // [(layer_hi - layer_lo) * D_FFN]
  double* final_norm = nullptr;           // [D_MODEL], only on final stage
  const float* d_final_norm_w = nullptr;  // final norm weight (raw w, kernel adds 1.0f)
  int layer_lo = 0;
};

}  // namespace qwen38
