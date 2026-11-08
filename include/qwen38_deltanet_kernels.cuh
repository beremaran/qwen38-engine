#pragma once
#include "qwen38_arch.cuh"

// Gated DeltaNet conv1d pre-pass for the 48 linear-attention layers.
// Qwen3Next runs a causal depthwise conv1d (kernel size 4) + SiLU on the raw
// in_proj_qkv output, then L2-normalizes the Q and K channels only (not V),
// before the delta-rule recurrence. See
// reference-projects/llama.cpp/src/models/qwen3next.cpp build_layer_attn_linear
// (ggml_ssm_conv -> ggml_silu -> build_gdn_l2_norm on q_conv/k_conv) and
// src/models/models.h's build_gdn_l2_norm (x / sqrt(sum(x^2) + eps), no
// learned weight, not the usual mean-based RMSNorm).
// Shared by the engine (src/gpu/deltanet_48.cu) and the standalone numeric
// checker (tools/check_deltanet_conv.cu). static like the other shared
// non-template kernels in qwen38_arch.cuh: no relocatable device code, so
// each including TU needs its own copy of the host-side launch stub.

namespace qwen38 {

// One block per 128-channel head: blocks 0..15 are the 16 Q heads, 16..31
// the 16 K heads, 32..79 the 48 V heads, since DELTANET_QKV_DIM's Q/K/V
// regions are each a multiple of 128. d_qkv is overwritten in place: each
// channel's own 4-tap FIR only reads its own history slots, so there is no
// cross-thread hazard. History is shifted to the next token's window before
// the kernel returns.
static __global__ void cuda_deltanet_conv_prep_kernel(
    const float* __restrict__ d_conv_weight,
    float* __restrict__ d_qkv,
    float* __restrict__ d_conv_history
) {
    const int c = blockIdx.x * 128 + threadIdx.x;

    const float cur_raw = d_qkv[c];
    float* hist = d_conv_history + (size_t)c * (CONV_KERNEL - 1);
    const float h0 = hist[0], h1 = hist[1], h2 = hist[2];

    const float* w = d_conv_weight + (size_t)c * CONV_KERNEL;
    const float conv_out = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * cur_raw;
    float silu_val = conv_out / (1.0f + expf(-conv_out));

    hist[0] = h1;
    hist[1] = h2;
    hist[2] = cur_raw;

    if (blockIdx.x < 2 * DELTANET_QK_HEADS) { // Q and K regions get L2-normed, V does not
        __shared__ float s_red[4];
        __shared__ float s_inv_norm;
        float sq = warp_reduce_sum(silu_val * silu_val);
        if (threadIdx.x % 32 == 0) s_red[threadIdx.x / 32] = sq;
        __syncthreads();
        if (threadIdx.x == 0) {
            s_inv_norm = rsqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3] + RMS_NORM_EPS);
        }
        __syncthreads();
        silu_val *= s_inv_norm;
    }

    d_qkv[c] = silu_val;
}

} // namespace qwen38
