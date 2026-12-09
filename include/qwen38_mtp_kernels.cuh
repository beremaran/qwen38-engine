#pragma once
#include "qwen38_attn_kernels.cuh"

// MTP (native multi-token-prediction draft head) kernels. mtp.layers.0 is
// dimensionally identical to a main-model full-attention layer, so its attention
// reuses GPUFullAttnWeights and the KV cache module. Shared by the engine
// (src/gpu/mtp_head.cu) and the standalone numeric checker (tools/check_mtp_head.cu).

namespace qwen38 {

// Dense FFN mid-layer (SiLU(gate) * up) over the full D_FFN=17408 neurons:
// mtp.layers.0.mlp has no hot/cold GPU/CPU split (it only ever runs on a
// handful of draft tokens per step), so every neuron is evaluated densely.
// Same per-neuron warp-dot pattern as cuda_gpu_hot4096_mid_kernel in
// gate_and_ffn_gpu.cu, generalized from D_FFN_GPU_SLICE=4096 to D_FFN=17408.
static __global__ void cuda_mtp_dense_ffn_mid_kernel(const block_q4_K* __restrict__ w_gate, const block_q4_K* __restrict__ w_up,
                                                     const block_q8_K* __restrict__ d_x_q8, float* __restrict__ d_mid) {
  const int idx = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
  const int lane_id = threadIdx.x % 32;
  if (idx < D_FFN) {
    float g = cuda_warp_dot_qw<BLOCKS_PER_COL>(w_gate + (size_t)idx * BLOCKS_PER_COL, d_x_q8, lane_id);
    float u = cuda_warp_dot_qw<BLOCKS_PER_COL>(w_up + (size_t)idx * BLOCKS_PER_COL, d_x_q8, lane_id);
    if (lane_id == 0) {
      d_mid[idx] = (g / (1.0f + expf(-g))) * u;
    }
  }
}

// Defined in src/gpu/mtp_head.cu; declared here so the driver can call it
// without needing mtp_head.cu's includes. See that file's header comment for
// the KV contract: the draft's K/V go to KvCache layer FULL_ATTN_LAYERS at `pos`.
void launch_mtp_draft_step(cudaStream_t stream, const MTPHeadWeights* w_mtp, const float* d_hidden_in, const float* d_embed_in,
                           float* d_concat_buf, block_q8_K* d_concat_q8, block_q8_K* d_scratch_q8_5120, float* d_cur, float* d_cur_norm,
                           block_q8_K* d_cur_q8, float* d_qz_buf, float* d_kv_buf, float* d_attn_out, block_q8_K* d_attn_q8,
                           float* d_mid_buf, block_q8_K* d_mid_q8, KvCache& kv, int pos, float* d_mtp_hidden_out,
                           int mtp_kv_layer = FULL_ATTN_LAYERS);

// Batched MTP draft step for S (1..N_SPEC_DRAFT) sessions simultaneously, reading MTP weights ONCE!
void launch_mtp_draft_batch(cudaStream_t stream, const MTPHeadWeights* w_mtp, int n_sessions, SlotPtrs<float> hidden_in,
                            SlotPtrs<float> embed_in, SlotPtrs<float> concat_buf, SlotPtrs<block_q8_K> concat_q8,
                            SlotPtrs<block_q8_K> scratch_q8_5120, const SpecBuffers& sb, KvCache* const kvs[], const int pos[],
                            SlotPtrs<float> hidden_out, int mtp_kv_layer);

}  // namespace qwen38
