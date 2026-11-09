#include "../../include/qwen38_attn_kernels.cuh"
#include "src/kv/kv_cache.hpp"

namespace qwen38 {

// b.z holds each slot's fresh K then V (2 * ATTN_KV_DIM floats).
void launch_full_attn_layer_batch(cudaStream_t stream, const GPUFullAttnWeights* w_fa, const SpecBuffers& b, float* d_x_norm, KvCache& kv,
                                  int kv_layer, const int pos[N_SPEC_DRAFT]) {
  for (int t = 0; t < N_SPEC_DRAFT; ++t)
    cuda_rmsnorm_and_quant_q8K_kernel<<<1, 256, 0, stream>>>(b.x[t], w_fa->input_layernorm, d_x_norm, b.x_q8[t]);

  SlotPtrs<float> v = b.z;
  for (int t = 0; t < N_SPEC_DRAFT; ++t) v.p[t] += ATTN_KV_DIM;
  cuda_matvec_q5K_batch_kernel<BLOCKS_PER_COL><<<ATTN_QZ_DIM / 8, 256, 0, stream>>>(w_fa->q_proj, b.x_q8, b.qkv, ATTN_QZ_DIM);
  cuda_matvec_q5K_batch_kernel<BLOCKS_PER_COL><<<ATTN_KV_DIM / 8, 256, 0, stream>>>(w_fa->k_proj, b.x_q8, b.z, ATTN_KV_DIM);
  cuda_matvec_q5K_batch_kernel<BLOCKS_PER_COL><<<ATTN_KV_DIM / 8, 256, 0, stream>>>(w_fa->v_proj, b.x_q8, v, ATTN_KV_DIM);

  for (int t = 0; t < N_SPEC_DRAFT; ++t) {
    cuda_attn_process_q_k_kernel<<<24, 256, 0, stream>>>(b.qkv[t], b.z[t], v[t], w_fa->q_norm, w_fa->k_norm, kv.ring_layer(kv_layer),
                                                         kv.ring_size(), pos[t], 0, 0, true);
  }
  kv.attend(stream, kv_layer, N_SPEC_DRAFT, pos, b.qkv.p, b.attn_out.p);

  for (int t = 0; t < N_SPEC_DRAFT; ++t)
    cuda_quantize_vec_to_q8K_kernel<BLOCKS_ATTN_OUT><<<1, 32, 0, stream>>>(b.attn_out[t], b.attn_q8[t]);
  cuda_matvec_q5K_batch_kernel<BLOCKS_ATTN_OUT><<<D_MODEL / 8, 256, 0, stream>>>(w_fa->o_proj, b.attn_q8, b.x, D_MODEL, true);
}

}  // namespace qwen38
