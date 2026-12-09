#include "../../include/qwen38_attn_kernels.cuh"
#include "src/kv/kv_cache.hpp"

namespace qwen38 {

// b.z holds each slot's fresh K then V (2 * ATTN_KV_DIM floats).
void launch_full_attn_layer_batch(cudaStream_t stream, const GPUFullAttnWeights* w_fa, const SpecBuffers& b, KvCache& kv, int kv_layer,
                                  const int pos[N_SPEC_DRAFT], const block_q8_32* hp_v) {
  cuda_rmsnorm_and_quant_q8K_batch_kernel<<<N_SPEC_DRAFT, 256, 0, stream>>>(b.x, w_fa->input_layernorm, SlotPtrs<float>{}, b.x_q8);

  SlotPtrs<float> v = b.z;
  for (int t = 0; t < N_SPEC_DRAFT; ++t) v.p[t] += ATTN_KV_DIM;
  launch_matvec_qw_batch<BLOCKS_PER_COL>(stream, w_fa->q_proj, b.x_q8, b.qkv, ATTN_QZ_DIM);
  launch_matvec_qw_batch<BLOCKS_PER_COL>(stream, w_fa->k_proj, b.x_q8, b.z, ATTN_KV_DIM);
  if (hp_v)
    launch_matvec_qw_batch<BLOCKS_PER_COL>(stream, hp_v, b.x_q8, v, ATTN_KV_DIM);
  else
    launch_matvec_qw_batch<BLOCKS_PER_COL>(stream, w_fa->v_proj, b.x_q8, v, ATTN_KV_DIM);

  for (int t = 0; t < N_SPEC_DRAFT; ++t) {
    cuda_attn_process_q_k_kernel<<<24, 256, 0, stream>>>(b.qkv[t], b.z[t], v[t], w_fa->q_norm, w_fa->k_norm, kv.ring_layer(kv_layer),
                                                         kv.ring_size(), pos[t], 0, 0, true);
  }
  kv.attend(stream, kv_layer, N_SPEC_DRAFT, pos, b.qkv.p, b.attn_out.p);

  cuda_quantize_vec_to_q8K_batch_kernel<<<dim3(BLOCKS_ATTN_OUT, N_SPEC_DRAFT), 32, 0, stream>>>(b.attn_out, b.attn_q8);
  launch_matvec_qw_batch<BLOCKS_ATTN_OUT>(stream, w_fa->o_proj, b.attn_q8, b.x, D_MODEL, true);
}

void launch_full_attn_layer_multi(cudaStream_t stream, const GPUFullAttnWeights* w_fa, const MultiSpecBuffers& b, KvCache* const kvs[],
                                  int n_sessions, int kv_layer, const int pos[][N_SPEC_DRAFT], const block_q8_32* hp_v) {
  const int n_tok = n_sessions * N_SPEC_DRAFT;
  cuda_rmsnorm_and_quant_q8K_multi_kernel<<<n_tok, 256, 0, stream>>>(b.x, w_fa->input_layernorm, BatchPtrs<float>{}, b.x_q8);

  BatchPtrs<float> v = b.z;
  for (int k = 0; k < n_tok; ++k) v.p[k] += ATTN_KV_DIM;
  launch_matvec_qw_multi<BLOCKS_PER_COL>(stream, w_fa->q_proj, b.x_q8, b.qkv, ATTN_QZ_DIM, n_sessions);
  launch_matvec_qw_multi<BLOCKS_PER_COL>(stream, w_fa->k_proj, b.x_q8, b.z, ATTN_KV_DIM, n_sessions);
  if (hp_v)
    launch_matvec_qw_multi<BLOCKS_PER_COL>(stream, hp_v, b.x_q8, v, ATTN_KV_DIM, n_sessions);
  else
    launch_matvec_qw_multi<BLOCKS_PER_COL>(stream, w_fa->v_proj, b.x_q8, v, ATTN_KV_DIM, n_sessions);

  // Phase 1: launch Q/K/V write + GPU VRAM attention for ALL sessions first so the GPU
  // runs all sessions' 64k VRAM attention while the CPU runs cold sparse attention in parallel!
  KvCache::AttendState states[MAX_CONCURRENT_SESSIONS];
  for (int s = 0; s < n_sessions; ++s) {
    const SpecBuffers sb = b.slice(s);
    KvCache& kv = *kvs[s];
    for (int t = 0; t < N_SPEC_DRAFT; ++t) {
      cuda_attn_process_q_k_kernel<<<24, 256, 0, stream>>>(sb.qkv[t], sb.z[t], sb.z[t] + ATTN_KV_DIM, w_fa->q_norm, w_fa->k_norm,
                                                           kv.ring_layer(kv_layer), kv.ring_size(), pos[s][t], 0, 0, true);
    }
    states[s] = kv.attend_begin_gpu(stream, kv_layer, N_SPEC_DRAFT, pos[s], sb.qkv.p);
  }
  // Phase 2: finish CPU cold attention + merge per session.
  for (int s = 0; s < n_sessions; ++s) {
    const SpecBuffers sb = b.slice(s);
    kvs[s]->attend_finish_cpu_merge(stream, states[s], sb.qkv.p, sb.attn_out.p);
  }

  cuda_quantize_vec_to_q8K_multi_kernel<<<dim3(BLOCKS_ATTN_OUT, n_tok), 32, 0, stream>>>(b.attn_out, b.attn_q8);
  launch_matvec_qw_multi<BLOCKS_ATTN_OUT>(stream, w_fa->o_proj, b.attn_q8, b.x, D_MODEL, n_sessions, true);
}

}  // namespace qwen38
