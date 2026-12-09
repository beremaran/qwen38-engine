#include "../../include/qwen38_mtp_kernels.cuh"
#include "src/kv/kv_cache.hpp"

namespace qwen38 {

void launch_mtp_draft_step(cudaStream_t stream, const MTPHeadWeights* w_mtp, const float* d_hidden_in, const float* d_embed_in,
                           float* d_concat_buf, block_q8_K* d_concat_q8, block_q8_K* d_scratch_q8_5120, float* d_cur, float* d_cur_norm,
                           block_q8_K* d_cur_q8, float* d_qz_buf, float* d_kv_buf, float* d_attn_out, block_q8_K* d_attn_q8,
                           float* d_mid_buf, block_q8_K* d_mid_q8, KvCache& kv, int pos, float* d_mtp_hidden_out, int mtp_kv_layer) {
  // CRITICAL FIX: HF Qwen3_5 / Qwen3Next MTP concatenates [pre_fc_norm_embedding(inputs_embeds), pre_fc_norm_hidden(hidden_states)]!
  // First 5120 floats = normed embedding, Second 5120 floats = normed hidden state!
  cuda_rmsnorm_and_quant_q8K_kernel<<<1, 256, 0, stream>>>(d_embed_in, w_mtp->pre_fc_norm_embedding, d_concat_buf, d_scratch_q8_5120);
  cuda_rmsnorm_and_quant_q8K_kernel<<<1, 256, 0, stream>>>(d_hidden_in, w_mtp->pre_fc_norm_hidden, d_concat_buf + D_MODEL,
                                                           d_scratch_q8_5120);
  cuda_quantize_vec_to_q8K_kernel<<<BLOCKS_MTP_FC_IN, 32, 0, stream>>>(d_concat_buf, d_concat_q8);
  cuda_matvec_qw_kernel<BLOCKS_MTP_FC_IN><<<640, 256, 0, stream>>>(w_mtp->fc_weight, d_concat_q8, d_cur, D_MODEL, false);

  // 2. mtp.layers.0 self-attention (uses standard Qwen3_5 (1+w) QK-norm + RoPE)
  cuda_rmsnorm_and_quant_q8K_kernel<<<1, 256, 0, stream>>>(d_cur, w_mtp->attn.input_layernorm, d_cur_norm, d_cur_q8);
  cuda_matvec_qw_kernel<BLOCKS_PER_COL><<<1536, 256, 0, stream>>>(w_mtp->attn.q_proj, d_cur_q8, d_qz_buf, ATTN_QZ_DIM, false);
  cuda_matvec_qw_kernel<BLOCKS_PER_COL><<<128, 256, 0, stream>>>(w_mtp->attn.k_proj, d_cur_q8, d_kv_buf, ATTN_KV_DIM, false);
  cuda_matvec_qw_kernel<BLOCKS_PER_COL><<<128, 256, 0, stream>>>(w_mtp->attn.v_proj, d_cur_q8, d_kv_buf + ATTN_KV_DIM, ATTN_KV_DIM, false);
  cuda_attn_process_q_k_kernel<<<24, 256, 0, stream>>>(d_qz_buf, d_kv_buf, d_kv_buf + ATTN_KV_DIM, w_mtp->attn.q_norm, w_mtp->attn.k_norm,
                                                       kv.ring_layer(mtp_kv_layer), kv.ring_size(), pos, 0, 0, true);
  float* qz[1] = {d_qz_buf};
  float* out[1] = {d_attn_out};
  kv.attend(stream, mtp_kv_layer, 1, &pos, qz, out);
  cuda_quantize_vec_to_q8K_kernel<<<BLOCKS_ATTN_OUT, 32, 0, stream>>>(d_attn_out, d_attn_q8);
  cuda_matvec_qw_kernel<BLOCKS_ATTN_OUT><<<640, 256, 0, stream>>>(w_mtp->attn.o_proj, d_attn_q8, d_cur, D_MODEL, true);

  // 3. mtp.layers.0 dense FFN
  cuda_rmsnorm_and_quant_q8K_kernel<<<1, 256, 0, stream>>>(d_cur, w_mtp->attn.post_attn_layernorm, d_cur_norm, d_cur_q8);
  cuda_mtp_dense_ffn_mid_kernel<<<2176, 256, 0, stream>>>(w_mtp->ffn.gate_proj, w_mtp->ffn.up_proj, d_cur_q8, d_mid_buf);
  cuda_quantize_vec_to_q8K_kernel<<<D_FFN / QK_K, 32, 0, stream>>>(d_mid_buf, d_mid_q8);
  cuda_matvec_qw_kernel<D_FFN / QK_K><<<640, 256, 0, stream>>>(w_mtp->ffn.down_proj, d_mid_q8, d_cur, D_MODEL, true);

  cudaMemcpyAsync(d_mtp_hidden_out, d_cur, D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, stream);
}

void launch_mtp_draft_batch(cudaStream_t stream, const MTPHeadWeights* w_mtp, int n_sessions, SlotPtrs<float> hidden_in,
                            SlotPtrs<float> embed_in, SlotPtrs<float> concat_buf, SlotPtrs<block_q8_K> concat_q8,
                            SlotPtrs<block_q8_K> scratch_q8_5120, const SpecBuffers& sb, KvCache* const kvs[], const int pos[],
                            SlotPtrs<float> hidden_out, int mtp_kv_layer) {
  // 1. Concat [pre_fc_norm_embedding(embed), pre_fc_norm_hidden(hidden)] -> Q8_K -> fc_weight (batched!)
  SlotPtrs<float> concat_hi = concat_buf;
  for (int i = 0; i < N_SPEC_DRAFT; ++i) concat_hi.p[i] += D_MODEL;
  cuda_rmsnorm_and_quant_q8K_batch_kernel<<<N_SPEC_DRAFT, 256, 0, stream>>>(embed_in, w_mtp->pre_fc_norm_embedding, concat_buf,
                                                                            scratch_q8_5120);
  cuda_rmsnorm_and_quant_q8K_batch_kernel<<<N_SPEC_DRAFT, 256, 0, stream>>>(hidden_in, w_mtp->pre_fc_norm_hidden, concat_hi,
                                                                            scratch_q8_5120);
  cuda_quantize_vec_to_q8K_batch_kernel<<<dim3(BLOCKS_MTP_FC_IN, N_SPEC_DRAFT), 32, 0, stream>>>(concat_buf, concat_q8);
  launch_matvec_qw_batch<BLOCKS_MTP_FC_IN>(stream, w_mtp->fc_weight, concat_q8, sb.x, D_MODEL, false);

  // 2. mtp.layers.0 self-attention (batched Q/K/V + per-session KV attend + batched O)
  cuda_rmsnorm_and_quant_q8K_batch_kernel<<<N_SPEC_DRAFT, 256, 0, stream>>>(sb.x, w_mtp->attn.input_layernorm, SlotPtrs<float>{}, sb.x_q8);
  SlotPtrs<float> v = sb.z;
  for (int i = 0; i < N_SPEC_DRAFT; ++i) v.p[i] += ATTN_KV_DIM;
  launch_matvec_qw_batch<BLOCKS_PER_COL>(stream, w_mtp->attn.q_proj, sb.x_q8, sb.qkv, ATTN_QZ_DIM, false);
  launch_matvec_qw_batch<BLOCKS_PER_COL>(stream, w_mtp->attn.k_proj, sb.x_q8, sb.z, ATTN_KV_DIM, false);
  launch_matvec_qw_batch<BLOCKS_PER_COL>(stream, w_mtp->attn.v_proj, sb.x_q8, v, ATTN_KV_DIM, false);
  for (int i = 0; i < n_sessions; ++i) {
    KvCache& kv = *kvs[i];
    cuda_attn_process_q_k_kernel<<<24, 256, 0, stream>>>(sb.qkv[i], sb.z[i], v[i], w_mtp->attn.q_norm, w_mtp->attn.k_norm,
                                                         kv.ring_layer(mtp_kv_layer), kv.ring_size(), pos[i], 0, 0, true);
    float* qz[1] = {sb.qkv[i]};
    float* out[1] = {sb.attn_out[i]};
    kv.attend(stream, mtp_kv_layer, 1, &pos[i], qz, out);
  }
  cuda_quantize_vec_to_q8K_batch_kernel<<<dim3(BLOCKS_ATTN_OUT, N_SPEC_DRAFT), 32, 0, stream>>>(sb.attn_out, sb.attn_q8);
  launch_matvec_qw_batch<BLOCKS_ATTN_OUT>(stream, w_mtp->attn.o_proj, sb.attn_q8, sb.x, D_MODEL, true);

  // 3. mtp.layers.0 dense FFN (batched gate+up + batched down)
  cuda_rmsnorm_and_quant_q8K_batch_kernel<<<N_SPEC_DRAFT, 256, 0, stream>>>(sb.x, w_mtp->attn.post_attn_layernorm, SlotPtrs<float>{},
                                                                            sb.x_q8);
  launch_ffn_gpu_full_batch_kernel(stream, w_mtp->ffn.gate_proj, w_mtp->ffn.up_proj, sb.x_q8, sb.mid);
  cuda_quantize_vec_to_q8K_batch_kernel<<<dim3(BLOCKS_FULL_FFN, N_SPEC_DRAFT), 32, 0, stream>>>(sb.mid, sb.mid_q8);
  launch_matvec_qw_batch<BLOCKS_FULL_FFN>(stream, w_mtp->ffn.down_proj, sb.mid_q8, sb.x, D_MODEL, true);

  for (int i = 0; i < n_sessions; ++i) {
    cudaMemcpyAsync(hidden_out[i], sb.x[i], D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, stream);
  }
}

}  // namespace qwen38