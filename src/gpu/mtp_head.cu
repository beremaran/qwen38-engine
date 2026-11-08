#include "../../include/qwen38_mtp_kernels.cuh"

// Native MTP draft head: mtp.fc(concat(norm(hidden), norm(embedding))) ->
// mtp.layers.0 (one full-attention + dense-FFN transformer layer) ->
// mtp_hidden_out. The caller does the final mtp.norm + shared-lm_head
// argmax host-side (same AVX512/OpenMP path the main model's final step
// already uses), and decides, per call, whether this draft's K/V belong in
// the persistent per-sequence MTP cache (only ever true for the first,
// always-real chained call -- see qwen38_mtp_kernels.cuh's header comment
// and the roadmap-completion.tsv entry on MTP chaining) or a throwaway
// scratch slot (the two speculative chained calls, which read the
// persistent cache but must never extend it with unconfirmed state).

namespace qwen38 {

// d_kv_cache_base/kv_num_pos is always the persistent, confirmed-only MTP
// cache: every call reads positions [0, kv_num_pos) from it. Only the first
// (always-real) call in a chain should pass write_pos >= 0 to also append
// its own K/V there; the two speculative chained calls pass write_pos < 0,
// which routes the write to a throwaway scratch slot nobody reads back --
// see the header comment on why chained drafts don't get causal
// self-inclusion (a logged, bounded-impact simplification, not a bug).
void launch_mtp_draft_step(
    cudaStream_t stream,
    const MTPHeadWeights* w_mtp,
    const float* d_hidden_in, const float* d_embed_in,
    float* d_concat_buf, block_q8_K* d_concat_q8, block_q8_K* d_scratch_q8_5120,
    float* d_cur, float* d_cur_norm, block_q8_K* d_cur_q8,
    float* d_qz_buf, float* d_kv_buf,
    float* d_attn_out, block_q8_K* d_attn_q8,
    float* d_mid_buf, block_q8_K* d_mid_q8,
    float* d_kv_cache_base, int kv_num_pos, int write_pos,
    float* d_scratch_kv_slot, int rope_pos,
    float* d_mtp_hidden_out // D_MODEL: cur after the FFN residual, for chaining or final norm
) {
    // 1. concat(norm(hidden), norm(embedding)) -> mtp.fc -> d_cur
    cuda_rmsnorm_and_quant_q8K_kernel<<<1, 256, 0, stream>>>(
        d_hidden_in, w_mtp->pre_fc_norm_hidden, d_concat_buf, d_scratch_q8_5120
    );
    cuda_rmsnorm_and_quant_q8K_kernel<<<1, 256, 0, stream>>>(
        d_embed_in, w_mtp->pre_fc_norm_embedding, d_concat_buf + D_MODEL, d_scratch_q8_5120
    );
    cuda_quantize_vec_to_q8K_kernel<BLOCKS_MTP_FC_IN><<<1, 40, 0, stream>>>(d_concat_buf, d_concat_q8);
    cuda_matvec_q5K_kernel<BLOCKS_MTP_FC_IN><<<640, 256, 0, stream>>>(
        w_mtp->fc_weight, d_concat_q8, d_cur, D_MODEL, false
    );

    // 2. mtp.layers.0 self-attention (plain-multiply q/k norm, see header comment)
    cuda_rmsnorm_and_quant_q8K_kernel<<<1, 256, 0, stream>>>(
        d_cur, w_mtp->attn.input_layernorm, d_cur_norm, d_cur_q8
    );
    cuda_matvec_q5K_kernel<BLOCKS_PER_COL><<<1536, 256, 0, stream>>>(
        w_mtp->attn.q_proj, d_cur_q8, d_qz_buf, ATTN_QZ_DIM, false
    );
    cuda_matvec_q5K_kernel<BLOCKS_PER_COL><<<128, 256, 0, stream>>>(
        w_mtp->attn.k_proj, d_cur_q8, d_kv_buf, ATTN_KV_DIM, false
    );
    cuda_matvec_q5K_kernel<BLOCKS_PER_COL><<<128, 256, 0, stream>>>(
        w_mtp->attn.v_proj, d_cur_q8, d_kv_buf + ATTN_KV_DIM, ATTN_KV_DIM, false
    );
    float* k_write = (write_pos >= 0) ? (d_kv_cache_base + (size_t)write_pos * (2 * ATTN_KV_DIM)) : d_scratch_kv_slot;
    float* v_write = k_write + ATTN_KV_DIM;
    cuda_mtp_attn_process_q_k_kernel<<<24, 256, 0, stream>>>(
        d_qz_buf, d_kv_buf, d_kv_buf + ATTN_KV_DIM,
        w_mtp->attn.q_norm, w_mtp->attn.k_norm, k_write, v_write, rope_pos
    );
    cuda_attn_decode_kernel<<<24, 256, 0, stream>>>(d_qz_buf, d_kv_cache_base, d_attn_out, kv_num_pos);
    cuda_quantize_vec_to_q8K_kernel<BLOCKS_ATTN_OUT><<<1, 32, 0, stream>>>(d_attn_out, d_attn_q8);
    cuda_matvec_q5K_kernel<BLOCKS_ATTN_OUT><<<640, 256, 0, stream>>>(
        w_mtp->attn.o_proj, d_attn_q8, d_cur, D_MODEL, true
    );

    // 3. mtp.layers.0 dense FFN (no hot/cold split, see MTPDenseFFNWeights)
    cuda_rmsnorm_and_quant_q8K_kernel<<<1, 256, 0, stream>>>(
        d_cur, w_mtp->attn.post_attn_layernorm, d_cur_norm, d_cur_q8
    );
    cuda_mtp_dense_ffn_mid_kernel<<<2176, 256, 0, stream>>>(
        w_mtp->ffn.gate_proj, w_mtp->ffn.up_proj, d_cur_q8, d_mid_buf
    );
    cuda_quantize_vec_to_q8K_kernel<D_FFN / QK_K><<<1, D_FFN / QK_K, 0, stream>>>(d_mid_buf, d_mid_q8);
    cuda_matvec_q5K_kernel<D_FFN / QK_K><<<640, 256, 0, stream>>>(
        w_mtp->ffn.down_proj, d_mid_q8, d_cur, D_MODEL, true
    );

    cudaMemcpyAsync(d_mtp_hidden_out, d_cur, D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, stream);
}

} // namespace qwen38
