#include "../../include/qwen38_attn_kernels.cuh"

// Per-layer launch sequence for the 16 full-attention layers (3, 7, 11, ...,
// 63). The kernels themselves (RoPE+norm+cache-write, flash-decode) live in
// include/qwen38_attn_kernels.cuh, shared with tools/check_attn_decode.cu's
// independent numeric check.

namespace qwen38 {

void launch_full_attn_layer(
    cudaStream_t stream,
    const GPUFullAttnWeights* w_fa,
    float* d_x, float* d_x_norm, block_q8_K* d_x_q8,
    float* d_qkv_z_buf, float* d_z_buf,
    float* d_kv_layer,
    int pos,
    float* d_attn_out, block_q8_K* d_attn_q8
) {
    cuda_rmsnorm_and_quant_q8K_kernel<<<1, 256, 0, stream>>>(
        d_x, w_fa->input_layernorm, d_x_norm, d_x_q8
    );
    cuda_matvec_q5K_kernel<BLOCKS_PER_COL><<<1536, 256, 0, stream>>>(
        w_fa->q_proj, d_x_q8, d_qkv_z_buf, ATTN_QZ_DIM, false
    );
    cuda_matvec_q5K_kernel<BLOCKS_PER_COL><<<128, 256, 0, stream>>>(
        w_fa->k_proj, d_x_q8, d_z_buf, ATTN_KV_DIM, false
    );
    cuda_matvec_q5K_kernel<BLOCKS_PER_COL><<<128, 256, 0, stream>>>(
        w_fa->v_proj, d_x_q8, d_z_buf + ATTN_KV_DIM, ATTN_KV_DIM, false
    );

    float* k_slot = d_kv_layer + (size_t)pos * (2 * ATTN_KV_DIM);
    float* v_slot = k_slot + ATTN_KV_DIM;
    cuda_attn_process_q_k_kernel<<<24, 256, 0, stream>>>(
        d_qkv_z_buf, d_z_buf, d_z_buf + ATTN_KV_DIM,
        w_fa->q_norm, w_fa->k_norm, k_slot, v_slot, pos
    );
    cuda_attn_decode_kernel<<<24, 256, 0, stream>>>(
        d_qkv_z_buf, d_kv_layer, d_attn_out, pos + 1
    );

    cuda_quantize_vec_to_q8K_kernel<BLOCKS_ATTN_OUT><<<1, 32, 0, stream>>>(d_attn_out, d_attn_q8);
    cuda_matvec_q5K_kernel<BLOCKS_ATTN_OUT><<<640, 256, 0, stream>>>(
        w_fa->o_proj, d_attn_q8, d_x, D_MODEL, true
    );
}

} // namespace qwen38
