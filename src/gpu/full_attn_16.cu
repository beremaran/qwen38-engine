#include "../../include/qwen38_attn_kernels.cuh"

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

void launch_full_attn_layer_batch3(
    cudaStream_t stream, const GPUFullAttnWeights* w_fa,
    float* d_x0, float* d_x1, float* d_x2,
    float* d_x_norm,
    block_q8_K* d_x0_q8, block_q8_K* d_x1_q8, block_q8_K* d_x2_q8,
    float* d_qz0, float* d_qz1, float* d_qz2,
    float* d_kv0, float* d_kv1, float* d_kv2,
    float* d_kv_layer, const int pos[3],
    float* d_attn_out0, float* d_attn_out1, float* d_attn_out2,
    block_q8_K* d_attn0_q8, block_q8_K* d_attn1_q8, block_q8_K* d_attn2_q8
) {
    cuda_rmsnorm_and_quant_q8K_kernel<<<1, 256, 0, stream>>>(d_x0, w_fa->input_layernorm, d_x_norm, d_x0_q8);
    cuda_rmsnorm_and_quant_q8K_kernel<<<1, 256, 0, stream>>>(d_x1, w_fa->input_layernorm, d_x_norm, d_x1_q8);
    cuda_rmsnorm_and_quant_q8K_kernel<<<1, 256, 0, stream>>>(d_x2, w_fa->input_layernorm, d_x_norm, d_x2_q8);

    // 1 SINGLE VRAM READ of q_proj, k_proj, and v_proj for all 3 tokens!
    cuda_matvec_q5K_batch3_kernel<BLOCKS_PER_COL><<<1536, 256, 0, stream>>>(
        w_fa->q_proj, d_x0_q8, d_x1_q8, d_x2_q8, d_qz0, d_qz1, d_qz2, ATTN_QZ_DIM, false
    );
    cuda_matvec_q5K_batch3_kernel<BLOCKS_PER_COL><<<128, 256, 0, stream>>>(
        w_fa->k_proj, d_x0_q8, d_x1_q8, d_x2_q8, d_kv0, d_kv1, d_kv2, ATTN_KV_DIM, false
    );
    cuda_matvec_q5K_batch3_kernel<BLOCKS_PER_COL><<<128, 256, 0, stream>>>(
        w_fa->v_proj, d_x0_q8, d_x1_q8, d_x2_q8,
        d_kv0 + ATTN_KV_DIM, d_kv1 + ATTN_KV_DIM, d_kv2 + ATTN_KV_DIM, ATTN_KV_DIM, false
    );

    float* qz_arr[3]  = { d_qz0, d_qz1, d_qz2 };
    float* kv_arr[3]  = { d_kv0, d_kv1, d_kv2 };
    float* out_arr[3] = { d_attn_out0, d_attn_out1, d_attn_out2 };

    for (int t = 0; t < 3; ++t) {
        float* k_slot = d_kv_layer + (size_t)pos[t] * (2 * ATTN_KV_DIM);
        float* v_slot = k_slot + ATTN_KV_DIM;
        cuda_attn_process_q_k_kernel<<<24, 256, 0, stream>>>(
            qz_arr[t], kv_arr[t], kv_arr[t] + ATTN_KV_DIM,
            w_fa->q_norm, w_fa->k_norm, k_slot, v_slot, pos[t]
        );
        cuda_attn_decode_kernel<<<24, 256, 0, stream>>>(
            qz_arr[t], d_kv_layer, out_arr[t], pos[t] + 1
        );
    }

    cuda_quantize_vec_to_q8K_kernel<BLOCKS_ATTN_OUT><<<1, 32, 0, stream>>>(d_attn_out0, d_attn0_q8);
    cuda_quantize_vec_to_q8K_kernel<BLOCKS_ATTN_OUT><<<1, 32, 0, stream>>>(d_attn_out1, d_attn1_q8);
    cuda_quantize_vec_to_q8K_kernel<BLOCKS_ATTN_OUT><<<1, 32, 0, stream>>>(d_attn_out2, d_attn2_q8);

    // 1 SINGLE VRAM READ of o_proj for all 3 tokens!
    cuda_matvec_q5K_batch3_kernel<BLOCKS_ATTN_OUT><<<640, 256, 0, stream>>>(
        w_fa->o_proj, d_attn0_q8, d_attn1_q8, d_attn2_q8, d_x0, d_x1, d_x2, D_MODEL, true
    );
}

} // namespace qwen38