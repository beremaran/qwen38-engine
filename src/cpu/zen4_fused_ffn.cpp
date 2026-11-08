#include "../../qwen38_common.hpp"
#include "../../include/zen4_kernels.hpp"

// The cold FFN slice's actual numeric work: for each active neuron, dot the
// quantized activation against its gate-up row, scale by the gate value, and
// accumulate its down-projection column into y_l1_out. Pure compute, no
// threading or synchronization; src/cpu/zen4_threadpool.cpp owns that.

namespace qwen38 {

void zen4_compute_cpu_ffn_slice(
    const NeuronPacket_Q5K* __restrict__ packets,
    const block_q8_K* __restrict__ x_q8,
    const float* __restrict__ gate_vals,
    const int* __restrict__ active_list,
    int n_active,
    float* __restrict__ y_l1_out
) {
    for (int i = 0; i < D_MODEL; i += 16) {
        _mm512_store_ps(&y_l1_out[i], _mm512_setzero_ps());
    }

    int idx = 0;
    for (; idx + 1 < n_active; idx += 2) {
        int j0 = active_list[idx + 0];
        int j1 = active_list[idx + 1];
        float m0 = gate_vals[j0] * avx512_vec_dot_q5_K_q8_K_5120_fast(packets[j0].w_up_row, x_q8);
        float m1 = gate_vals[j1] * avx512_vec_dot_q5_K_q8_K_5120_fast(packets[j1].w_up_row, x_q8);
        avx512_vec_mad_2x_q5_K_5120(y_l1_out, packets[j0].w_down_col, m0, packets[j1].w_down_col, m1);
    }
    if (idx < n_active) {
        int j0 = active_list[idx];
        float m0 = gate_vals[j0] * avx512_vec_dot_q5_K_q8_K_5120_fast(packets[j0].w_up_row, x_q8);
        avx512_vec_mad_1x_q5_K_5120(y_l1_out, packets[j0].w_down_col, m0);
    }
}

} // namespace qwen38
