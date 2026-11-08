// Standalone numeric check for the Full Attention kernels.
// Feeds deterministic inputs into cuda_attn_process_q_k_kernel and
// cuda_attn_decode_kernel and compares against a plain CPU implementation of
// the same HF Qwen3Next math. Verifies: QK norms (1+w), partial RoPE pairing,
// per-position KV cache writes, GQA mapping, causal softmax, sigmoid gate.

#include "../include/qwen38_attn_kernels.cuh"
#include <cstdio>
#include <cmath>
#include <vector>

using namespace qwen38; // needed by the file-scope CPU helpers below

#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "\n[FATAL CUDA ERROR] %s:%d -> %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

static float rnd(int i) {
    return std::sin((float)(i + 1) * 12.9898f) * 43758.5453f - (int)(std::sin((float)(i + 1) * 12.9898f) * 43758.5453f) - 0.5f;
}

template <int N>
static void rotary(int pos, const float* in, float* out) {
    // norm = identity here; caller passes (normed) values. Pure HF rotate-half
    // on the first ROPE_DIM dims: pair (i, i+32) with freq theta^(-2i/64).
    float work[N];
    for (int d = 0; d < N; ++d) work[d] = in[d];
    for (int d = 0; d < ROPE_DIM; ++d) {
        int half_d = d % 32;
        float freq = 1.0f / std::pow(ROPE_THETA, (float)(2 * half_d) / (float)ROPE_DIM);
        float angle = (float)pos * freq;
        float c = std::cos(angle), s = std::sin(angle);
        if (d < 32)      out[d]      = work[d]      * c - work[d + 32] * s;
        else             out[d]      = work[d]      * c + work[d - 32] * s;
    }
    for (int d = ROPE_DIM; d < N; ++d) out[d] = work[d];
}

template <int N>
static void qk_norm_rope(int pos, const float* raw, const float* norm_w, float* out) {
    float sq = 0.0f;
    for (int d = 0; d < N; ++d) sq += raw[d] * raw[d];
    float rms = 1.0f / std::sqrt(sq / (float)N + RMS_NORM_EPS);
    float normed[N];
    for (int d = 0; d < N; ++d) normed[d] = raw[d] * rms * (1.0f + norm_w[d]);
    rotary<N>(pos, normed, out);
}

int main() {
    using namespace qwen38;
    printf("=== Full Attention kernel numeric check (num_pos = 4) ===\n");

    const int NPOS = 4;
    std::vector<float> h_qz(ATTN_QZ_DIM), h_qn(ATTN_HEAD_DIM), h_kn(ATTN_HEAD_DIM);
    std::vector<std::vector<float>> h_kraw(NPOS, std::vector<float>(ATTN_KV_DIM));
    std::vector<std::vector<float>> h_vraw(NPOS, std::vector<float>(ATTN_KV_DIM));

    for (int i = 0; i < ATTN_QZ_DIM; ++i) h_qz[i] = rnd(i);                    // interleaved q|gate
    for (int d = 0; d < ATTN_HEAD_DIM; ++d) { h_qn[d] = rnd(d + 777) * 0.4f;
                                              h_kn[d] = rnd(d + 555) * 0.4f; }
    for (int t = 0; t < NPOS; ++t)
        for (int i = 0; i < ATTN_KV_DIM; ++i) {
            h_kraw[t][i] = rnd(i + 10000 * t + 1);
            h_vraw[t][i] = rnd(i + 10000 * t + 2) * 2.0f;
        }

    // ---- CPU reference (HF math, verbatim) ----
    std::vector<std::vector<float>> ref_k(NPOS, std::vector<float>(ATTN_KV_DIM));   // cached K per pos
    std::vector<float> ref_out(ATTN_Q_DIM, 0.0f);
    for (int t = 0; t < NPOS; ++t)
        for (int kvh = 0; kvh < ATTN_KV_HEADS; ++kvh)
            qk_norm_rope<ATTN_HEAD_DIM>(t, &h_kraw[t][kvh * ATTN_HEAD_DIM], h_kn.data(), &ref_k[t][kvh * ATTN_HEAD_DIM]);
    for (int h = 0; h < ATTN_Q_HEADS; ++h) {
        const int kvh = h / (ATTN_Q_HEADS / ATTN_KV_HEADS);
        float q_final[ATTN_HEAD_DIM], s[64];
        qk_norm_rope<ATTN_HEAD_DIM>(NPOS - 1, &h_qz[h * 512], h_qn.data(), q_final); // decode at last pos
        if (NPOS > 64) { fprintf(stderr, "NPOS grows? fix CPU s[]\n"); return 1; }
        for (int t = 0; t < NPOS; ++t) {
            float dot = 0.0f;
            for (int d = 0; d < ATTN_HEAD_DIM; ++d) dot += q_final[d] * ref_k[t][kvh * ATTN_HEAD_DIM + d];
            s[t] = dot * 0.0625f;
        }
        float m = -INFINITY;
        for (int t = 0; t < NPOS; ++t) m = std::fmax(m, s[t]);
        float L = 0.0f;
        for (int t = 0; t < NPOS; ++t) L += std::exp(s[t] - m);
        for (int d = 0; d < ATTN_HEAD_DIM; ++d) {
            float acc = 0.0f;
            for (int t = 0; t < NPOS; ++t) acc += std::exp(s[t] - m) / L * h_vraw[t][kvh * ATTN_HEAD_DIM + d];
            float z_raw = h_qz[h * 512 + ATTN_HEAD_DIM + d];
            float gate  = 1.0f / (1.0f + std::exp(-z_raw));
            ref_out[h * ATTN_HEAD_DIM + d] = acc * gate;
        }
    }

    // ---- GPU run ----
    float *d_qz, *d_kraw, *d_vraw, *d_qn, *d_kn, *d_kv, *d_out;
    CUDA_CHECK(cudaMalloc(&d_qz,   ATTN_QZ_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kraw, ATTN_KV_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vraw, ATTN_KV_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qn,   ATTN_HEAD_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kn,   ATTN_HEAD_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kv,   (size_t)NPOS * 2 * ATTN_KV_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out,  ATTN_Q_DIM * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_qn, h_qn.data(), ATTN_HEAD_DIM * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kn, h_kn.data(), ATTN_HEAD_DIM * sizeof(float), cudaMemcpyHostToDevice));

    // Mirror the real decode flow: earlier tokens only build the KV cache (their
    // q buffers were throwaway); the final token's fresh qz is processed once
    // at its own position and feeds the decode kernel below.
    for (int t = 0; t < NPOS; ++t) {
        CUDA_CHECK(cudaMemcpy(d_qz, h_qz.data(), ATTN_QZ_DIM * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kraw, h_kraw[t].data(), ATTN_KV_DIM * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vraw, h_vraw[t].data(), ATTN_KV_DIM * sizeof(float), cudaMemcpyHostToDevice));
        float* k_slot = d_kv + (size_t)t * (2 * ATTN_KV_DIM);
        float* v_slot = k_slot + ATTN_KV_DIM;
        cuda_attn_process_q_k_kernel<<<24, 256>>>(d_qz, d_kraw, d_vraw, d_qn, d_kn, k_slot, v_slot, t);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    cuda_attn_decode_kernel<<<24, 256>>>(d_qz, d_kv, d_out, NPOS);
    CUDA_CHECK(cudaDeviceSynchronize());

    // ---- Compare ----
    std::vector<float> gpu_kv((size_t)NPOS * 2 * ATTN_KV_DIM), gpu_out(ATTN_Q_DIM);
    CUDA_CHECK(cudaMemcpy(gpu_kv.data(),  d_kv,  gpu_kv.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_out.data(), d_out, ATTN_Q_DIM * sizeof(float), cudaMemcpyDeviceToHost));

    int worst_head = -1, worst_dim = -1;
    double worst = 0.0, total = 0.0;
    for (int h = 0; h < ATTN_Q_HEADS; ++h)
        for (int d = 0; d < ATTN_HEAD_DIM; ++d) {
            int i = h * ATTN_HEAD_DIM + d;
            double diff = std::fabs((double)gpu_out[i] - ref_out[i]);
            total += diff;
            if (diff > worst) { worst = diff; worst_head = h; worst_dim = d; }
        }
    printf("[output] max abs diff = %.3e (head %d dim %d), mean abs diff = %.3e\n",
           worst, worst_head, worst_dim, total / ATTN_Q_DIM);

    double kv_worst = 0.0;
    for (int t = 0; t < NPOS; ++t)
        for (int i = 0; i < ATTN_KV_DIM; ++i) {
            double dk = std::fabs((double)gpu_kv[(size_t)t * 2 * ATTN_KV_DIM + i] - ref_k[t][i]);
            double dv = std::fabs((double)gpu_kv[(size_t)t * 2 * ATTN_KV_DIM + ATTN_KV_DIM + i] - h_vraw[t][i]);
            kv_worst = std::max(kv_worst, std::max(dk, dv));
        }
    printf("[cache ] max abs diff K (norm+rope) / V (raw) = %.3e\n", kv_worst);

    bool ok = worst < 2e-3 && kv_worst < 2e-3;
    printf("%s (tolerance 2e-3: host vs device transcendental ULPs)\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
