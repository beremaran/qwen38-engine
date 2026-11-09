#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "include/qwen38_attn_kernels.cuh"
#include "src/prefill/gemm_q5k.cuh"
#include "src/prefill/prefill.hpp"
#include "src/prefill/prefill_kernels.cuh"

namespace qwen38 {

#define PF_CUDA_CHECK(call)                                                                                  \
  do {                                                                                                       \
    cudaError_t err = (call);                                                                                \
    if (err != cudaSuccess) {                                                                                \
      fprintf(stderr, "\n[FATAL CUDA ERROR] at %s:%d -> %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
      fflush(stderr);                                                                                        \
      exit(1);                                                                                               \
    }                                                                                                        \
  } while (0)

namespace {

constexpr int kPacketBlocks = sizeof(NeuronPacket_Q5K) / sizeof(block_q5_K);  // 40: up row then down column
constexpr size_t kLayerPacketBytes = (size_t)D_FFN_CPU_SLICE * sizeof(NeuronPacket_Q5K);
constexpr int kAttnChunkPositions = 4096;

template <typename T>
T* device_alloc(size_t count) {
  T* p = nullptr;
  PF_CUDA_CHECK(cudaMalloc(&p, count * sizeof(T)));
  return p;
}

Q5KMatrix standard(const block_q5_K* rows, int k) {
  return {rows, k / QK_K};
}

}  // namespace

struct Prefiller::Buffers {
  int max_batch;
  float* x;      // residual stream [B][D_MODEL]
  float* emb;    // input embeddings [B][D_MODEL], kept for the MTP head
  float* xn_f;   // normed input, fp32 [B][D_MODEL]
  __half* xn_h;  // normed input, fp16 [B][D_MODEL]
  float* qkv;    // DeltaNet qkv [B][10240] / attention qz [B][12288]
  float* z;      // DeltaNet z [B][6144]
  float* k_raw;  // [B][ATTN_KV_DIM]
  float* v_raw;
  __half* attn_h;  // gated attention / DeltaNet output [B][6144]
  __half* mid;     // FFN mid activations [B][D_FFN]
  float* alpha;    // [B][48]
  float* beta;
  __half* concat_h;  // MTP fc input [B][2*D_MODEL]
  float* cur;        // MTP fc output [B][D_MODEL]
  float* hshift;     // hidden states shifted by one position [B][D_MODEL]
  NeuronPacket_Q5K* packets[2];
  cudaStream_t copy_stream;
  cudaEvent_t packets_ready[2];
  cudaEvent_t packets_free[2];
  const NeuronPacket_Q5K* host_registered;

  explicit Buffers(int b) : max_batch(b) {
    const size_t B = b;
    x = device_alloc<float>(B * D_MODEL);
    emb = device_alloc<float>(B * D_MODEL);
    xn_f = device_alloc<float>(B * D_MODEL);
    xn_h = device_alloc<__half>(B * D_MODEL);
    qkv = device_alloc<float>(B * ATTN_QZ_DIM);
    z = device_alloc<float>(B * DELTANET_Z_DIM);
    k_raw = device_alloc<float>(B * ATTN_KV_DIM);
    v_raw = device_alloc<float>(B * ATTN_KV_DIM);
    attn_h = device_alloc<__half>(B * DELTANET_Z_DIM);
    mid = device_alloc<__half>(B * D_FFN);
    alpha = device_alloc<float>(B * DELTANET_V_HEADS);
    beta = device_alloc<float>(B * DELTANET_V_HEADS);
    concat_h = device_alloc<__half>(B * MTP_FC_IN_DIM);
    cur = device_alloc<float>(B * D_MODEL);
    hshift = device_alloc<float>(B * D_MODEL);
    for (int i = 0; i < 2; ++i) {
      packets[i] = device_alloc<NeuronPacket_Q5K>(D_FFN_CPU_SLICE);
      PF_CUDA_CHECK(cudaEventCreateWithFlags(&packets_ready[i], cudaEventDisableTiming));
      PF_CUDA_CHECK(cudaEventCreateWithFlags(&packets_free[i], cudaEventDisableTiming));
    }
    PF_CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking));
    host_registered = nullptr;
  }

  ~Buffers() {
    for (void* p :
         {(void*)x, (void*)emb, (void*)xn_f, (void*)xn_h, (void*)qkv, (void*)z, (void*)k_raw, (void*)v_raw, (void*)attn_h, (void*)mid,
          (void*)alpha, (void*)beta, (void*)concat_h, (void*)cur, (void*)hshift, (void*)packets[0], (void*)packets[1]}) {
      cudaFree(p);
    }
    for (int i = 0; i < 2; ++i) {
      cudaEventDestroy(packets_ready[i]);
      cudaEventDestroy(packets_free[i]);
    }
    cudaStreamDestroy(copy_stream);
    if (host_registered) cudaHostUnregister(const_cast<NeuronPacket_Q5K*>(host_registered));
  }
};

Prefiller::Prefiller(const PrefillModel& model, KvCache& kv, int max_batch)
    : model_(model), kv_(kv), max_batch_(max_batch), attention_(max_batch, kAttnChunkPositions) {
  if (max_batch < 1 || max_batch > kv.ring_size())
    throw std::invalid_argument("prefill batch must be in [1, kv ring size]: " + std::to_string(max_batch));
  b_ = std::make_unique<Buffers>(max_batch);
  PF_CUDA_CHECK(
      cudaHostRegister(const_cast<NeuronPacket_Q5K*>(model.host_packets), (size_t)N_LAYERS * kLayerPacketBytes, cudaHostRegisterDefault));
  b_->host_registered = model.host_packets;
}

Prefiller::~Prefiller() = default;

size_t Prefiller::device_bytes() const {
  const size_t B = max_batch_;
  return B * (D_MODEL * 4 * 3 + D_MODEL * 2 + ATTN_QZ_DIM * 4 + DELTANET_Z_DIM * 4 + ATTN_KV_DIM * 8 + DELTANET_Z_DIM * 2 + D_FFN * 2 +
              DELTANET_V_HEADS * 8 + MTP_FC_IN_DIM * 2 + D_MODEL * 8) +
         2 * kLayerPacketBytes + attention_.device_bytes();
}

void Prefiller::prefetch_packets(int l) {
  if (l >= N_LAYERS) return;
  const int buf = l % 2;
  PF_CUDA_CHECK(cudaStreamWaitEvent(b_->copy_stream, b_->packets_free[buf]));
  PF_CUDA_CHECK(cudaMemcpyAsync(b_->packets[buf], model_.host_packets + (size_t)l * D_FFN_CPU_SLICE, kLayerPacketBytes,
                                cudaMemcpyHostToDevice, b_->copy_stream));
  PF_CUDA_CHECK(cudaEventRecord(b_->packets_ready[buf], b_->copy_stream));
}

void Prefiller::deltanet_layer(cudaStream_t s, int l, int dn_idx, int n) {
  const GPUDeltaNetWeights* w = model_.deltanet[l];
  Buffers& b = *b_;
  cuda_prefill_rmsnorm_kernel<<<n, 256, 0, s>>>(b.x, w->input_layernorm, b.xn_f, b.xn_h, D_MODEL, 0);
  launch_gemm_q5k<GemmEpilogue::StoreF32, false>(s, b.xn_h, D_MODEL, D_MODEL, n, standard(w->in_proj_qkv, D_MODEL), {}, DELTANET_QKV_DIM,
                                                 b.qkv, DELTANET_QKV_DIM);
  launch_gemm_q5k<GemmEpilogue::StoreF32, false>(s, b.xn_h, D_MODEL, D_MODEL, n, standard(w->in_proj_z, D_MODEL), {}, DELTANET_Z_DIM, b.z,
                                                 DELTANET_Z_DIM);
  cuda_prefill_deltanet_gates_kernel<<<dim3(DELTANET_V_HEADS, n), 128, 0, s>>>(b.xn_f, w->in_proj_a, w->in_proj_b, w->A_log, w->dt_bias,
                                                                               b.alpha, b.beta);
  float* state = model_.deltanet_states + (size_t)dn_idx * (DELTANET_V_HEADS * 128 * 128);
  float* hist = model_.deltanet_conv_history + (size_t)dn_idx * (DELTANET_QKV_DIM * (CONV_KERNEL - 1));
  cuda_prefill_deltanet_conv_kernel<<<DELTANET_QKV_DIM / 128, 128, 0, s>>>(w->conv1d_weight, b.qkv, hist, n);
  cuda_prefill_deltanet_recurrent_kernel<<<DELTANET_V_HEADS, 128, 0, s>>>(b.qkv, b.z, b.alpha, b.beta, w->norm_weight, state, b.attn_h, n);
  launch_gemm_q5k<GemmEpilogue::AddF32, false>(s, b.attn_h, DELTANET_Z_DIM, DELTANET_Z_DIM, n, standard(w->out_proj, DELTANET_Z_DIM), {},
                                               D_MODEL, b.x, D_MODEL);
}

void Prefiller::attention_layer(cudaStream_t s, int l, int fa_idx, int n, int p0) {
  const GPUFullAttnWeights* w = model_.fullattn[l];
  Buffers& b = *b_;
  cuda_prefill_rmsnorm_kernel<<<n, 256, 0, s>>>(b.x, w->input_layernorm, nullptr, b.xn_h, D_MODEL, 0);
  launch_gemm_q5k<GemmEpilogue::StoreF32, false>(s, b.xn_h, D_MODEL, D_MODEL, n, standard(w->q_proj, D_MODEL), {}, ATTN_QZ_DIM, b.qkv,
                                                 ATTN_QZ_DIM);
  launch_gemm_q5k<GemmEpilogue::StoreF32, false>(s, b.xn_h, D_MODEL, D_MODEL, n, standard(w->k_proj, D_MODEL), {}, ATTN_KV_DIM, b.k_raw,
                                                 ATTN_KV_DIM);
  launch_gemm_q5k<GemmEpilogue::StoreF32, false>(s, b.xn_h, D_MODEL, D_MODEL, n, standard(w->v_proj, D_MODEL), {}, ATTN_KV_DIM, b.v_raw,
                                                 ATTN_KV_DIM);
  cuda_attn_process_q_k_kernel<<<dim3(24, n), 256, 0, s>>>(b.qkv, b.k_raw, b.v_raw, w->q_norm, w->k_norm, kv_.ring_layer(fa_idx),
                                                           kv_.ring_size(), p0, ATTN_QZ_DIM, ATTN_KV_DIM, true);
  kv_.write_through(s, fa_idx, p0, n);
  attention_.run(s, kv_, fa_idx, b.qkv, n, p0, b.attn_h);
  launch_gemm_q5k<GemmEpilogue::AddF32, false>(s, b.attn_h, ATTN_Q_DIM, ATTN_Q_DIM, n, standard(w->o_proj, ATTN_Q_DIM), {}, D_MODEL, b.x,
                                               D_MODEL);
}

void Prefiller::ffn_layer(cudaStream_t s, int l, int n) {
  const GPUDeltaNetWeights* dn = model_.deltanet[l];
  const GPUFullAttnWeights* fa = model_.fullattn[l];
  const GPUFFNWeights* w = model_.ffn[l];
  Buffers& b = *b_;
  cuda_prefill_rmsnorm_kernel<<<n, 256, 0, s>>>(b.x, dn ? dn->post_attn_layernorm : fa->post_attn_layernorm, nullptr, b.xn_h, D_MODEL, 0);

  // Hot slice: neurons [0, D_FFN_GPU_SLICE) of the mid vector, weights resident in VRAM.
  launch_gemm_q5k<GemmEpilogue::SiluMulF16, false>(s, b.xn_h, D_MODEL, D_MODEL, n, standard(w->w_gate_gpu, D_MODEL),
                                                   standard(w->w_up_gpu, D_MODEL), D_FFN_GPU_SLICE, b.mid, D_FFN);
  // Cold slice: gate rows are resident; up rows and down columns come from the streamed packets.
  const int buf = l % 2;
  PF_CUDA_CHECK(cudaStreamWaitEvent(s, b.packets_ready[buf]));
  const block_q5_K* packet_blocks = reinterpret_cast<const block_q5_K*>(b.packets[buf]);
  launch_gemm_q5k<GemmEpilogue::SiluMulF16, false>(s, b.xn_h, D_MODEL, D_MODEL, n, standard(w->w_gate_cpu, D_MODEL),
                                                   {packet_blocks, kPacketBlocks}, D_FFN_CPU_SLICE, b.mid + D_FFN_GPU_SLICE, D_FFN);
  launch_gemm_q5k<GemmEpilogue::AddF32, false>(s, b.mid, D_FFN, D_FFN_GPU_SLICE, n, standard(w->w_down_gpu, D_FFN_GPU_SLICE), {}, D_MODEL,
                                               b.x, D_MODEL);
  launch_gemm_q5k<GemmEpilogue::AddF32, true>(s, b.mid + D_FFN_GPU_SLICE, D_FFN, D_FFN_CPU_SLICE, n,
                                              {packet_blocks + BLOCKS_PER_COL, kPacketBlocks}, {}, D_MODEL, b.x, D_MODEL);
  PF_CUDA_CHECK(cudaEventRecord(b.packets_free[buf], s));
}

// The MTP head only needs its attention K and V for each prompt position; the draft
// output is never read during prefill, so the head's own attention and FFN are skipped.
void Prefiller::fill_mtp_kv(cudaStream_t s, int n, int p0, const float* d_prev_hidden) {
  Buffers& b = *b_;
  const int first = p0 == 0 ? 1 : 0;  // row i feeds MTP position p0 + i - 1
  const int m = n - first;
  if (m <= 0) return;
  const GPUFullAttnWeights* w = &model_.mtp->attn;

  // Hidden of position p0+i-1 for MTP row j (input row i = first + j): the previous call's
  // last hidden for i = 0, otherwise row i-1 of this batch.
  const int shift = 1 - first;
  if (first == 0) PF_CUDA_CHECK(cudaMemcpyAsync(b.hshift, d_prev_hidden, D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, s));
  if (n > 1)
    PF_CUDA_CHECK(
        cudaMemcpyAsync(b.hshift + (size_t)shift * D_MODEL, b.x, (size_t)(n - 1) * D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, s));
  // concat = [rmsnorm(embedding), rmsnorm(hidden)], matching the decode path's order.
  cuda_prefill_rmsnorm_kernel<<<m, 256, 0, s>>>(b.emb + (size_t)first * D_MODEL, model_.mtp->pre_fc_norm_embedding, nullptr, b.concat_h,
                                                MTP_FC_IN_DIM, 0);
  cuda_prefill_rmsnorm_kernel<<<m, 256, 0, s>>>(b.hshift, model_.mtp->pre_fc_norm_hidden, nullptr, b.concat_h, MTP_FC_IN_DIM, D_MODEL);
  launch_gemm_q5k<GemmEpilogue::StoreF32, false>(s, b.concat_h, MTP_FC_IN_DIM, MTP_FC_IN_DIM, m,
                                                 standard(model_.mtp->fc_weight, MTP_FC_IN_DIM), {}, D_MODEL, b.cur, D_MODEL);
  cuda_prefill_rmsnorm_kernel<<<m, 256, 0, s>>>(b.cur, w->input_layernorm, nullptr, b.xn_h, D_MODEL, 0);
  launch_gemm_q5k<GemmEpilogue::StoreF32, false>(s, b.xn_h, D_MODEL, D_MODEL, m, standard(w->k_proj, D_MODEL), {}, ATTN_KV_DIM, b.k_raw,
                                                 ATTN_KV_DIM);
  launch_gemm_q5k<GemmEpilogue::StoreF32, false>(s, b.xn_h, D_MODEL, D_MODEL, m, standard(w->v_proj, D_MODEL), {}, ATTN_KV_DIM, b.v_raw,
                                                 ATTN_KV_DIM);
  const int pos0 = p0 + first - 1;
  cuda_attn_process_q_k_kernel<<<dim3(24, m), 256, 0, s>>>(nullptr, b.k_raw, b.v_raw, w->q_norm, w->k_norm,
                                                           kv_.ring_layer(FULL_ATTN_LAYERS), kv_.ring_size(), pos0, 0, ATTN_KV_DIM, false);
  kv_.write_through(s, FULL_ATTN_LAYERS, pos0, m);
}

void Prefiller::run(cudaStream_t s, const float* h_embeddings, int n, int p0, const float* d_prev_hidden, float* d_last_hidden) {
  if (n < 1 || n > max_batch_) throw std::invalid_argument("Prefiller::run: batch of " + std::to_string(n) + " tokens");
  if (p0 > 0 && !d_prev_hidden) throw std::invalid_argument("Prefiller::run: p0 > 0 needs the previous hidden state");
  Buffers& b = *b_;

  PF_CUDA_CHECK(cudaMemcpyAsync(b.x, h_embeddings, (size_t)n * D_MODEL * sizeof(float), cudaMemcpyHostToDevice, s));
  PF_CUDA_CHECK(cudaStreamSynchronize(s));  // h_embeddings is pageable: the caller may reuse it as soon as we return
  PF_CUDA_CHECK(cudaMemcpyAsync(b.emb, b.x, (size_t)n * D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, s));

  prefetch_packets(0);
  int dn_idx = 0, fa_idx = 0;
  for (int l = 0; l < N_LAYERS; ++l) {
    prefetch_packets(l + 1);
    if (model_.deltanet[l]) {
      deltanet_layer(s, l, dn_idx++, n);
    } else {
      attention_layer(s, l, fa_idx++, n, p0);
    }
    ffn_layer(s, l, n);
  }
  fill_mtp_kv(s, n, p0, d_prev_hidden);
  PF_CUDA_CHECK(cudaMemcpyAsync(d_last_hidden, b.x + (size_t)(n - 1) * D_MODEL, D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, s));
  PF_CUDA_CHECK(cudaStreamSynchronize(s));
}

}  // namespace qwen38
