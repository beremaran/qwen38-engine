#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "include/qwen38_attn_kernels.cuh"
#include "src/prefill/gemm_q8.cuh"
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

// One layer's cold weights as prefill streams them: the up rows (out of the neuron packets) and the
// down_proj quantized along the cold neurons.
constexpr size_t kColdUpBytes = (size_t)D_FFN_CPU_SLICE * BLOCKS_PER_COL * sizeof(block_qw);
constexpr size_t kColdDownBytes = (size_t)D_MODEL * BLOCKS_CPU_SLICE * sizeof(block_qw);
constexpr int kAttnChunkPositions = 4096;

template <typename T>
T* device_alloc(size_t count) {
  T* p = nullptr;
  PF_CUDA_CHECK(cudaMalloc(&p, count * sizeof(T)));
  return p;
}

// The widest int8 GEMM input: the FFN mid, or the MTP fc input.
constexpr int kXqMaxK = std::max(D_FFN, MTP_FC_IN_DIM);
static_assert(ATTN_Q_HEADS * ATTN_HEAD_DIM == DELTANET_Z_DIM, "z doubles as the attention accumulator");

size_t conv_bounds_floats(int max_batch) {
  return (size_t)((max_batch + kConvChunk - 1) / kConvChunk) * DELTANET_QKV_DIM * (CONV_KERNEL - 1);
}

QwMatrix standard(const block_qw* rows, int k) {
  return {rows, k / QK_K};
}

__global__ void cuda_accum_imatrix_xq_kernel(const int8_t* __restrict__ q, const float* __restrict__ d, int ld, int n_tokens, int K,
                                             double* __restrict__ accum) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= K) return;
  const int sb = c / QK_K;
  const int d_stride = ld / QK_K;
  double sum = 0.0;
  for (int t = 0; t < n_tokens; ++t) {
    const double v = static_cast<double>(q[(size_t)t * ld + c]) * static_cast<double>(d[(size_t)t * d_stride + sb]);
    sum += v * v;
  }
  accum[c] += sum;
}

void accum_imatrix(cudaStream_t s, const XQ& xq, int n, int K, double* dst) {
  if (!dst) return;
  cuda_accum_imatrix_xq_kernel<<<(K + 255) / 256, 256, 0, s>>>(xq.q, xq.d, xq.ld, n, K, dst);
}

}  // namespace

struct Prefiller::Buffers {
  int max_batch;
  int device;
  bool full_ffn;
  float* x;       // residual stream [B][D_MODEL]
  uint16_t* emb;  // input embeddings [B][D_MODEL] for the MTP head, bf16 like the embedding table (exact)
  float* xn_f;    // normed input, fp32 [B][D_MODEL] (DeltaNet gates); inside mid, which only the FFN uses
  // Int8 GEMM input [B][ld], ld <= kXqMaxK: the normed input, the attention / DeltaNet output, the
  // hot FFN mid, or the MTP fc input. Each is consumed before the next is written.
  int8_t* xq_q;
  float* xq_d;
  __half* xq_f;
  float* qkv;    // DeltaNet qkv [B][10240] / attention qz [B][12288]
  float* z;      // DeltaNet z [B][6144]; also the attention layers' output accumulator (same size)
  float* kv;     // k_proj | v_proj outputs [B][2 * ATTN_KV_DIM], inside mid after xn_f
  __half* mid;   // FFN mid activations [B][D_FFN]
  float* alpha;  // [B][48]
  float* beta;
  float* conv_bounds;
  int* tokens;  // the batch's token ids  // DeltaNet conv history at each chunk start [chunks][DELTANET_QKV_DIM][3]
  // The MTP fill runs after the last layer, when qkv is free: both live inside it.
  float* cur;                 // MTP fc output [B][D_MODEL]
  float* hshift;              // hidden states shifted by one position [B][D_MODEL]
  block_qw* cold_up[2] = {};  // [D_FFN_CPU_SLICE][BLOCKS_PER_COL]
  block_qw* cold_down[2] = {};
  cudaStream_t copy_stream = nullptr;
  cudaEvent_t cold_ready[2] = {};
  cudaEvent_t cold_free[2] = {};

  Buffers(int b, int dev, bool is_full_ffn, bool has_mtp) : max_batch(b), device(dev), full_ffn(is_full_ffn) {
    PF_CUDA_CHECK(cudaSetDevice(device));
    const size_t B = b;
    x = device_alloc<float>(B * D_MODEL);
    emb = has_mtp ? device_alloc<uint16_t>(B * D_MODEL) : nullptr;
    xq_q = device_alloc<int8_t>(B * kXqMaxK);
    xq_d = device_alloc<float>(B * kXqMaxK / QK_K);
    xq_f = device_alloc<__half>(B * kXqMaxK / 16);
    qkv = device_alloc<float>(B * ATTN_QZ_DIM);
    z = device_alloc<float>(B * DELTANET_Z_DIM);
    mid = device_alloc<__half>(B * D_FFN);
    alpha = device_alloc<float>(B * DELTANET_V_HEADS);
    beta = device_alloc<float>(B * DELTANET_V_HEADS);
    conv_bounds = device_alloc<float>(conv_bounds_floats(b));
    tokens = device_alloc<int>(B);
    static_assert(2 * D_MODEL <= ATTN_QZ_DIM, "cur and hshift fit in qkv");
    cur = qkv;
    hshift = qkv + B * D_MODEL;
    // mid is free outside the FFN: the DeltaNet gates' input and the attention K/V live in it, and
    // once K/V are in the cache it is the attention's fp16 K/V scratch.
    static_assert((D_MODEL + 2 * ATTN_KV_DIM) * sizeof(float) <= D_FFN * sizeof(__half), "aliased buffers fit in mid");
    xn_f = reinterpret_cast<float*>(mid);
    kv = xn_f + B * D_MODEL;
    if (!full_ffn) {
      for (int i = 0; i < 2; ++i) {
        cold_up[i] = device_alloc<block_qw>(kColdUpBytes / sizeof(block_qw));
        cold_down[i] = device_alloc<block_qw>(kColdDownBytes / sizeof(block_qw));
        PF_CUDA_CHECK(cudaEventCreateWithFlags(&cold_ready[i], cudaEventDisableTiming));
        PF_CUDA_CHECK(cudaEventCreateWithFlags(&cold_free[i], cudaEventDisableTiming));
      }
      PF_CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking));
    }
  }

  XQ xq(int ld) const { return {xq_q, xq_d, xq_f, ld}; }

  ~Buffers() {
    cudaSetDevice(device);
    for (void* p :
         {(void*)x, (void*)emb, (void*)xq_q, (void*)xq_d, (void*)xq_f, (void*)qkv, (void*)z, (void*)mid, (void*)alpha, (void*)beta,
          (void*)conv_bounds, (void*)tokens, (void*)cold_up[0], (void*)cold_up[1], (void*)cold_down[0], (void*)cold_down[1]}) {
      if (p) cudaFree(p);
    }
    if (!full_ffn) {
      for (int i = 0; i < 2; ++i) {
        cudaEventDestroy(cold_ready[i]);
        cudaEventDestroy(cold_free[i]);
      }
      cudaStreamDestroy(copy_stream);
    }
  }
};

Prefiller::Prefiller(const PrefillModel& model, KvCache& kv, int max_batch)
    : model_(model),
      kv_(&kv),
      max_batch_(max_batch),
      b_(std::make_unique<Buffers>(max_batch, model.device, model.full_ffn != nullptr, model.has_mtp)),
      attention_(max_batch, kAttnChunkPositions, b_->z, b_->mid, (size_t)max_batch * D_FFN * sizeof(__half)) {
  if (max_batch < 1 || max_batch > kv.ring_size())
    throw std::invalid_argument("prefill batch must be in [1, kv ring size]: " + std::to_string(max_batch));
}

Prefiller::~Prefiller() = default;

float* Prefiller::x_buf() const {
  return b_->x;
}

size_t Prefiller::device_bytes() const {
  const size_t B = max_batch_;
  const size_t emb_bytes = model_.has_mtp ? B * D_MODEL * 2 : 0;
  const size_t cold_bytes = model_.full_ffn ? 0 : 2 * (kColdUpBytes + kColdDownBytes);
  return B * (D_MODEL * 4 + (kXqMaxK + kXqMaxK / QK_K * 4 + kXqMaxK / 32 * 4) + ATTN_QZ_DIM * 4 + DELTANET_Z_DIM * 4 + D_FFN * 2 +
              DELTANET_V_HEADS * 8) +
         emb_bytes + conv_bounds_floats(max_batch_) * sizeof(float) + cold_bytes + attention_.device_bytes();
}

void Prefiller::prefetch_cold(int l) {
  if (model_.full_ffn || l >= model_.layer_hi) return;
  const int buf = l % 2;
  PF_CUDA_CHECK(cudaStreamWaitEvent(b_->copy_stream, b_->cold_free[buf]));
  constexpr size_t kUpRowBytes = BLOCKS_PER_COL * sizeof(block_qw);
  PF_CUDA_CHECK(cudaMemcpy2DAsync(b_->cold_up[buf], kUpRowBytes, model_.host_packets[(size_t)l * D_FFN_CPU_SLICE].w_up_row,
                                  sizeof(NeuronPacket), kUpRowBytes, D_FFN_CPU_SLICE, cudaMemcpyHostToDevice, b_->copy_stream));
  PF_CUDA_CHECK(cudaMemcpyAsync(b_->cold_down[buf], model_.host_cold_down + (size_t)l * D_MODEL * BLOCKS_CPU_SLICE, kColdDownBytes,
                                cudaMemcpyHostToDevice, b_->copy_stream));
  PF_CUDA_CHECK(cudaEventRecord(b_->cold_ready[buf], b_->copy_stream));
}

void Prefiller::deltanet_layer(cudaStream_t s, int l, int dn_idx, int n) {
  const GPUDeltaNetWeights* w = model_.deltanet[l];
  Buffers& b = *b_;
  cuda_prefill_rmsnorm_q8_kernel<<<n, 256, 0, s>>>(b.x, w->input_layernorm, b.xn_f, b.xq(D_MODEL), 0);
  if (imatrix_) accum_imatrix(s, b.xq(D_MODEL), n, D_MODEL, imatrix_->in_norm + (size_t)(l - imatrix_->layer_lo) * D_MODEL);
  if (model_.hp_qkv && model_.hp_qkv[l])
    launch_gemm_q8_32<GemmEpilogue::StoreF32>(s, b.xq(D_MODEL), D_MODEL, n, model_.hp_qkv[l], DELTANET_QKV_DIM, b.qkv, DELTANET_QKV_DIM);
  else
    launch_gemm_q8<GemmEpilogue::StoreF32>(s, b.xq(D_MODEL), D_MODEL, n, standard(w->in_proj_qkv, D_MODEL), {}, DELTANET_QKV_DIM, b.qkv,
                                           DELTANET_QKV_DIM);
  launch_gemm_q8<GemmEpilogue::StoreF32>(s, b.xq(D_MODEL), D_MODEL, n, standard(w->in_proj_z, D_MODEL), {}, DELTANET_Z_DIM, b.z,
                                         DELTANET_Z_DIM);
  cuda_prefill_deltanet_gates_kernel<<<dim3((n + kGateTokens - 1) / kGateTokens, DELTANET_V_HEADS / kGateHeads / kGateWarps),
                                       32 * kGateWarps, 0, s>>>(b.xn_f, w->in_proj_a, w->in_proj_b, w->A_log, w->dt_bias, b.alpha, b.beta,
                                                                n);
  float* state = model_.deltanet_states + (size_t)dn_idx * (DELTANET_V_HEADS * 128 * 128);
  float* hist = model_.deltanet_conv_history + (size_t)dn_idx * (DELTANET_QKV_DIM * (CONV_KERNEL - 1));
  const int conv_chunks = (n + kConvChunk - 1) / kConvChunk;
  cuda_prefill_deltanet_conv_bounds_kernel<<<DELTANET_QKV_DIM / 128, 128, 0, s>>>(b.qkv, hist, b.conv_bounds, n);
  cuda_prefill_deltanet_conv_kernel<<<dim3(DELTANET_QKV_DIM / 128, conv_chunks), 128, 0, s>>>(w->conv1d_weight, b.qkv, b.conv_bounds, n);
  cuda_prefill_deltanet_recurrent_kernel<<<DELTANET_V_HEADS * kRecurSplit, 32, 0, s>>>(b.qkv, b.alpha, b.beta, state, n);
  cuda_prefill_deltanet_out_q8_kernel<<<dim3(DELTANET_V_HEADS / 2, n), 256, 0, s>>>(b.qkv, b.z, w->norm_weight, b.xq(DELTANET_Z_DIM));
  if (imatrix_)
    accum_imatrix(s, b.xq(DELTANET_Z_DIM), n, DELTANET_Z_DIM, imatrix_->attn_out + (size_t)(l - imatrix_->layer_lo) * DELTANET_Z_DIM);
  launch_gemm_q8<GemmEpilogue::AddF32>(s, b.xq(DELTANET_Z_DIM), DELTANET_Z_DIM, n, standard(w->out_proj, DELTANET_Z_DIM), {}, D_MODEL, b.x,
                                       D_MODEL);
}

void Prefiller::attention_layer(cudaStream_t s, int l, int fa_idx, int n, int p0) {
  const GPUFullAttnWeights* w = model_.fullattn[l];
  Buffers& b = *b_;
  cuda_prefill_rmsnorm_q8_kernel<<<n, 256, 0, s>>>(b.x, w->input_layernorm, nullptr, b.xq(D_MODEL), 0);
  if (imatrix_) accum_imatrix(s, b.xq(D_MODEL), n, D_MODEL, imatrix_->in_norm + (size_t)(l - imatrix_->layer_lo) * D_MODEL);
  launch_gemm_q8<GemmEpilogue::StoreF32>(s, b.xq(D_MODEL), D_MODEL, n, standard(w->q_proj, D_MODEL), {}, ATTN_QZ_DIM, b.qkv, ATTN_QZ_DIM);
  // k_proj and v_proj: when v_proj has a Q8_32 overlay, run k_proj and v_proj separately.
  if (model_.hp_v && model_.hp_v[l]) {
    launch_gemm_q8<GemmEpilogue::StoreF32>(s, b.xq(D_MODEL), D_MODEL, n, standard(w->k_proj, D_MODEL), {}, ATTN_KV_DIM, b.kv,
                                           2 * ATTN_KV_DIM);
    launch_gemm_q8_32<GemmEpilogue::StoreF32>(s, b.xq(D_MODEL), D_MODEL, n, model_.hp_v[l], ATTN_KV_DIM, b.kv + ATTN_KV_DIM,
                                              2 * ATTN_KV_DIM);
  } else {
    launch_gemm_q8<GemmEpilogue::StoreF32>(s, b.xq(D_MODEL), D_MODEL, n, standard(w->k_proj, D_MODEL), standard(w->v_proj, D_MODEL),
                                           2 * ATTN_KV_DIM, b.kv, 2 * ATTN_KV_DIM, ATTN_KV_DIM);
  }
  cuda_attn_process_q_k_kernel<<<dim3(24, n), 256, 0, s>>>(b.qkv, b.kv, b.kv + ATTN_KV_DIM, w->q_norm, w->k_norm, kv_->ring_layer(fa_idx),
                                                           kv_->ring_size(), p0, ATTN_QZ_DIM, 2 * ATTN_KV_DIM, true);
  kv_->write_through(s, fa_idx, p0, n);
  const XQ attn_q8 = b.xq(ATTN_Q_DIM);
  attention_.run(s, *kv_, fa_idx, b.qkv, n, p0, nullptr, &attn_q8);
  if (imatrix_) accum_imatrix(s, b.xq(ATTN_Q_DIM), n, ATTN_Q_DIM, imatrix_->attn_out + (size_t)(l - imatrix_->layer_lo) * DELTANET_Z_DIM);
  launch_gemm_q8<GemmEpilogue::AddF32>(s, b.xq(ATTN_Q_DIM), ATTN_Q_DIM, n, standard(w->o_proj, ATTN_Q_DIM), {}, D_MODEL, b.x, D_MODEL);
}

void Prefiller::ffn_layer(cudaStream_t s, int l, int n) {
  const GPUDeltaNetWeights* dn = model_.deltanet[l];
  const GPUFullAttnWeights* fa = model_.fullattn[l];
  Buffers& b = *b_;
  cuda_prefill_rmsnorm_q8_kernel<<<n, 256, 0, s>>>(b.x, dn ? dn->post_attn_layernorm : fa->post_attn_layernorm, nullptr, b.xq(D_MODEL), 0);
  if (imatrix_) accum_imatrix(s, b.xq(D_MODEL), n, D_MODEL, imatrix_->post_norm + (size_t)(l - imatrix_->layer_lo) * D_MODEL);

  if (model_.full_ffn) {
    const GPUFullFFNWeights* wf = model_.full_ffn[l];
    launch_gemm_q8<GemmEpilogue::SiluMulF16>(s, b.xq(D_MODEL), D_MODEL, n, standard(wf->w_gate, D_MODEL), standard(wf->w_up, D_MODEL),
                                             D_FFN, b.mid, D_FFN);
    launch_quantize_f16(s, b.mid, D_FFN, D_FFN, n, b.xq(D_FFN));
    if (imatrix_) accum_imatrix(s, b.xq(D_FFN), n, D_FFN, imatrix_->mlp_mid + (size_t)(l - imatrix_->layer_lo) * D_FFN);
    if (model_.hp_down && model_.hp_down[l])
      launch_gemm_q8_32<GemmEpilogue::AddF32>(s, b.xq(D_FFN), D_FFN, n, model_.hp_down[l], D_MODEL, b.x, D_MODEL);
    else
      launch_gemm_q8<GemmEpilogue::AddF32>(s, b.xq(D_FFN), D_FFN, n, standard(wf->w_down, D_FFN), {}, D_MODEL, b.x, D_MODEL);
    return;
  }

  const GPUFFNWeights* w = model_.ffn[l];
  // Hot slice: neurons [0, D_FFN_GPU_SLICE) of the mid vector, weights resident in VRAM.
  launch_gemm_q8<GemmEpilogue::SiluMulF16>(s, b.xq(D_MODEL), D_MODEL, n, standard(w->w_gate_gpu, D_MODEL), standard(w->w_up_gpu, D_MODEL),
                                           D_FFN_GPU_SLICE, b.mid, D_FFN);
  // Cold slice: gate rows are resident; up rows and down_proj come from the streamed buffers.
  const int buf = l % 2;
  PF_CUDA_CHECK(cudaStreamWaitEvent(s, b.cold_ready[buf]));
  launch_gemm_q8<GemmEpilogue::SiluMulF16>(s, b.xq(D_MODEL), D_MODEL, n, standard(w->w_gate_cpu, D_MODEL),
                                           QwMatrix{b.cold_up[buf], BLOCKS_PER_COL}, D_FFN_CPU_SLICE, b.mid + D_FFN_GPU_SLICE, D_FFN);
  // down_proj on int8 activations, hot and cold neurons in one GEMM over the whole mid.
  launch_quantize_f16(s, b.mid, D_FFN, D_FFN, n, b.xq(D_FFN));
  if (imatrix_) accum_imatrix(s, b.xq(D_FFN), n, D_FFN, imatrix_->mlp_mid + (size_t)(l - imatrix_->layer_lo) * D_FFN);
  launch_gemm_q8<GemmEpilogue::AddF32>(s, b.xq(D_FFN), D_FFN, n, standard(w->w_down_gpu, D_FFN_GPU_SLICE),
                                       QwMatrix{b.cold_down[buf], BLOCKS_CPU_SLICE}, D_MODEL, b.x, D_MODEL, -1, BLOCKS_GPU_SLICE);
  PF_CUDA_CHECK(cudaEventRecord(b.cold_free[buf], s));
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
  cuda_prefill_rmsnorm_q8_kernel<<<m, 256, 0, s>>>(b.emb + (size_t)first * D_MODEL, model_.mtp->pre_fc_norm_embedding, nullptr,
                                                   b.xq(MTP_FC_IN_DIM), 0);
  cuda_prefill_rmsnorm_q8_kernel<<<m, 256, 0, s>>>(b.hshift, model_.mtp->pre_fc_norm_hidden, nullptr, b.xq(MTP_FC_IN_DIM), D_MODEL);
  launch_gemm_q8<GemmEpilogue::StoreF32>(s, b.xq(MTP_FC_IN_DIM), MTP_FC_IN_DIM, m, standard(model_.mtp->fc_weight, MTP_FC_IN_DIM), {},
                                         D_MODEL, b.cur, D_MODEL);
  cuda_prefill_rmsnorm_q8_kernel<<<m, 256, 0, s>>>(b.cur, w->input_layernorm, nullptr, b.xq(D_MODEL), 0);
  launch_gemm_q8<GemmEpilogue::StoreF32>(s, b.xq(D_MODEL), D_MODEL, m, standard(w->k_proj, D_MODEL), standard(w->v_proj, D_MODEL),
                                         2 * ATTN_KV_DIM, b.kv, 2 * ATTN_KV_DIM, ATTN_KV_DIM);
  const int pos0 = p0 + first - 1;
  cuda_attn_process_q_k_kernel<<<dim3(24, m), 256, 0, s>>>(nullptr, b.kv, b.kv + ATTN_KV_DIM, w->q_norm, w->k_norm,
                                                           kv_->ring_layer(model_.mtp_kv_layer), kv_->ring_size(), pos0, 0, 2 * ATTN_KV_DIM,
                                                           false);
  kv_->write_through(s, model_.mtp_kv_layer, pos0, m);
}

void Prefiller::run(cudaStream_t s, const int* tokens, int n, int p0, const float* d_prev_hidden, float* d_last_hidden) {
  run_stage(s, tokens, n, p0, nullptr, d_prev_hidden, d_last_hidden, true);
}

void Prefiller::run_stage(cudaStream_t s, const int* tokens, int n, int p0, const float* d_in_hidden, const float* d_prev_hidden,
                          float* d_out_hidden, bool sync) {
  if (n < 1 || n > max_batch_) throw std::invalid_argument("Prefiller::run: batch of " + std::to_string(n) + " tokens");
  if (model_.has_mtp && p0 > 0 && !d_prev_hidden) throw std::invalid_argument("Prefiller::run: p0 > 0 needs the previous hidden state");
  PF_CUDA_CHECK(cudaSetDevice(model_.device));
  Buffers& b = *b_;

  // Gather embeddings (for layer_lo == 0 into b.x, and for has_mtp into b.emb).
  if (model_.layer_lo == 0 || model_.has_mtp) {
    PF_CUDA_CHECK(cudaMemcpyAsync(b.tokens, tokens, (size_t)n * sizeof(int), cudaMemcpyHostToDevice, s));
    cuda_prefill_embed_kernel<<<n, 256, 0, s>>>(model_.host_embed, b.tokens, model_.layer_lo == 0 ? b.x : nullptr,
                                                model_.has_mtp ? b.emb : nullptr);
  }
  if (model_.layer_lo > 0 && d_in_hidden && d_in_hidden != b.x) {
    PF_CUDA_CHECK(cudaMemcpyAsync(b.x, d_in_hidden, (size_t)n * D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, s));
  }

  prefetch_cold(model_.layer_lo);
  int dn_idx = 0, fa_idx = 0;
  for (int l = model_.layer_lo; l < model_.layer_hi; ++l) {
    prefetch_cold(l + 1);
    if (model_.deltanet[l]) {
      deltanet_layer(s, l, dn_idx++, n);
    } else {
      attention_layer(s, l, fa_idx++, n, p0);
    }
    ffn_layer(s, l, n);
  }
  if (model_.has_mtp) {
    if (imatrix_ && imatrix_->final_norm && imatrix_->d_final_norm_w) {
      cuda_prefill_rmsnorm_q8_kernel<<<n, 256, 0, s>>>(b.x, imatrix_->d_final_norm_w, nullptr, b.xq(D_MODEL), 0);
      accum_imatrix(s, b.xq(D_MODEL), n, D_MODEL, imatrix_->final_norm);
    }
    fill_mtp_kv(s, n, p0, d_prev_hidden);
    if (d_out_hidden) {
      PF_CUDA_CHECK(cudaMemcpyAsync(d_out_hidden, b.x + (size_t)(n - 1) * D_MODEL, D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, s));
    }
  } else if (d_out_hidden && d_out_hidden != b.x) {
    PF_CUDA_CHECK(cudaMemcpyAsync(d_out_hidden, b.x, (size_t)n * D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, s));
  }
  if (sync) PF_CUDA_CHECK(cudaStreamSynchronize(s));
}

}  // namespace qwen38
