#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <memory>

#include "include/qwen38_common.hpp"
#include "include/qwen38_imatrix.hpp"
#include "src/kv/kv_cache.hpp"
#include "src/prefill/prefill_attention.hpp"

namespace qwen38 {

// Weights and recurrent state the prefill pass borrows from the engine.
struct PrefillModel {
  GPUDeltaNetWeights* const* deltanet;           // [N_LAYERS], null on attention layers
  GPUFullAttnWeights* const* fullattn;           // [N_LAYERS], null on DeltaNet layers
  GPUFFNWeights* const* ffn;                     // [N_LAYERS], null when full_ffn is used
  const MTPHeadWeights* mtp;                     // device (only needed when has_mtp)
  const NeuronPacket* host_packets;              // [N_LAYERS][D_FFN_CPU_SLICE], page-locked by the engine (null when full_ffn)
  const block_qw* host_cold_down;                // [N_LAYERS][D_MODEL][BLOCKS_CPU_SLICE], page-locked by the engine (null when full_ffn)
  const uint16_t* host_embed;                    // [VOCAB_SIZE][D_MODEL] bf16, page-locked and mapped by the engine
  float* deltanet_states;                        // device, advanced in place (local to this stage)
  float* deltanet_conv_history;                  // device, advanced in place (local to this stage)
  GPUFullFFNWeights* const* full_ffn = nullptr;  // [N_LAYERS], non-null in full-VRAM mode
  // Optional Q8_32 high-precision overlay weights (per layer; null when not upgraded).
  const block_q8_32* const* hp_qkv = nullptr;   // [N_LAYERS], DeltaNet in_proj_qkv
  const block_q8_32* const* hp_v = nullptr;     // [N_LAYERS], FullAttn v_proj
  const block_q8_32* const* hp_down = nullptr;  // [N_LAYERS], full FFN down_proj
  int device = 0;                               // CUDA device owning this stage
  int layer_lo = 0;                             // first layer [layer_lo, layer_hi)
  int layer_hi = N_LAYERS;
  bool has_mtp = true;
  int mtp_kv_layer = FULL_ATTN_LAYERS;  // local KV layer index of the MTP head
};

// Runs many prompt tokens through all 64 layers per weight read. Everything runs on the
// GPU: projections are tensor-core GEMMs over the quantized weights, and each layer's cold FFN
// weights are streamed from host RAM through a double buffer while the layer before it
// computes.
class Prefiller {
 public:
  Prefiller(const PrefillModel& model, KvCache& kv, int max_batch);
  ~Prefiller();
  Prefiller(const Prefiller&) = delete;
  Prefiller& operator=(const Prefiller&) = delete;

  int max_batch() const { return max_batch_; }
  size_t device_bytes() const;
  float* x_buf() const;

  // Feeds n tokens at positions p0..p0+n-1 and fills the KV cache (main layers and
  // the MTP head's) and the recurrent state. tokens: the n token ids (host; read before run returns).
  // d_prev_hidden: the hidden state of position p0-1 (device), required when p0 > 0.
  // d_last_hidden receives the hidden state of position p0+n-1 and may alias d_prev_hidden.
  void run(cudaStream_t stream, const int* tokens, int n, int p0, const float* d_prev_hidden, float* d_last_hidden);

  // Pipeline-stage version of run(). When layer_lo > 0, d_in_hidden holds the [n][D_MODEL] hidden
  // states from the previous stage (may equal x_buf()). When !has_mtp, d_out_hidden receives the
  // [n][D_MODEL] hidden states (may be null to leave them in x_buf()). When sync is false, does
  // not synchronize the stream (caller must ensure `tokens` stays alive or is copied before reuse).
  void run_stage(cudaStream_t stream, const int* tokens, int n, int p0, const float* d_in_hidden, const float* d_prev_hidden,
                 float* d_out_hidden, bool sync = true);

  // Override the recurrent state pointers and KV cache (for multi-session support).
  void set_session_state(KvCache& kv, float* states, float* conv_history) {
    kv_ = &kv;
    model_.deltanet_states = states;
    model_.deltanet_conv_history = conv_history;
  }

  // Optional device-side imatrix collector (null during normal inference).
  void set_imatrix(ImatrixDevice* im) { imatrix_ = im; }

 private:
  struct Buffers;
  void deltanet_layer(cudaStream_t stream, int l, int dn_idx, int n);
  void attention_layer(cudaStream_t stream, int l, int fa_idx, int n, int p0);
  void ffn_layer(cudaStream_t stream, int l, int n);
  void prefetch_cold(int l);
  void fill_mtp_kv(cudaStream_t stream, int n, int p0, const float* d_prev_hidden);

  PrefillModel model_;
  KvCache* kv_;
  int max_batch_;
  std::unique_ptr<Buffers> b_;
  PrefillAttention attention_;
  ImatrixDevice* imatrix_ = nullptr;
};

}  // namespace qwen38
