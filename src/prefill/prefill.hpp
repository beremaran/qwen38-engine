#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <memory>

#include "include/qwen38_common.hpp"
#include "src/kv/kv_cache.hpp"
#include "src/prefill/prefill_attention.hpp"

namespace qwen38 {

// Weights and recurrent state the prefill pass borrows from the engine.
struct PrefillModel {
  GPUDeltaNetWeights* const* deltanet;  // [N_LAYERS], null on attention layers
  GPUFullAttnWeights* const* fullattn;  // [N_LAYERS], null on DeltaNet layers
  GPUFFNWeights* const* ffn;            // [N_LAYERS]
  const MTPHeadWeights* mtp;            // device
  const NeuronPacket* host_packets;     // [N_LAYERS][D_FFN_CPU_SLICE], page-locked by the engine (up rows used)
  const block_qw* host_cold_down;       // [N_LAYERS][D_MODEL][BLOCKS_CPU_SLICE], page-locked by the engine
  const uint16_t* host_embed;           // [VOCAB_SIZE][D_MODEL] bf16, page-locked and mapped by the engine
  float* deltanet_states;               // device, advanced in place
  float* deltanet_conv_history;         // device, advanced in place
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

  // Feeds n tokens at positions p0..p0+n-1 and fills the KV cache (main layers and
  // the MTP head's) and the recurrent state. tokens: the n token ids (host; read before run returns).
  // d_prev_hidden: the hidden state of position p0-1 (device), required when p0 > 0.
  // d_last_hidden receives the hidden state of position p0+n-1 and may alias d_prev_hidden.
  void run(cudaStream_t stream, const int* tokens, int n, int p0, const float* d_prev_hidden, float* d_last_hidden);

 private:
  struct Buffers;
  void deltanet_layer(cudaStream_t stream, int l, int dn_idx, int n);
  void attention_layer(cudaStream_t stream, int l, int fa_idx, int n, int p0);
  void ffn_layer(cudaStream_t stream, int l, int n);
  void prefetch_cold(int l);
  void fill_mtp_kv(cudaStream_t stream, int n, int p0, const float* d_prev_hidden);

  PrefillModel model_;
  KvCache& kv_;
  int max_batch_;
  std::unique_ptr<Buffers> b_;
  PrefillAttention attention_;
};

}  // namespace qwen38
