#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "include/qwen38_imatrix.hpp"
#include "include/qwen38_quant.hpp"
#include "src/engine/backend.hpp"

namespace qwen38 {

struct EngineStats {
  long long steps = 0;
  long long tokens = 0;
  long long drafts_accepted = 0;
  long long layer_dispatches = 0;
};

struct EngineRuntimeInfo {
  int gpus = 1;
  int max_sessions = 1;
  int max_context = 262144;
  int kv_window = 0;
  int kv_sparse_budget = 0;
  int prefill_batch = 0;
  int vocab_size = 248077;
  bool mtp = true;
  bool disk_checkpoints = false;
};

// Prefix checkpoints on disk (see DiskCheckpoints). Each costs ~157 MB of recurrent state
// plus 37 KB of KV per position, shared between checkpoints with a common prefix.
struct DiskCheckpointOptions {
  std::string dir;
  uint64_t max_bytes = 32ull << 30;
  uint64_t ram_bytes = 4ull << 30;  // system-memory tier in front of the disk; 0 is disk only
  int boundary_token = -1;          // <|im_end|>: checkpoint after the first and the last one of a prompt; -1 disables
  int interval = 16384;             // also checkpoint at every multiple of this many positions
};

struct EngineOptions {
  // Rows of lm_head past the tokenizer's last id are padding and must never be sampled.
  int vocab_limit = 248077;
  // Positions the KV cache can hold; the model's full window is 262144. The host
  // store costs 2176 bytes per position per attention layer (17 layers), pinned.
  int max_context = 262144;
  // Newest positions kept in VRAM per layer (17 * 2176 bytes each). Older positions
  // are attended on the CPU, so a larger window is faster at long context.
  // 0 = auto-size to the maximum safe window for the chosen max_sessions and free VRAM.
  int kv_window = 0;
  // Cold positions attended per token and KV head (Quest-style page selection); 0 is
  // exact attention over every cold position. See KvConfig::sparse_budget.
  int kv_sparse_budget = 0;
  // While the context is short enough, keep decode's streamed cold neurons in the unused tail of
  // the KV ring instead of copying them from host RAM every step. Same results either way.
  bool stream_cache = true;
  // Prompt tokens per prefill pass; clamped to the KV window. Each pass reads every
  // weight once, so larger batches prefill faster until compute bound.
  int prefill_batch = 2048;
  // MTP speculation: draft two extra tokens per step and keep the ones the model
  // confirms. Off, every step commits exactly one token and no draft is computed.
  bool mtp = true;
  // Number of GPUs to use: 0 = auto (use 2 if >=2 CUDA devices are available, else 1),
  // 1 = single-GPU hybrid, 2 = 2-GPU pipeline parallel with full-VRAM FFN.
  int gpus = 0;
  // Concurrent session slots (1..4). 0 = auto (4 on 2-GPU, 1 on 1-GPU).
  int max_sessions = 0;
  // Off when empty.
  std::optional<DiskCheckpointOptions> disk_checkpoints;
};

// A teacher-forced token: its log-probability under the model, and the model's own top token there.
struct TokenScore {
  float logprob;                      // of the scored token
  int argmax;                         // the most likely token
  float argmax_logprob;               // and its log-probability
  std::vector<float> probe_logprobs;  // of the probe ids asked for at this position, in order
};

// The real engine: 64-layer hybrid GPU+CPU decode with MTP speculation.
// One instance owns the GPU and 8 pinned CPU cores.
class Engine final : public InferenceBackend {
 public:
  // Reads the repacked weight files from `repacked_dir`. Throws std::runtime_error
  // when a file is missing or short.
  static std::unique_ptr<Engine> load(const std::string& repacked_dir, const EngineOptions& options = {});
  ~Engine() override;

  int max_prompt_tokens() const override;
  DecodeStats decode_stats() const override;
  PrefixMatch match_prefix(const std::vector<int>& prompt) const override;
  PrepareResult prepare(const std::vector<int>& prompt, const PrefillProgress& progress) override;
  EndReason generate(int max_new_tokens, const SamplingParams& sampling, const TokenSink& sink) override;
  bool supports_concurrent() const override;
  ConcurrentOutcome run_concurrent(const std::vector<int>& prompt, int max_new_tokens, const SamplingParams& sampling,
                                   const ConcurrentCallbacks& cb) override;
  // After prepare(prompt), feeds `continuation` through the decode path (the kernels and
  // CPU split generate() uses), N_SPEC_DRAFT tokens per step, and scores each token.
  // The tokens are committed, as generated ones would be. `probes` is empty, or has one
  // id list per continuation token; each listed id's log-probability is returned too
  // (a reference model's top tokens, for a KL estimate).
  std::vector<TokenScore> score(const std::vector<int>& continuation, const std::vector<std::vector<int>>& probes = {});

  // Runs prefill over `chunks` and collects per-channel squared activation sums (imatrix).
  ImatrixData collect_imatrix(const std::vector<std::vector<int>>& chunks);

  const EngineStats& stats() const;
  EngineRuntimeInfo runtime_info() const;

 private:
  struct Impl;
  explicit Engine(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace qwen38
