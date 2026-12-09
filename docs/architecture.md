# Architecture

`qwen38-engine` is a single-model inference engine tailored to **Qwen3.8-27B**'s hybrid architecture and to Zen 4 + NVIDIA `sm_89` (Ada Lovelace) hardware.

## Model layout (`Qwen/Qwen3.8-27B`)

| Parameter | Value |
|---|---|
| Layers (`N_LAYERS`) | 64 total: 48 Gated DeltaNet + 16 Full Attention (layers `3, 7, ..., 63`) + 1 MTP head |
| Hidden size (`D_MODEL`) | 5,120 (20 super-blocks of 256) |
| FFN intermediate (`D_FFN`) | 17,408 (68 super-blocks of 256) |
| Full Attention | 24 Q heads, 4 KV heads, head dim 256, output gate (`attn_output_gate`), partial RoPE (64 dims, $\theta = 10^7$) |
| Gated DeltaNet | 16 Q/K heads, 48 V heads, head dim 128, causal 1D conv kernel 4 |
| Context window (`KV_MAX_POS`) | 262,144 tokens |
| Speculative head | Built-in Multi-Token Prediction (MTP) head, up to 3 chained drafts (`N_SPEC_DRAFT = 4` tokens/step) |

## Execution modes

### 2-GPU pipeline parallel (default on 2 GPUs, `--gpus 2`)

- **Layer split**: layers `0–31` reside on GPU 0; layers `32–63`, `lm_head`, and the MTP head reside on GPU 1.
- **Full-VRAM weights**: all 64 layers (including full FFN) live in GPU VRAM—no CPU FFN offload is needed.
- **Concurrent sessions**: up to 4 concurrent sessions (`--max-sessions 4`) share batched Tensor-Core decode and prefill passes.
- **Kernels**:
  - Decode & multi-session batching: double-buffered `cp.async.cg` + `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` Tensor-Core kernels (`include/qwen38_mma_multi.cuh`) and warp-level dot kernels (`include/qwen38_arch.cuh`).
  - Prefill: Tensor-Core INT8×quantized GEMM (`src/prefill/gemm_q8.cuh`) over chunks of `--prefill-batch` tokens (default `2048`).

### 1-GPU hybrid mode (`--gpus 1`)

When running on a single 16 GB GPU:
- Attention, DeltaNet, and `12,800` hot FFN neurons per layer stay in VRAM.
- The remaining `4,608` cold FFN neurons live in pinned host RAM as `NeuronPacket`s:
  - `2,048` neurons (`256 × 8` cores) execute on the CPU via Zen 4 AVX-512 VNNI (`src/cpu/zen4_fused_ffn.cpp`).
  - `2,560` neurons stream asynchronously over PCIe DMA two layers ahead and execute on the GPU.

## Quantization formats & `imatrix`

All weight formats use 256-element super-blocks (`QK_K = 256`) that are strictly **16-byte aligned** for coalesced `uint4` / `cp.async.cg` GPU loads:

| Format | Bytes / 256 weights | Precision | Usage |
|---|---|---|---|
| `Q5_K` (default) | `176 B` (`11 × uint4`) | 5-bit asymmetric + 6-bit sub-block scales/mins | Default weight format (`-DQUANT=Q5_K`) |
| `Q4_K` | `144 B` (`9 × uint4`) | 4-bit asymmetric + 6-bit sub-block scales/mins | Optional smaller/faster build (`-DQUANT=Q4_K`) |
| `Q8_32` | `272 B` (`17 × uint4`) | 8-bit symmetric per-32 (`Q8_0` precision) | `lm_head` (`--lm-head-q8`, auto-detected by file size) and optional high-precision overlay |

- `Q5_K` values (`0..31`) fit directly in signed `int8`, so Tensor-Core `m16n8k32` MMA executes with zero extra instructions compared to `Q4_K`.
- **Activation importance matrix (`imatrix`)**: `tools/compute_imatrix` runs calibration prefill passes through `Engine::collect_imatrix` and records per-channel mean squared activations for every projection. The repackers (`repack_full_model`, `repack_head_and_mtp`) use these weights during scale/min fitting to preserve high-importance channels.

## Tiered 262k KV cache & prefix checkpoints

- Only the 16 full-attention layers + 1 MTP layer require a KV cache (48 DeltaNet layers use fixed-size recurrent state).
- Each KV token position is stored in **INT8** (~36 KiB/token across all 17 KV layers, or ~9 GiB for a full 262,144-token session in pinned host RAM).
- **Hot/Cold split (`--kv-window`)**:
  - The newest `kv_window` positions per session stay in GPU VRAM for fast GPU attention.
  - Older ("cold") positions stay in pinned host RAM and are attended on the CPU in parallel, then merged with the GPU partial softmax via online log-sum-exp.
  - `--kv-window 0` (default) automatically computes the maximum safe per-session VRAM window based on `--max-sessions` and available VRAM after weights are loaded (e.g., `66,560` tokens/session for 4 sessions in `Q5_K + Q8_32 lm_head` on 2× 16 GB GPUs).
  - `--kv-sparse-budget 0` (default) attends every cold position exactly. A non-zero budget enables Quest-style page-bound sparse cold attention.
- **Prefix checkpoints (`--use-disk-kv-checkpoints`)**:
  - Optional two-tier (RAM LRU + disk) checkpoint cache that snapshots KV + DeltaNet state at prefix boundaries so repeated system prompts and multi-turn conversations resume without re-prefilling.

## MTP speculative decoding

Qwen3.8-27B ships with a Multi-Token Prediction (MTP) head. During decode:
1. The anchor token produces a hidden state and sampled token.
2. The MTP head drafts up to 3 candidate continuation tokens sequentially.
3. All 4 tokens (`anchor + 3 drafts`) are verified in a single batched forward pass across the 64 layers using exact speculative rejection sampling.
4. Accepted tokens advance the session in one step; rejected drafts roll back cleanly with zero distribution shift.
