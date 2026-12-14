# Changelog

All notable changes to this project are documented in this file.

The format is based
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html) once it
starts cutting versions.

> **Status:** `qwen38-engine` is pre-1.0 and developed trunk-based; no releases
> are tagged yet. The sections below summarize the major capability milestones
> that make up the first public snapshot rather than a numbered release. Dates
> are the range of the underlying development history (2026-11-08 → 2026-12-14).

## [Unreleased]

### Added

- OpenAI-compatible HTTP server (`/v1/chat/completions`, `/v1/responses`,
  `/v1/models`, `/health`) with SSE streaming, reasoning effort, tool calling,
  and `response_format` (`text`, `json_object`, `json_schema`).
- Standalone C++17/CUDA inference engine for `Qwen3.8-27B` with no Python
  runtime or general tensor framework: safetensors repacking, quantization,
  tokenizer, chat templating, and CUDA Tensor-Core / CPU AVX-512 kernels.
- Offline repacking pipeline (`repack_full_model`, `repack_head_and_mtp`,
  `compute_imatrix`) producing 16-byte aligned `Q5_K` (default) or `Q4_K`
  weights plus a `Q8_32` `lm_head`, with activation-importance-matrix
  calibration.
- Native Multi-Token Prediction (MTP) speculative decoding: drafts up to 3
  tokens and verifies all 4 positions in one batched pass.
- Tiered 262k-context INT8 KV cache (VRAM window + pinned host RAM) with
  optional RAM and disk prefix checkpoints.
- Multi-GPU execution: automatic 2-GPU pipeline parallelism (up to 4 concurrent
  262k-context sessions) or single-GPU GPU+CPU hybrid mode.
- Docker serving setup (image, compose files, docs) and a systemd user service
  (`qwen38-start/stop/status/logs`, `make install-service`).

### Changed

- Default weight quantization moved to `Q5_K` + `Q8_32` `lm_head` with imatrix
  calibration; `Q4_K` selectable at build time via `-DQUANT=Q4_K`.
- Engine split into `src/cpu` and `src/gpu` with a real CMake build.

### Security

- Documented the unauthenticated, no-TLS server threat model and safe
  deployment guidance in [SECURITY.md](SECURITY.md); default bind is loopback
  (`127.0.0.1`).

### Notes

- The server has no authentication. See [SECURITY.md](SECURITY.md) before
  exposing the port beyond loopback.