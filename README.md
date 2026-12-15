# qwen38-engine

Standalone C++17/CUDA inference engine and OpenAI-compatible HTTP server for **Qwen3.8-27B**.

[![CI](https://github.com/beremaran/qwen38-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/beremaran/qwen38-engine/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C)
![CUDA sm_89](https://img.shields.io/badge/CUDA-sm__89-76b900)

[Key features](#key-features) · [Benchmarks](#benchmarks-at-a-glance) · [How it works](#how-does-it-work) · [Target hardware](#target-hardware) · [Run it](#how-do-i-run-it) · [Documentation](#documentation) · [Contributing](#contributing) · [License](#license)

## What is this?

`qwen38-engine` is a standalone, single-model inference engine for `Qwen/Qwen3.8-27B` (64 layers: 48 Gated DeltaNet + 16 Full Attention + 1 Multi-Token Prediction head, 262,144-token context window), built specifically for consumer Zen 4 + Ada Lovelace (`sm_89`) hardware. It has no Python runtime or general-purpose tensor framework—everything from safetensors repacking and quantization to CUDA Tensor-Core kernels, CPU AVX-512 kernels, tokenizer, chat templating, and the HTTP server is written directly in C++17 and CUDA.

## Key features

- **Full 262k context** with tiered VRAM + pinned host RAM INT8 KV cache and optional RAM/disk prefix checkpoints.
- **High-fidelity quantization**: 16-byte aligned `Q5_K` weights (default) + `Q8_32` (`Q8_0` precision) `lm_head` with activation importance matrix (`imatrix`) calibration (96.26% Top-1 agreement and 0.0079 KL divergence vs BF16). Optional `Q4_K` build via `-DQUANT=Q4_K`.
- **Multi-GPU & concurrent sessions**: automatic 2-GPU pipeline parallelism serving up to **4 concurrent 262k-context sessions**, or single-GPU hybrid GPU+CPU execution when only 1 GPU is present.
- **Built-in speculative decoding**: uses Qwen3.8-27B's Multi-Token Prediction (MTP) head to draft up to 3 tokens and verify all 4 tokens in one batched pass.
- **OpenAI-compatible API**: `/v1/chat/completions`, `/v1/responses`, `/v1/models`, and `/health` with SSE streaming, reasoning effort (`none`/`off`, `low`, `medium`, `xhigh`), tool calling (`auto`, `none`, `required`, named function), and `response_format` (`text`, `json_object`, `json_schema`).

## Benchmarks at a glance

Measured on the target hardware (2× RTX 4070 Ti SUPER + Ryzen 7 7800X3D); full tables and methodology in [docs/benchmarks.md](docs/benchmarks.md).

| | Default build (`Q5_K` + `Q8_32` `lm_head` + `imatrix`) |
|---|---|
| **Fidelity vs BF16** | 96.26% top-1 agreement, 0.0079 mean KL divergence (60 WikiText-2 documents) |
| **Throughput** | 2,896 tok/s aggregate prompt processing, 169.3 tok/s aggregate decode — 4 concurrent 262k-context sessions at 4k-token prompts |

## How does it work?

1. **Offline repacking (`repack_full_model`, `repack_head_and_mtp`, `compute_imatrix`)**
   - Reads Hugging Face BF16 safetensors directly and quantizes weights into 16-byte aligned `Q5_K` (176 B / 256 weights) or `Q4_K` (144 B / 256 weights) super-blocks, with optional `imatrix` weighting and `Q8_32` (272 B / 256 weights) for `lm_head`.
2. **Execution modes**
   - **2-GPU pipeline parallel (default on 2 GPUs, `--gpus 2`)**: splits layers 0–31 onto GPU 0 and layers 32–63 + `lm_head` + MTP onto GPU 1. All model weights stay resident in VRAM; up to 4 concurrent sessions are batched together using `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` Tensor-Core kernels.
   - **1-GPU hybrid (`--gpus 1`)**: keeps attention, DeltaNet, and 12,800 hot FFN neurons per layer in VRAM, while the remaining 4,608 cold FFN neurons live in pinned host RAM and execute in parallel across 8 Zen 4 AVX-512 VNNI cores + async PCIe DMA streaming.
3. **262k tiered KV cache**
   - Stores INT8 K/V for the 16 full-attention layers + MTP head (~36 KiB per token per session; ~9 GiB per 262k session in pinned host RAM).
   - Keeps the newest `--kv-window` tokens in VRAM for GPU flash decoding (auto-sized by default to the maximum safe window for `--max-sessions` and available VRAM) and attends older ("cold") tokens on the CPU in parallel (exact by default; optional Quest-style sparse budget via `--kv-sparse-budget`).
4. **MTP speculative decoding**
   - After each anchor token, the MTP head drafts up to 3 continuation tokens; all 4 positions are verified in a single batched forward pass, yielding lossless speculative speedups.

See [docs/architecture.md](docs/architecture.md) for the full design breakdown.

## Target hardware

This engine is intentionally specialized for a specific hardware class rather than portable across all architectures:

| Component | Requirement |
|---|---|
| **GPU** | **1× or 2× NVIDIA Ada Lovelace (`sm_89`)**, 16 GB VRAM each (e.g., RTX 4070 Ti SUPER). Compiled with `CMAKE_CUDA_ARCHITECTURES=89`. 2× 16 GB enables full-VRAM 2-GPU pipeline mode with 4 concurrent sessions; 1× 16 GB runs 1-GPU hybrid mode. |
| **CPU** | **x86-64 with AVX-512 + AVX-512 VNNI** (e.g., AMD Zen 4 / Ryzen 7000+). Compiled with `-march=znver4 -mavx512f -mavx512vnni -mavx512vl -mavx512bw -mf16c` — binaries will `SIGILL` on CPUs lacking AVX-512 VNNI. |
| **System RAM** | **64 GB DDR5 recommended.** Each 262k-context session allocates ~9 GiB of pinned host RAM for the INT8 KV cache (4 concurrent sessions ≈ 36 GiB). |
| **Disk** | ~54 GB for Hugging Face BF16 weights (for repacking) + ~20–24 GB for repacked weights (+ optional disk KV checkpoint cache). |

## Build & test machine specs

All builds, tests, and benchmarks in this repository were run on:

| Item | Spec |
|---|---|
| **CPU** | AMD Ryzen 7 7800X3D (8 cores / 16 threads, 96 MiB L3, AVX-512 + VNNI) |
| **GPUs** | 2× NVIDIA GeForce RTX 4070 Ti SUPER (16 GB GDDR6X each, `sm_89`) |
| **Memory** | 64 GB DDR5 (60 GiB usable) |
| **OS** | Linux 7.0.0-44-generic (Ubuntu) |
| **Compiler** | GCC / `g++` 15.2.0 |
| **CUDA** | CUDA Toolkit 13.4 (`nvcc` 13.4.92), NVIDIA Driver 615.71.10 |
| **Build system** | CMake 4.2.3 |

## How do I run it?

### TL;DR

On qualifying hardware, the whole pipeline is four commands; the ~54 GB model download and the repack dominate wall-clock time:

```bash
make model    # download Qwen/Qwen3.8-27B BF16 weights into ./model (resumable)
make all      # build the engine (Q5_K quantization by default)
make repack   # quantize the weights into ./repacked
make run      # serve the OpenAI-compatible API on http://127.0.0.1:8338
```

The numbered steps below walk through the same pipeline in detail, including the recommended high-fidelity `imatrix` repack.

### 1. Install build dependencies (Ubuntu / Debian)

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake pkg-config libpcre2-dev libicu-dev
```

Ensure `nvcc` (CUDA Toolkit) and the `hf` CLI (`huggingface_hub`) are in `PATH`.

### 2. Download the BF16 model weights

```bash
make model
# Downloads Qwen/Qwen3.8-27B into ./model (resumable; ~54 GB)
```

### 3. Build

Default build uses `Q5_K` quantization:

```bash
cmake -S . -B build -Dcuda_static_rt=ON
cmake --build build -j
```

To build `Q4_K` instead (smaller footprint, slightly higher throughput, lower fidelity):

```bash
cmake -S . -B build -DQUANT=Q4_K -Dcuda_static_rt=ON
cmake --build build -j
```

### 4. Repack weights

**Quick repack** (writes `./repacked`):

```bash
make repack
```

**Recommended high-fidelity repack (`Q5_K` + `Q8_32 lm_head` + `imatrix`)**:

```bash
# 1) Initial repack (needed to run imatrix calibration)
./bin/repack_full_model --model-dir ./model --out-dir ./repacked_init
./bin/repack_head_and_mtp --model-dir ./model --out-dir ./repacked_init

# 2) Compute activation importance matrix on a representative text/code corpus
./bin/compute_imatrix ./imatrix.bin --repacked ./repacked_init --model-dir ./model \
  --chunks 128 --chunk-len 512 /path/to/calibration_corpus.txt

# 3) Final imatrix-weighted Q5_K + Q8_32 lm_head repack
./bin/repack_full_model --model-dir ./model --out-dir ./repacked --imatrix ./imatrix.bin
./bin/repack_head_and_mtp --model-dir ./model --out-dir ./repacked --imatrix ./imatrix.bin --lm-head-q8
```

### 5. Start the server

```bash
./bin/qwen38_server \
  --host 127.0.0.1 \
  --port 8338 \
  --model-dir ./model \
  --repacked ./repacked
```

By default, the server auto-detects 2 GPUs (`--gpus 0`), enables 4 concurrent sessions (`--max-sessions 0`), sets `--max-context 262144`, auto-sizes `--kv-window` to the maximum safe VRAM window (`--kv-window 0`), and uses exact cold attention (`--kv-sparse-budget 0`).

Sanity check:

```bash
curl -s http://127.0.0.1:8338/health
curl -s http://127.0.0.1:8338/v1/models | jq .
curl -s http://127.0.0.1:8338/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3.8-27B","messages":[{"role":"user","content":"Hello!"}],"max_tokens":128}'
```

> **No auth, no TLS:** the server has no authentication and binds to loopback by default for that reason. Read [SECURITY.md](SECURITY.md) before exposing the port beyond localhost.

### 6. Run tests

```bash
make test
```

## Documentation

- [docs/architecture.md](docs/architecture.md) — Engine architecture, quantization formats, KV cache tiering, and MTP speculation
- [docs/server.md](docs/server.md) — OpenAI HTTP API reference, sampling defaults, CLI flags, and systemd service
- [docs/docker.md](docs/docker.md) — Building and running with Docker / Docker Compose
- [docs/benchmarks.md](docs/benchmarks.md) — BF16 fidelity and 4-session 262k-context throughput benchmarks
- [CHANGELOG.md](CHANGELOG.md) — Capability milestones and notable changes

## Contributing

Please read [CONTRIBUTING.md](CONTRIBUTING.md) for ground rules, the development environment, and what CI covers — hardware-independent work (tooling, repacking, tokenizer, chat templating, HTTP server, CPU kernels) is the easiest way in. Bug reports and feature requests go through the [issue templates](.github/ISSUE_TEMPLATE); by participating you agree to the [Code of Conduct](CODE_OF_CONDUCT.md).

## License

The engine source in this repository is released under the [Apache License 2.0](LICENSE).

The model weights are **not** part of this repository. `Qwen/Qwen3.8-27B` is downloaded separately from Hugging Face and is governed by its own upstream license and terms; review them before redistributing or serving the weights. Third-party code under [`third_party/`](third_party/) retains its own upstream licenses (see [`third_party/nlohmann/LICENSE`](third_party/nlohmann/LICENSE)).

## Maintenance

This is a personal, single-maintainer project built as a portfolio piece and for daily use on one specific machine (Zen 4 + 2× RTX 4070 Ti SUPER). It is intentionally specialized to `Qwen3.8-27B` on `sm_89`, not a general-purpose inference framework.

Expectations, stated plainly:

- **Best effort, not SLA.** Issues and pull requests are welcome and I read everything, but there is no response-time guarantee and no roadmap committed to.
- **Hardware-bound.** I can only reproduce and verify changes on the hardware listed above. CI covers the parts that build on hosted Linux runners (formatting, linting, and the Python test suite); the CUDA build and GPU tests need the target hardware and are run manually.
- **Breaking changes happen.** This tracks a moving model and a hand-rolled kernel stack; interfaces may change without a deprecation cycle.
