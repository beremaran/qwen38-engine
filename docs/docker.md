# Docker

The Docker image ships only the compiled `qwen38_server` binary and `tokenizer.json`. Quantized weights (`repacked/`) are mounted read-only at runtime; the ~54 GB BF16 Hugging Face weights are never copied into the runtime image.

## Host requirements

- **GPU**: 1× or 2× NVIDIA Ada Lovelace (`sm_89`) GPUs + NVIDIA driver + [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
- **CPU**: AVX-512 + AVX-512 VNNI required (compiled with `-march=znver4 -mavx512f -mavx512vnni`).
- **RAM**: 64 GB DDR5 recommended for full 262k context.

## Configuration

Copy `.env.example` to `.env` and set paths to your local Hugging Face model directory (for `tokenizer.json` at build time) and repacked weights directory (mounted at runtime):

```bash
cp .env.example .env
```

Key variables in `.env`:

```env
DOCKER_IMAGE_NAME=git.kwilabs.net/beremaran/qwen38-engine
DOCKER_IMAGE_TAG=latest
QWEN38_QUANT=Q5_K
QWEN38_ENGINE_HOST=127.0.0.1
QWEN38_ENGINE_PORT=8338
QWEN38_ENGINE_HF_REPO_PATH=./model
QWEN38_ENGINE_REPACKED_WEIGHTS_PATH=./repacked
```

## Build & run

Ensure you have already downloaded and repacked weights on the host (`make model && make repack`, or the `Q5_K` + `imatrix` + `--lm-head-q8` flow in [README.md](../README.md)).

```bash
# Build the image
docker compose -f docker-compose.yml -f docker-compose.build.yml build

# Start the server
docker compose -f docker-compose.yml -f docker-compose.serve.yml up -d

# Verify health
curl -fs http://127.0.0.1:8338/health
```

> **Security note:** Inside the container, `qwen38_server` binds `0.0.0.0:8338` without authentication. Keep `QWEN38_ENGINE_HOST=127.0.0.1` in `.env` unless you intentionally expose it behind a reverse proxy or trusted network.

## Overriding server flags

Setting `command:` in `docker-compose.yml` **replaces** the image's default `CMD` (it does not append), so include `--host`, `--model-dir`, and `--repacked` if you override it.
