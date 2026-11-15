# Docker

This image runs `qwen38_server` as an OpenAI-compatible HTTP API. It ships only
the compiled binary and the tokenizer; the quantized weights (`repacked/`, ~21
GB) are mounted in at runtime. The ~54 GB BF16 weights are never touched by the
image — download and repack happen outside it.

The Dockerfile is multi-stage:

| Stage | Base | Does |
|---|---|---|
| `build` | `nvidia/cuda:12.6.3-devel-ubuntu24.04` | compiles `bin/qwen38_server` |
| `runtime` | `nvidia/cuda:12.6.3-runtime-ubuntu24.04` | runs the server (binary + `tokenizer.json`) |

The CUDA runtime is linked statically (`-Dcuda_static_rt=ON`), so the runtime
image needs only the NVIDIA driver, not a matching `libcudart`.

## Host requirements

| Item | Value |
|---|---|
| GPU | NVIDIA, `sm_89` or newer (e.g. RTX 4070 Ti SUPER, 16 GB). `--gpus all`. |
| CPU | **AVX-512 + VNNI required.** The binary is built with `-march=znver4 -mavx512f -mavx512vnni` (see `CMakeLists.txt`); it SIGILLs on a CPU without these. |
| RAM | 64 GB DDR5. The KV cache can use up to ~9 GiB of pinned host RAM. |
| VRAM | ~15.5 GiB peak. Stop other GPU programs first. |
| Driver | NVIDIA driver + [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) so `--gpus all` works. |

## 1. Build the image

```sh
docker build -t qwen38-engine:latest .
```

The context is kept small by `.dockerignore`: it sends the source and
`model/tokenizer.json` but not `repacked/`, the BF16 `.safetensors`, `build/`,
`bin/`, or `eval-data/`. Build needs `model/tokenizer.json` to exist, so run
`make model` once first (it only downloads the tokenizer-relevant files that the
image keeps; the large `.safetensors` are excluded from the context).

## 2. Get the quantized weights (outside the image)

The image never downloads or repacks. Do that on the host — it needs the GPU and
the `nvcc`/`gcc` toolchain you already have here:

```sh
make model     # downloads BF16 weights to ./model (resumable; needs HF_TOKEN for a gated repo)
make repack    # quantizes to Q4_K into ./repacked  (runs the repacker on the GPU)
```

`make repack` runs the repacker binaries on the GPU, so if you prefer to keep the
host clean you can run it in the build-stage image instead (that image has
`cmake`/`nvcc`/`gcc` and gets GPU access via `--gpus all`):

```sh
# build the toolchain image once:
docker build --target build -t qwen38-engine:build .

# repack inside it, writing back into ./repacked:
docker run --rm --gpus all -v "$PWD":/src -w /src \
    qwen38-engine:build bash -c "make repack"
```

Either way the result is `./repacked/*.bin`, which you mount in step 3.

## 3. Run

```sh
docker run --rm -d --gpus all \
    --name qwen38 \
    -p 8338:8338 \
    -v "$PWD/repacked":/opt/qwen38/repacked:ro \
    -v qwen38-kv:/var/cache/qwen38 \
    qwen38-engine:latest
```

- `-v "$PWD/repacked":/opt/qwen38/repacked:ro` — the ~21 GB quantized weights.
- `-v qwen38-kv:/var/cache/qwen38` — optional, persists disk KV checkpoints across restarts.
- The server listens on `0.0.0.0:8338` inside the container.

Check it:

```sh
curl -fs http://127.0.0.1:8338/health && echo      # {"status":"ok"}
docker inspect --format='{{.State.Health.Status}}' qwen38
```

The first start loads ~21 GB of weights, so `HEALTHCHECK` allows a 180 s
start-period.

## Try a completion

```sh
curl -fs http://127.0.0.1:8338/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{
          "model": "qwen3.8-27b",
          "messages": [{"role": "user", "content": "Say one sentence about Docker."}],
          "max_gen_toks": 32
        }'
```

## Notes

- **No auth.** The server binds `0.0.0.0:8338` with no authentication. Only expose
  it on a trusted network (use `-p 127.0.0.1:8338:8338` for local-only, or a
  tunnel/firewall otherwise).
- **Every flag is overridable.** Pass flags after the image name to change them,
  e.g. `qwen38-engine:latest --kv-window 32768` frees VRAM (see
  [`server.md`](server.md) for the full flag list).
- **Smaller context, smaller RAM footprint.** `--kv-window` trades VRAM for
  long-context speed; a smaller value leaves more VRAM free.
- **CPU lock.** The image only runs on AVX-512 + VNNI CPUs. See the host
  requirements table above.
