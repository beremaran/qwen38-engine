# syntax=docker/dockerfile:1
#
# qwen38-engine — serve Qwen3.8-27B over an OpenAI-compatible HTTP API.
#
# This image ships ONLY the compiled server and its tokenizer. The ~20-24 GB
# quantized weights (repacked/) are mounted in at runtime, and the ~54 GB BF16
# weights are never copied into the image (download + repack happen on the host).
#
#   Stage "build"   nvidia/cuda devel   -> compiles bin/qwen38_server
#   Stage "runtime" nvidia/cuda runtime -> runs the server (binary + tokenizer)
#
# CPU REQUIREMENT: the server is compiled with -march=znver4 -mavx512f
# -mavx512vnni ... (see CMakeLists.txt). The container MUST run on a CPU with
# AVX-512 + VNNI, or it will SIGILL. See docs/docker.md.

# ---- build -------------------------------------------------------------
FROM nvidia/cuda:12.6.3-devel-ubuntu24.04 AS build

ARG QUANT=Q5_K
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        pkg-config \
        libpcre2-dev \
        libicu-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src

# Source (including third_party/) is small; heavy weights are excluded via .dockerignore.
COPY . .
COPY --from=hf_repo tokenizer.json model/tokenizer.json

# -Dcuda_static_rt=ON links the CUDA runtime statically, so the runtime image
# needs only the NVIDIA driver, not a matching libcudart.
RUN cmake -S . -B build -DQUANT="${QUANT}" -Dcuda_static_rt=ON \
    && cmake --build build -j"$(nproc)" --target qwen38_server

# ---- runtime -----------------------------------------------------------
FROM nvidia/cuda:12.6.3-runtime-ubuntu24.04 AS runtime

LABEL org.opencontainers.image.source=https://git.kwilabs.net/beremaran/qwen38-engine

ENV DEBIAN_FRONTEND=noninteractive \
    XDG_CACHE_HOME=/var/cache/qwen38

# libgomp1 (OpenMP), libstdc++6, libicu74, and libpcre2-8-0 are the runtime
# shared libs the server links; curl backs the /health healthcheck.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libstdc++6 \
        libgomp1 \
        libicu74 \
        libpcre2-8-0 \
        curl \
    && rm -rf /var/lib/apt/lists/*

RUN mkdir -p \
        /opt/qwen38/bin \
        /opt/qwen38/model \
        /opt/qwen38/repacked \
        /var/cache/qwen38/kv-checkpoints

# Only the binary and tokenizer ship in the image.
COPY --from=build /src/bin/qwen38_server /opt/qwen38/bin/qwen38_server
COPY --from=build /src/model/tokenizer.json /opt/qwen38/model/tokenizer.json

# Quantized weights are mounted read-only at runtime:
#   -v "$(pwd)/repacked":/opt/qwen38/repacked:ro
VOLUME ["/opt/qwen38/repacked"]

EXPOSE 8338

# Loading ~20-24 GB of weights and allocating pinned KV caches can take >60 s on cold disk.
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=6 \
    CMD curl -fs "http://127.0.0.1:8338/health" || exit 1

ENTRYPOINT ["/opt/qwen38/bin/qwen38_server"]
CMD [ \
    "--host", "0.0.0.0", \
    "--port", "8338", \
    "--reasoning", "xhigh", \
    "--max-context", "262144", \
    "--kv-window", "0", \
    "--kv-sparse-budget", "0", \
    "--prefill-batch", "2048", \
    "--use-disk-kv-checkpoints", \
    "--disk-kv-checkpoint-size", "32G", \
    "--ram-kv-checkpoint-size", "8G", \
    "--disk-kv-checkpoint-dir", "/var/cache/qwen38/kv-checkpoints", \
    "--model-dir", "/opt/qwen38/model", \
    "--repacked", "/opt/qwen38/repacked" \
]
