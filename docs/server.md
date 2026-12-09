# Server & HTTP API

`qwen38_server` exposes Qwen3.8-27B over an OpenAI-compatible HTTP API with SSE streaming, reasoning controls, tool calling, structured JSON mode, and multi-session batching.

## Endpoints

| Method & Path | Description |
|---|---|
| `GET /health` | Health check (`{"status":"ok"}`). |
| `GET /v1/models` | Lists the loaded model with full metadata (`context_length`, `capabilities`, `architecture`, `meta`, `supported_parameters`). |
| `GET /v1/models/:id` | Returns metadata for the loaded model ID (supports slash and URL-encoded IDs such as `Qwen/Qwen3.8-27B` or `Qwen%2FQwen3.8-27B`). |
| `POST /v1/chat/completions` | OpenAI Chat Completions API (non-streaming and SSE `stream: true`, including `stream_options.include_usage`). |
| `POST /v1/responses` | OpenAI Responses API (non-streaming and SSE streaming). |

## Sampling & reasoning defaults

Defaults match the `Qwen/Qwen3.8-27B` model card for Thinking Mode:

| Parameter | Default | Notes |
|---|---|---|
| `model` | `Qwen/Qwen3.8-27B` | Configurable via `--model-name`. |
| `temperature` | `1.0` | `0.0` selects greedy decoding. |
| `top_p` | `0.95` | Nucleus sampling. |
| `top_k` | `20` | `1..64` runs on fast GPU top-k; `0` (disabled) or `> 64` uses exact full-vocab host sort. |
| `min_p` | `0.0` | Minimum probability threshold relative to top token. |
| `presence_penalty` | `0.0` | OpenAI-style presence penalty. |
| `repetition_penalty` | `1.0` | Multiplicative repetition penalty. |
| `reasoning_effort` | `xhigh` (server default) | Supported values: `none` (or `off`), `low`, `medium`, `xhigh`. Can also be toggled via `chat_template_kwargs.enable_thinking`. |

### Tool calling & structured outputs

- **Tools**: standard OpenAI `tools` (`type: "function"`) definitions are rendered into Qwen3.8's native tool-call format and parsed back into `tool_calls` (streaming and non-streaming).
- **`tool_choice`**: supports `"auto"`, `"none"`, `"required"`, and named function `{"type": "function", "function": {"name": "..."}}`.
- **`response_format`**: supports `{"type": "text"}`, `{"type": "json_object"}`, and `{"type": "json_schema", "json_schema": {...}}` (and `text.format.type: "json_object"` / `"json_schema"` in `/v1/responses`).

## CLI flags

```text
qwen38_server [options]
```

| Flag | Default | Description |
|---|---|---|
| `--host HOST` | `127.0.0.1` | Bind address. |
| `--port PORT` | `8338` | Listen port. |
| `--model-name NAME` | `Qwen/Qwen3.8-27B` | Model ID advertised by `/v1/models`. |
| `--repacked DIR` | `repacked` | Directory containing repacked weight binaries. |
| `--model-dir DIR` | `model` | Directory containing `tokenizer.json`. |
| `--reasoning LEVEL` | `xhigh` | Default reasoning effort (`off`, `low`, `medium`, `xhigh`). |
| `--gpus N` | `0` (auto) | `0` = auto (2 when available), `1` = single-GPU hybrid, `2` = 2-GPU pipeline parallel. |
| `--max-sessions N` | `0` (auto) | Concurrent session slots (`1..4`). Auto picks `4` on 2-GPU, `1` on 1-GPU. |
| `--max-context N` | `262144` | Total KV cache positions per session (~36 KiB/token in pinned host RAM; ~9 GiB for 262k). |
| `--kv-window N` | `0` (auto) | Newest positions kept in VRAM per session. `0` auto-sizes to the max safe window for `--max-sessions` and available VRAM. |
| `--kv-sparse-budget N` | `0` (exact) | Cold CPU attention budget per token/KV head. `0` attends every cold position exactly. |
| `--prefill-batch N` | `2048` | Prompt tokens processed per prefill pass (capped at `--kv-window`). |
| `--use-disk-kv-checkpoints` | off | Enable RAM + disk prefix checkpointing. |
| `--disk-kv-checkpoint-size SIZE` | `32G` | Disk budget for prefix checkpoints (`K`/`M`/`G`/`T` suffix). |
| `--ram-kv-checkpoint-size SIZE` | `4G` | In-RAM LRU tier in front of disk checkpoints (`0` = disk only). |
| `--disk-kv-checkpoint-dir DIR` | `$XDG_CACHE_HOME/qwen38/kv-checkpoints` | Checkpoint storage directory. |

## systemd user service

A user service unit and helper scripts are included under `systemd/`:

```bash
make install-service   # links systemd/qwen38.service and installs helpers into ~/.local/bin
qwen38-start           # starts service and waits for /health
qwen38-status          # shows status and recent logs
qwen38-logs            # tails journal logs
qwen38-stop            # stops service
make uninstall         # removes unit link and helper scripts
```
