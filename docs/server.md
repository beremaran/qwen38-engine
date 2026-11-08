# OpenAI-compatible server

`qwen38_server` serves Qwen3.8-27B over HTTP. A coding harness can use it as a normal OpenAI endpoint.

## Run

```
cmake --build build -j
./bin/qwen38_server --port 8080
```

Start it from the repository root. It reads `./model/tokenizer.json` and `./repacked/*`.
Stop other programs that hold more than 2.5 GiB of VRAM first.

| Flag | Default | Meaning |
|---|---|---|
| `--host`, `--port` | `127.0.0.1`, `8080` | Listen address. |
| `--model-name` | `qwen3.8-27b` | Name returned by `/v1/models`. |
| `--reasoning` | `xhigh` | Reasoning level when a request does not set one: `off`, `low`, `medium`, `xhigh`. |
| `--gate-factor` | `0` | `0` runs every FFN neuron. `1.15` is the fast sparse mode. See "Quality". |
| `--repacked`, `--model-dir` | `repacked`, `model` | Weight and tokenizer directories. |

## Endpoints

| Endpoint | Notes |
|---|---|
| `GET /health` | Returns `{"status":"ok"}`. |
| `GET /v1/models` | Reports `max_model_len`. |
| `POST /v1/chat/completions` | Streaming and non-streaming. Tools, `tool_calls`, `reasoning_content`, `stream_options.include_usage`. |
| `POST /v1/responses` | Streaming and non-streaming. `instructions`, `input` items (`message`, `reasoning`, `function_call`, `function_call_output`), function tools, `reasoning.effort`. `previous_response_id` is not supported: send the full input. |

The server answers one request at a time. Other requests wait.

## Reasoning and sampling

| Setting | How to set it |
|---|---|
| Level | `reasoning_effort` (chat), `reasoning.effort` (responses), or `chat_template_kwargs.reasoning_effort`. Values: `xhigh`, `high` (same as `xhigh`), `medium`, `low`, `minimal` or `none` (thinking off). |
| Thinking on or off | `chat_template_kwargs.enable_thinking` or `enable_thinking`. `false` always wins. |
| Preserved thinking | `chat_template_kwargs.preserve_thinking` or `preserve_thinking`. Default `true`. |

Sampling defaults follow `model/README.md`.

| Mode | temperature | top_p | top_k | min_p | presence_penalty | repetition_penalty |
|---|---|---|---|---|---|---|
| Thinking | 1.0 | 0.95 | 20 | 0.0 | 0.0 | 1.0 |
| Thinking off | 0.7 | 0.8 | 20 | 0.0 | 1.5 | 1.0 |

A request can override each value, and can set `seed`. `temperature: 0` selects greedy decoding.
`top_k` above 64 is treated as 64.

The server rejects `n` above 1, `logprobs`, `stop`, `frequency_penalty`, non-function tools, image input and `tool_choice` other than `auto` and `none`.

## Reasoning memory

Most chat clients do not send `reasoning_content` back. Then the history differs from what the model wrote, and the engine must read the whole prompt again.
The server keeps the reasoning of finished turns. It puts the reasoning back when the same assistant turn comes back without it.

## Limits

| Limit | Value now | Needed |
|---|---|---|
| Context | 8192 tokens (`KV_MAX_POS`) | 262144 tokens |
| Prefill speed | about 7 tokens per second (dense) | thousands |
| Decode speed | about 8 tokens per second (dense), about 15 (sparse) | |

Prefill reads one token at a time. A 10,000-token prompt takes about 25 minutes the first time. Later turns reuse the cache when the history is the same.

### Why 262144 tokens does not work yet

The KV cache is fp32. It costs 136 KiB per position.

| KV format | 262144 positions | Fits in 2.3 GiB free VRAM? |
|---|---|---|
| fp32 | 34 GiB | no |
| fp16 | 17 GiB | no |
| q8 | 9 GiB | no |

The machine has 60 GiB of RAM. A full-context decode step must read all of the KV cache once.
Over PCIe 4 this takes about 0.7 s per token for fp16. The work needed:

1. Store the KV cache as fp16 or q8, in host RAM, with a VRAM window for recent positions.
2. Compute attention over the host-resident part (CPU or streamed to the GPU).
3. Prefill many tokens per pass. At 7 tokens per second, 262144 tokens take about 10 hours.

## Quality

The sparse FFN gate (`--gate-factor 1.15`) runs about a quarter of the cold neurons.
In testing, one 291-token prompt with a tool definition made the sparse mode lose the task. The dense mode (`0`) called the tool correctly.
Use the sparse mode only after you measure it on your own eval.

The sparse gate also looks at all tokens of a speculative batch together. So a token can change when the draft tokens change.

## Tests

```
cd build && ctest
```

`test_engine_continuation` needs the GPU and the weights. The other tests run without a GPU.
