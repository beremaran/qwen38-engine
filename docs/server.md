# OpenAI-compatible server

`qwen38_server` serves Qwen3.8-27B over HTTP. A coding harness can use it as a normal OpenAI endpoint.

## Run

```
make model repack server
./bin/qwen38_server --port 8338
```

`make model` downloads the BF16 weights to `model/`. `make repack` quantizes them to `repacked/`. `make` builds everything, `make test` builds and runs the tests, and `make run ARGS="--kv-sparse-budget 0"` builds and starts the server.

Start it from the repository root. It reads `./model/tokenizer.json` and `./repacked/*`.

### Service (systemd user unit)

`systemd/qwen38.service` runs the server as a systemd user service. `make install-service` links it into `~/.config/systemd/user/` and installs the helpers into `~/.local/bin`. `make uninstall` removes the link and the helpers.

The unit runs this command from the repository root:

```
./bin/qwen38_server --host 0.0.0.0 --port 8338 --max-context 262144 --use-disk-kv-checkpoints --ram-kv-checkpoint-size 16G
```

| Command | Does |
|---|---|
| `qwen38-start` | Starts the service, waits for `/health`, prints the URL. On failure, prints the last 20 log lines. |
| `qwen38-stop` | Stops the service. Stopped stays stopped. |
| `qwen38-status` | Prints the active and enabled state and the last 10 log lines. |
| `qwen38-logs` | Follows the log (`journalctl --user -u qwen38 -f`). Extra args pass to `journalctl`. |

On a crash, the service restarts after 10 s, at most 5 starts in 5 minutes. A stop never restarts it.

The unit file holds the flags. To change them, edit `systemd/qwen38.service` and run `systemctl --user daemon-reload`.

### Weight quant

The weights are Q4_K. Each layer keeps 12800 hot FFN neurons in VRAM (GPU). The other 4608 cold neurons per layer are in host RAM: 2048 are computed by the CPU cores and 2560 are computed by the GPU (see [Decode](#decode)).

Q4_K with `--kv-window 65536 --prefill-batch 2048 --kv-sparse-budget 2048`, measured on 2026-11-10 (RTX 4070 Ti SUPER, Ryzen 7 7800X3D):

| Measure | Result |
|---|---|
| Prefill, 5,205 / 13,224 / 29,507-token prompts | 2394 / 2264 / 2001–2012 tokens per second (4 runs at 29.5k) |
| Decode, 3 thinking prompts x 500 tokens, seed 1 | 40.4–42.8 tokens per second, 41.3 on average (61.3 ms per step) |
| VRAM free | 146 MiB |

Decode is limited by the read of the cold FFN bytes from host RAM.

The engine peaks at 15,890 MiB of the 16,026 MiB of the card (see [benchmarks.md](benchmarks.md#memory)). Stop other programs that use the GPU first. A smaller `--kv-window` leaves more VRAM free.

| Flag | Default | Meaning |
|---|---|---|
| `--host`, `--port` | `127.0.0.1`, `8338` | Listen address. |
| `--model-name` | `qwen3.8-27b` | Name returned by `/v1/models`. |
| `--reasoning` | `xhigh` | Reasoning level when a request does not set one: `off`, `low`, `medium`, `xhigh`. |
| `--max-context` | `262144` | Positions the KV cache holds. Each costs 36 KiB of pinned host RAM (17 attention layers). The full window needs 9 GiB. |
| `--kv-window` | `65536` | Newest positions kept in VRAM (about 36 KiB each). Older ones are attended on the CPU. A larger window is faster at long context and leaves less VRAM free. |
| `--kv-sparse-budget` | `2048` | Cold positions attended per token and KV head. `0` attends every cold position (exact). Otherwise the CPU attends page 0, the newest partial page and the pages of 16 positions with the highest score bound (Quest-style), up to this many positions. See [Sparse cold attention](#sparse-cold-attention). |
| `--use-disk-kv-checkpoints` | off | Saves prefix checkpoints to disk and resumes a prompt from the longest one that matches. See [Disk KV checkpoints](#disk-kv-checkpoints). |
| `--disk-kv-checkpoint-size` | `32G` | Disk limit for the checkpoints. A number of bytes with an optional `K`, `M`, `G` or `T` suffix (powers of 1024). Needs `--use-disk-kv-checkpoints`. |
| `--ram-kv-checkpoint-size` | `4G` | System-memory tier in front of the disk. The newest checkpoint data stays in RAM, and a restore of it does no disk I/O. `0` is disk only. Same size format. Needs `--use-disk-kv-checkpoints`. See [RAM tier](#ram-tier). |
| `--disk-kv-checkpoint-dir` | `$XDG_CACHE_HOME/qwen38/kv-checkpoints` (or `~/.cache/...`) | Where the checkpoints go. Needs `--use-disk-kv-checkpoints`. |
| `--prefill-batch` | `2048` | Prompt tokens per prefill pass, at most the KV window. |
| `--repacked`, `--model-dir` | `repacked`, `model` | Weight and tokenizer directories. |
| `--help` | - | Print the flag list and exit. |

## Endpoints

| Endpoint | Notes |
|---|---|
| `GET /health` | Returns `{"status":"ok"}`. |
| `GET /v1/models` | Reports `max_model_len`. |
| `POST /v1/chat/completions` | Streaming and non-streaming. Tools, `tool_calls`, `reasoning_content`, `stream_options.include_usage`, `stop`. |
| `POST /v1/responses` | Streaming and non-streaming. `instructions`, `input` items (`message`, `reasoning`, `function_call`, `function_call_output`), function tools, `reasoning.effort`. `previous_response_id` is not supported: send the full input. |

The server answers one request at a time. Other requests wait.

## Log

The server writes one line for each stage change of a request to stderr. All lines of a request have the same `req#N`.

```
00:51:49.149 req#6 received  POST /v1/chat/completions, 211 body bytes
00:51:49.149 req#6 tokenized 68 prompt tokens in 0 ms | 3 messages, 0 tools, reasoning low, streaming, max output 80, restored reasoning on 0 turns
00:51:49.149 req#6 cache     MISS earlier state held 44 tokens but only the first 1 match this prompt, prefilling all 67
00:51:49.379 req#6 prefill   done: 67 tokens in 0.2 s, 290.7 tok/s
00:51:49.621 req#6 decode    first token after 0.5 s in the request
00:51:54.813 req#6 decode    59 tokens so far (59 thinking), 11.2 tok/s
00:51:56.308 req#6 done      stop | prompt 68 (cached 0) | output 78 (thinking 73) | prefill 290.7 tok/s | decode 11.3 tok/s | total 7.2 s
```

| Stage | Meaning |
|---|---|
| `received` | The request arrived. |
| `tokenized` | The prompt is ready. Shows the token count and the request shape. `restored reasoning` counts the turns that got their thinking back from the server memory. |
| `queued` | Another request holds the engine. Shows which one, and how long this request waited. |
| `cache` | `RAM`: the engine restores a checkpoint that is fully in the RAM tier, with no disk I/O. `DISK`: the engine restores a disk checkpoint and reads only the tokens after it. `HIT`: the engine keeps the earlier state and reads only the new tokens. `MISS`: the earlier state is not a prefix of the prompt, so the engine reads all tokens again. The line shows how many leading tokens still matched. `COLD`: the engine has no earlier state. |
| `prefill` | A progress line every 5 s (tokens done, speed since the last line, time left). Then one `done` line with the average speed. After a `RAM` or `DISK` restore, the `done` line also shows the restore time in ms. |
| `decode` | The first token, then a progress line every 5 s with the speed since the last line. Each line also shows `tokens/step` and the share of drafts the model accepted (MTP speculation). More accepted drafts mean faster decode. |
| `done` | The result and the average speeds. |
| `cancelled` | The client left. Shows the stage and the time. |
| `rejected` | The request got an HTTP 4xx error before generation. |
| `failed` | The engine threw an error. |

A `MISS` with a small match count means the prompt changed near the start (for example the system prompt or the reasoning level).
A match count near the held-token count means only the end changed.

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

The server rejects `n` above 1, `logprobs`, `frequency_penalty`, non-function tools, image input and `tool_choice` other than `auto` and `none`.

`stop` (chat completions only) takes a string or up to 4 strings. The answer ends before the first match to complete, and the match is not returned; generation stops there. The reasoning and tool calls are not searched.

## Tool-call parsing

The model writes a call as `<tool_call><function=NAME><parameter=KEY>VALUE</parameter>...</function></tool_call>`. The parser (`src/chat/output_parser.cpp`) reads the body when the `</tool_call>` token arrives. It holds the body until then, so no text of a call is sent early.

How a value becomes an argument, by the type in the tool schema:

| Schema type | Rule |
|---|---|
| `string`, or no type | The value is text. The one exception: the exact text `null` is JSON null when the schema also allows `null`. |
| `boolean` | `true` or `false` in any case (`True`, `False`, `FALSE`) gives a JSON boolean. |
| `null` | `null` or `none` in any case (`None`) gives JSON null, only when the schema allows `null`. |
| other types | The value is JSON (`integer`, `number`, `object`, `array`). |

A value must fit one of the schema types. If it does not (for example `maybe` for a boolean, `soon` for an integer, `None` for a boolean without `null`), the whole call is malformed. The server does not make a string of it. It sends the call text as content, the same as for any other malformed call.

Where a value ends (decision for issue #43): a `</parameter>` ends a value only when blanks (spaces, tabs, new lines) and then `<parameter=` or `</function>` follow it. Any other `</parameter>` is text of the value, so a value can hold the literal tag at the start, the middle or the end, and can hold it many times. The same rule makes a literal `</function>` safe in a value. The parser reads the call from left to right, one parameter at a time.

| Case | Result |
|---|---|
| `a </parameter> b` then the real end tag | The value is `a </parameter> b`. |
| `a </parameter>`, new line, the real end tag | The value is `a </parameter>`. |
| An end tag with no real follower (`abc </parameter> more` then `</function>`) | The call is malformed. The server sends the call text as content. It does not cut the value. |
| A value that holds `</parameter>`, blanks, then `<parameter=` | Not safe. The parser reads the literal text as the end of the value and the start of a new parameter. This text cannot be told apart from a real call. |

The rule also needs the call to be well formed: after the blanks that follow `<function=NAME>` and each end tag, the next text must be `<parameter=` or `</function>`. Other text between parameters makes the call malformed.

### Control tokens in request text

Text from the request (messages, reasoning, tool-call names and arguments, tool results, tool schemas) never becomes a control token. A message that holds the text `<|im_end|>` or `<tool_call>` goes to the model as plain text. Only the markers that the template adds become added tokens (`chat::Prompt` keeps the data ranges, `Tokenizer::encode` skips them). The Jinja template with a Hugging Face tokenizer does not do this, so the token ids can differ from the reference for such text. The rendered text is the same.

The model can also write `<|im_end|>` or `<|endoftext|>` as one token where it means the text, for example in an edit of code that holds the string. Between `<tool_call>` and `</tool_call>`, these tokens are text of the call and do not end the turn. Outside a tool call, they end the turn.

Before this fix, an edit call on such code stopped in the middle of the arguments: the client got a call with a cut value and no other arguments, and the model failed again on each retry.

## Reasoning memory

Most chat clients do not send `reasoning_content` back. Then the history differs from what the model wrote, and the engine must read the whole prompt again.
The server keeps the reasoning of finished turns. It puts the reasoning back when the same assistant turn comes back without it.

## Limits

| Limit | Value |
|---|---|
| Context | 262144 tokens (`--max-context`). A prompt may have up to 262,141 tokens, and it must leave room for the output: a prompt of 262,141 tokens gave 4 output tokens and then `done length (context full)` ([benchmarks.md](benchmarks.md#the-full-context-limit)) |
| Prefill speed | about 2,000 to 2,400 tokens per second for prompts of 5k to 30k tokens (measured 2026-11-10, see the table under "Weight quant"), falling as the context grows: 803 tokens per second at 245k tokens ([benchmarks.md](benchmarks.md#prefill-tokens-per-second-time-to-first-token)) |
| Decode speed | 35 to 38 tokens per second at 4k context, about 20 at 245k, with the defaults ([benchmarks.md](benchmarks.md#long-context-speed-at-head)). An older measurement of 15 to 16 tokens per second at short context was made before later speed work and no longer holds |

## KV cache and prefill

The KV cache is quantized. Each position of each attention layer stores K and V as int8 in blocks of 32 values with an fp16 scale. That is 2176 bytes, against 8192 for fp32.

| Tier | Holds | Used by |
|---|---|---|
| VRAM ring | The newest `--kv-window` positions of the 16 attention layers and the MTP head | GPU attention |
| Host RAM store (pinned) | Every position. Each K/V write is copied here at once. | CPU attention over the old part, and streaming for prefill |

Decode attends the old part (positions before `p - window + 1`) on the 8 pinned CPU workers while the GPU attends the window. A merge kernel joins the partials with the log-sum-exp rule. A context that fits in the window never uses the CPU.

Prefill runs many prompt tokens per pass on the GPU. Each pass reads every weight once.

| Part | How |
|---|---|
| Projections and FFN | Int8 tensor-core GEMM (`src/prefill/gemm_q8.cuh`). Activations are quantized like decode's Q8_K (int8, one scale per 256 values). Per 256-value superblock it computes decode's dot product: sub-block dots in int8 MMA, scale sums exact in int32, the mins in an fp16 MMA with fp32 sums (their activation factor as an fp16 hi + lo pair). Weights come in by a 3-stage cp.async pipeline and are expanded from nibbles as the MMA fragments load. |
| Cold FFN weights | The up rows (out of the neuron packets) and a copy of the cold down_proj quantized along the cold neurons (`qwen38_cold_down.bin`, 849 MB for Q4_K) are streamed from host RAM through a double buffer while the previous layer computes. The FFN is always dense. |
| Embeddings | The GPU gathers the batch's rows from the bf16 table in mapped host memory. |
| DeltaNet | Batched gates, and the conv in parallel chunks of 64 tokens. The recurrence walks the tokens in order: each lane pair keeps one state column in registers. The output norm writes the int8 GEMM input directly. |
| Attention | Tensor-core flash attention over the ring, plus cold positions streamed in chunks of 4096. Each range is first dequantized to fp16 once (into the free FFN mid buffer), not once per query block. 12 warps per 16 tokens and KV head; each warp pair splits the head dims. Sums are fp32: fp16 partial sums here measured +0.011 nats/token at 28k depth. |
| MTP head | Only its K and V are filled. Its output is not needed during prefill. |

Quantized KV and int8 activations change results a little. A near-tie token can flip against the older token-by-token path. A different `--kv-window` also changes the order of the sums in attention, so it can flip a near-tie token too (measured: a logit gap of 0.02 flipped between window 8 and the full window).

## Disk KV checkpoints

Harnesses do not always send the history back the same way. Then the held state is not a prefix of the prompt, and the engine must read the full prompt again. With `--use-disk-kv-checkpoints`, the engine also keeps prefix checkpoints on disk.

The 48 DeltaNet layers keep a recurrent state that cannot be cut back to a shorter prefix. A checkpoint is valid only at the position where it was saved. Thus a prompt resumes from the **longest saved checkpoint that is a prefix of the prompt**, not from the longest common prefix.

| Part of a checkpoint | Size | Shared |
|---|---|---|
| DeltaNet state, conv history, last hidden state | ~157 MB | No, one for each checkpoint |
| KV of every position before it (17 layers) | ~37 KB per position | Yes, in chunks of 1024 positions keyed by a hash of the prefix |

During prefill, the engine saves a checkpoint at these positions:

- After the first `<|im_end|>`: the end of the system message, which most requests share.
- After the last `<|im_end|>`: the end of the newest message, before the assistant turn.
- At every multiple of 16384 positions.

A background thread writes the files. When the total size is more than the limit, the least recently used checkpoint is deleted, and then the KV chunks that no checkpoint uses. The use order is kept in the file times, so it is not lost when the server restarts. Each file has a checksum; a damaged file is deleted, and the request reads the full prompt.

### RAM tier

There are three levels for a prompt prefix:

| Level | Where | Restore cost |
|---|---|---|
| `HIT` | The state the engine holds now | None |
| `RAM` | Checkpoint buffers in system memory (`--ram-kv-checkpoint-size`, default 4G) | Memory copy |
| `DISK` | Checkpoint files | Disk read and checksum |

The RAM tier keeps KV chunks and recurrent states. All writes go to disk as before. The buffer that the writer thread reads from becomes the RAM copy, so there is no extra copy. One LRU clock orders the RAM tier and the disk. When the RAM tier is over its budget, it frees its oldest buffers. The data stays on disk. It never frees a buffer that the writer still reads. A disk restore puts its data back into the RAM tier. RAM buffers have no checksum: they never left the process. A restart empties the RAM tier.

## Decode

Each step runs N_SPEC_DRAFT = 4 tokens (the anchor and 3 MTP drafts) through every layer, then verifies the drafts with one LM-head pass for all 4 slots. The drafts come from the MTP head's distribution over the first 98,304 token ids only (99.1 to 99.4% of the tokens of text and code). The verification uses the full vocabulary, so the output distribution is exact for any draft. In each layer's FFN, three parts run at the same time:

| Part | Where | Reads |
|---|---|---|
| Hot neurons | GPU | VRAM |
| Cold neurons 0 .. 8 * NEURONS_PER_CORE (2048) | 8 CPU cores | DDR5 through the CPU's Infinity Fabric link (about 53 GB/s) |
| The last D_FFN_STREAM_SLICE cold neurons (2560) | GPU | VRAM: see the table below |

Where the GPU reads the last 2560 cold neurons from:

| Context | Source | Cost |
|---|---|---|
| All KV positions below 38,434 | The unused tail of the KV ring. The packets of all 64 layers (944 MB) are copied there once. | No per-step copy, no host RAM reads |
| Longer | Three VRAM buffers that a copy engine fills from pinned host RAM, two layers ahead (about 26 GB/s over PCIe) | The copy shares the DDR5 bandwidth with the CPU cores |

The engine changes the source only between steps and prefill batches, because a KV write in an attention layer would overwrite packets that later layers of the same step read. Both sources hold the same packets for the same kernel, so the results are bit-identical (`test_engine_stream_cache`). `EngineOptions::stream_cache = false` always uses the copy buffers.

Each core's partial goes to the GPU as soon as that core is done. A token's sum does not depend on its batch companions: the CPU sums fixed tiles and the GPU fixed neuron groups, in a fixed order. Decode attention over the VRAM window runs on tensor cores (fp16 K/V tiles, fp32 sums, as prefill) with a fixed split length per cache, for the same reason.

## Long context

**The current speed numbers are in [benchmarks.md](benchmarks.md#long-context-speed-at-head).** At the shipped defaults (`--kv-window 65536 --kv-sparse-budget 2048`) decode at a 245k-token prompt is about 20 tok/s. The measurements below are older. They use other flags and other commits, so they are not the speed of the server today. Do not compare them with the benchmarks page.

| Measurement below | Date | Flags | Commit |
|---|---|---|---|
| Whole-prompt run, 261,976 tokens: decode 2.54 tok/s | 2026-11-09 | `--kv-window 8192`, exact attention, dense FFN | not recorded |
| Q4_K decode at 229k depth: 7.5 tok/s | 2026-11-09 | `--kv-window 65536 --prefill-batch 2048`, exact attention, bf16 CPU kernel | not recorded |
| [benchmarks.md](benchmarks.md#decode-tokens-per-second): 19.1 tok/s at 245k | 2026-11-11 | defaults (window 65536, sparse budget 2048) | `cafd485` |

The gap between 2.54 and 19.1 tok/s comes from several changes at once (a larger VRAM window, sparse attention over the old positions, and later kernel work). No run changed one flag at a time, so this page does not give a share for each.

Measured on 2026-11-09 with `--kv-window 8192`, exact attention and a dense FFN. The prompt had 261,976 tokens. A codename sat at position 0 and a question about it sat at the end.

| Measure | Result |
|---|---|
| Prefill, first 4k tokens | about 930 tokens per second |
| Prefill, about 24k tokens | about 850 tokens per second |
| Prefill, whole prompt | 697.9 s, 375 tokens per second on average |
| Decode at 262k depth | 2.54 tokens per second (168 tokens in 66 s) |
| Decode at 4k depth | about 10 tokens per second |
| Needle at position 0 | Found. The answer was `amber-falcon-4417`. |

Both slowdowns come from compute, not from memory or PCIe. `bench_depth` measures one attention layer on fake KV data at 262k depth.

| Part | Measure | Result |
|---|---|---|
| Decode, CPU cold attention (bf16 kernel) | Raw read speed of the 8 workers | 60 GB/s, 9.3 ms per layer |
| | 1 token | 13.8 ms per layer |
| | 4 tokens (one verify pass, `N_SPEC_DRAFT` 4) | 23.8 ms per layer, 24 GB/s |
| Prefill, GPU attention, 512 tokens | PCIe copy of the cold range | 26.7 GB/s, 21 ms per layer |
| | Whole call | 104 ms per layer, about 32 TFLOPs |

- **Decode.** The scan reads the same bytes for 1 and 4 tokens, but 4 tokens take 1.7 times longer. So the workers are still limited by per-query work, not by RAM. The kernel tiles the scores (2 queries x 8 positions) and P*V (6 queries x 64 dims) in registers and uses `vdpbf16ps`. The older scalar-reduce fp32 kernel took 45.4 ms per layer for 4 tokens.
- **Prefill.** The copy is hidden behind the kernel. The attention kernel is 99.9% of GPU time in the nsys trace. Its cost per token grows with depth. A model of 3.25 ms per token at 262k depth, plus 1.07 ms per token for the rest, predicts 708 s. The run took 698 s.

Decode at 229k depth, measured on 2026-11-09 with Q4_K, `--kv-window 65536 --prefill-batch 2048`, a 229,356-token prompt and 600 output tokens:

| CPU cold attention kernel | Decode | Tokens per step |
|---|---|---|
| fp32, one reduce per query and position | 4.2 tokens per second | 3.14 |
| fp32, register tiles | 6.1 tokens per second | 3.14 |
| bf16, register tiles (current) | 7.5 tokens per second | 3.03 |

The measure was one run of one prompt. The speed numbers are not repeated runs.

## Sparse cold attention

`--kv-sparse-budget N` makes decode at depth faster and gives approximate attention over the cold range. The VRAM window stays exact. Measured on 2026-11-09 with `eval_nll` (Q4_K, window 65536, 131,072-token prefill, 1,024 scored tokens in each of 4 documents, against exact attention):

| Config | Scoring speed | NLL shift (prose and code) | Same top-1 (prose / code) |
|---|---|---|---|
| Exact, window 32768 (noise floor) | 14.6 tokens per second | +0.0005 ± 0.0013 | 97% / 99.9% |
| Exact, window 65536 (baseline) | 18.7 tokens per second | — | — |
| Budget 1024 | 32.7 tokens per second | −0.0007 ± 0.0024 | 93–94% / 99.8% |
| Budget 2048 | 33.0 tokens per second | −0.0029 ± 0.0022 | 94–95% / 99.7% |

The mean NLL does not change. Near-tie tokens flip about twice as often as between two exact configurations. Text that copies random strings (hex hashes) changes most. Long-context tasks with budget 2048 (Q4_K, window 32768, greedy, thinking off, one run each):

| Task | Prompt | Budget 2048 | Exact |
|---|---|---|---|
| Needle at 25% depth | 230,117 tokens | Pass | Not run |
| Needle at 25% depth | 112,555 tokens | Pass | Not run |
| Multi-key needle (4 keys) | 112,609 tokens | Pass | Not run |
| Multi-value needle (4 values) | about 112k tokens | Pass, 4 of 4 | Not run |
| Variable tracking (5-step chain) | about 112k tokens | Fail, 2 of 5 | Fail, the same 2 of 5 |
| 10 most common words in a list | about 107k tokens | Pass, 10 of 10 | Not run |

The variable-tracking failure is the model's: exact attention gives the same answer.

## Quality

The DeltaNet recurrence decays the state before the delta rule reads it, as the model does: `v_pred = (alpha * S) . k`, then `S = alpha * S + beta * k * (v - v_pred)`. Until 2026-11-10 both paths read the undecayed state; the fix lowered the NLL by 0.018 ± 0.007 nats/token (eval_nll, 4096-token prefill, 2048 scored tokens).

The engine computes every FFN neuron, like llama.cpp. The FFN does not skip neurons.

A token's result does not depend on the draft tokens in its speculative batch. The CPU adds the neurons in fixed tiles of 16. `batch_independence_case` in `tests/test_cold_ffn_kernel.cpp` checks this bit for bit. `test_engine_no_mtp` checks that greedy output with MTP is the same as without MTP.

## Tests

```
cd build && ctest
```

`test_engine_continuation` needs the GPU and the weights. The other tests run without a GPU.
