# Benchmarks

This page gives the evidence for the claims in the README: how close the engine is to the BF16 model, how fast it is, and what it costs. Every engine number has its commit and sample size. The fidelity, MTP and task-eval sections give the exact commands (IFEval, GSM8K and MMLU-Pro). The speed and retrieval sections describe the method; their clients were one-off scripts and are not in the repository, so these runs cannot be run again from this repository. The robustness client (`tools/soak_client.py`, see [Robustness](#robustness)) the long-context quality client (`tools/longctx_client.py`, see [Long-context quality](#long-context-quality-needle-test-with-the-committed-client)) and the tool-call client (`tools/toolcall_client.py`, see [Tool calling](#tool-calling-committed-client)) are in the repository. The per-run results of the speed, retrieval and robustness runs are in [`docs/data/`](data/), one line for each request. The large fidelity files (for example the 53 MB BF16 reference of the short-context run) are not in the repository.

All results are from one machine:

| Item | Value |
|---|---|
| GPU | RTX 4070 Ti SUPER, 16 GB, driver 615.71.10, CUDA 13.4 |
| CPU | Ryzen 7 7800X3D (8 cores, AVX-512) |
| RAM | 64 GB DDR5 (DIMM speed and channel count not recorded) |
| OS | Linux 7.0.0-42, g++ 15.2 |
| Engine | commit `17cde21` (fidelity), `cafd485` (speed, MTP), `3b5e608` (task evals, retrieval, robustness), `dcc2828` (long-context speed at HEAD, smoke runs) |
| llama.cpp | commit `372dc5ca1`, CUDA build |
| Model | Qwen3.8-27B, BF16 safetensors from Hugging Face; GGUFs converted from the same weights |

The machine was idle during the runs: no VM, no other GPU program.

## Summary

| Question | Answer |
|---|---|
| Does the engine compute the same model? | Mostly, on English text (wikitext-2 is the only text used). The engine (Q4_K) agrees with BF16 on the top token 92.0% of the time (KL 0.029). llama.cpp Q4_K_M agrees 93.9% (KL 0.019). See [Known gaps](#known-gaps). |
| Does quality hold at long context? | Mostly. Top-1 agreement stays at about 92% and KL at about 0.02 from 8k to 258k (KL 0.0200 at 8k, 0.0207 at 32k, 0.0244 at 128k, 0.0221 at 258k). The rise from 8k to 128k also happens with exact attention (0.0242 at 128k), so sparse attention does not cause it; at 258k sparse and exact attention are equal within the noise (0.0221 and 0.0216). Each depth scores different text, so part of the trend can be a text effect. This test is weak for long-range retrieval: the scored 2,048 tokens continue the same text, so nearby tokens decide most of them. Only the needle tests check distant tokens: the first finds 15 of 15 needles up to 240k tokens, and the second (random codes, a distractor and a multi-needle case, committed client) passes 21 of 21 cases at about 30k, 128k and 250k tokens (one sample per cell). |
| Is the server stable? | 989 mixed requests (698 client records) in 60 minutes with 0 errors, no VRAM growth, and correct 400 answers for bad input. RSS grew 43 MiB in the first 36 minutes and then stayed flat. |
| Does MTP speculation change the output? | No measurable change: a chi-square test of 3000 samples per mode (one prompt, tokens 1 to 3) gives p = 0.17 to 0.75 (Q4_K build), and greedy output with MTP on is equal to MTP off for 7 prompts and 2,100 tokens each, with 813 rejected drafts. Limit: the power of this test is not measured (no run with a deliberately wrong verifier), so a small change could pass. See [MTP](#mtp-speculative-sampling). |
| How fast is it? | Decode at 4k context: 35.4 tok/s. llama.cpp Q4_K_M on the same machine and context: 5.6 tok/s (12.9 with a 40k context). At 245k: 19.1 against 2.2 tok/s. Two cautions: the engine uses MTP speculation and llama.cpp does not (see [Speed](#speed)); and the engine is less accurate than llama.cpp Q4_K_M, so the pair is not at equal quality. The client scripts are not in the repository, so the speed runs cannot be run again; the per-run data is in [`docs/data/`](data/). |

## Fidelity against BF16

### Method

The reference is llama.cpp running the BF16 GGUF (CPU, with 8 layers on the GPU, and 12 at depth 258,048), through `tools/ref_logprobs.cpp`. It scores every token of a public text teacher-forced and writes its top 32 tokens with their log-probabilities. `eval_nll --reference` then runs the engine's real decode path (`Engine::score`: the same kernels, CPU split and MTP batch as generation) on the same tokens and reads the engine's log-probabilities at the reference's top 32 ids.

| Metric | Meaning |
|---|---|
| Top-1 agreement | Share of positions where the engine's most likely token is the reference's. The ± is a 95% interval (binomial, 1.96 standard errors). |
| KL | KL(BF16 ‖ engine) over the reference's top 32 tokens plus one bucket for the rest of the vocabulary. Merging tokens can only lower a KL divergence, so this is a lower bound of the true KL. The ± is one standard error. |
| NLL shift | Mean change in the log-probability of the real next token, in nats per token, with its standard error. Positive is worse. The ± is one standard error. |

In the tables below, the ± has two meanings. The ± on top-1 agreement is a 95% interval. The ± on KL and on NLL shift is one standard error. Each table header says which.

Text: the wikitext-2 raw test set (sha256 `173c87a5…dd08`, from the llama.cpp CI mirror). Both tokenizers give the same tokens; the comparison stops if one token differs.

### Short context: 60 articles, 110,160 tokens

Each article is one document, scored from position 2 to the end of the article, at most position 2047. 40 of the 60 articles reach position 2047 (2,046 scored positions each). The other 20 are shorter; the shortest has 621 scored positions (2,560 characters). So the total is 110,160 and not 60 × 2,046 = 122,760.

| Run vs BF16 | Weights | Top-1 agreement (± 95%) | KL mean (± SE) | KL p99 | NLL shift (± SE) |
|---|---|---|---|---|---|
| engine Q4_K | Q4_K on every matrix | 92.01% ± 0.16 | 0.0289 ± 0.0005 | 0.283 | +0.0283 ± 0.0010 |
| llama.cpp Q4_K_M | Q4_K, 67 tensors Q6_K (4.92 bpw) | 93.92% ± 0.14 | 0.0186 ± 0.0004 | 0.186 | +0.0120 ± 0.0007 |
| llama.cpp Q4_K, `--pure` (control) | Q4_K on all 506 converted tensors, output and embedding included (4.50 bpw) | 92.25% ± 0.16 | 0.0264 ± 0.0004 | 0.248 | +0.0178 ± 0.0009 |

The 67 Q6_K tensors of Q4_K_M, from its quantize log (`eval-data/runs/quantize_q4km.log`): `output.weight`, 24 `attn_qkv`, 9 `attn_v` and 33 `ffn_down`. An earlier version of this page said 42; that number did not match the log.

The control row tests the claim that the gap comes from the single-format design. It is the same llama.cpp quantizer with every tensor at Q4_K. Compare the three rows:

| Step | Top-1 | KL | NLL shift |
|---|---|---|---|
| Engine Q4_K to llama.cpp pure Q4_K (same format, other quantizer and runtime) | +0.24 points | −0.0025 | −0.0105 |
| llama.cpp pure Q4_K to Q4_K_M (67 tensors at Q6_K) | +1.67 points | −0.0078 | −0.0058 |
| Engine Q4_K to Q4_K_M (the whole gap) | +1.91 points | −0.0103 | −0.0163 |

The Q6_K tensors give most of the top-1 gap (87%) and of the KL gap (76%), but only 36% of the NLL-shift gap. The engine is still worse than pure Q4_K in KL (0.0289 against 0.0264) and clearly worse in NLL shift (+0.0283 ± 0.0010 against +0.0178 ± 0.0009). So the single-format design explains most of the KL and top-1 gap, and not all of it. What explains the rest is not tested here. The three rows use the same tokens, but the errors are not paired in these ± values, so they are not a significance test of each step. The control differs from the engine in more than the quantizer: llama.cpp also quantizes the embedding table to Q4_K (the engine keeps it in BF16), and the two runtimes round the activations in their own way. Data: [q4k_pure_control.txt](data/q4k_pure_control.txt).

How the llama.cpp files were made, with llama.cpp commit `372dc5ca1` and 8 threads. No file used an importance matrix (imatrix): the Q4_K_M log has no imatrix line, and none of the three quantized GGUF headers holds a `quantize.imatrix` key, which `llama-quantize` writes when it reads an imatrix. The engine quantizer uses no imatrix either.

```sh
llama-quantize qwen38-27b-bf16.gguf qwen38-27b-q4km.gguf Q4_K_M 8           # log: eval-data/runs/quantize_q4km.log
llama-quantize --pure qwen38-27b-bf16.gguf qwen38-27b-q4k-pure.gguf Q4_K 8  # log: eval-data/fidelity/q4k-pure/quantize.log
```

The Q5_K file (`qwen38-27b-q5k.gguf`) was made earlier with `llama-quantize` and the type Q5_K. Its quantize log was not kept, so its exact command line is not recorded.

A few positions have a very large KL. Counted from `eval-data/runs/short_q4k.tsv` and `short_llq4km.tsv` against `short_bf16.tsv` (110,160 positions):

| Set of positions | Engine | llama.cpp | In both |
|---|---|---|---|
| KL at least 13 nats | 4 | 4 | 3 |
| KL at least 10 nats | 8 | 6 | 4 |
| The 100 largest KL | 100 | 100 | 44 |

The largest KL is 17.4 nats for the engine and 15.4 for llama.cpp. Most of the largest positions are in both runs, so they come from the quantization. Some are in one run only (for example, 4 of the 8 engine positions above 10 nats), and this check does not say why.

### Long context: 2,048 tokens after a long prefix

The whole test set is one document. The engine prefills the first N tokens, then scores the next 2,048. The BF16 reference holds the full context in its KV cache (f16), up to 260,096 tokens.

| Depth | Top-1 (± 95%) | KL (± SE) | NLL shift (± SE) |
|---|---|---|---|
| 8k | 93.85% ± 1.04 | 0.0200 ± 0.0010 | +0.0148 ± 0.0058 |
| 32k | 91.85% ± 1.19 | 0.0207 ± 0.0008 | +0.0146 ± 0.0062 |
| 128k | 93.46% ± 1.07 | 0.0244 ± 0.0016 | +0.0218 ± 0.0057 |
| 258k | 91.75% ± 1.19 | 0.0221 ± 0.0014 | +0.0159 ± 0.0057 |

These runs use the server defaults: KV window 65,536 in VRAM, int8 KV, and sparse attention over older positions (`--kv-sparse-budget 2048`, the same flag in the server and in `eval_nll`). So the 128k and 258k rows include the cost of the int8 KV cache, the CPU attention and the sparse attention. These rows are 2,048 tokens of one long text, so do not compare them with the short-context table above, which is 110k tokens of 60 short texts.

The same depths with exact attention over every old position (`--kv-sparse-budget 0`) show what the sparse attention costs:

| Depth | KL, sparse (default) (± SE) | KL, exact (± SE) | Top-1, sparse | Top-1, exact | Scoring speed, sparse / exact |
|---|---|---|---|---|---|
| 128k | 0.0244 ± 0.0016 | 0.0242 ± 0.0015 | 93.46% | 93.21% | 41.7 / 23.1 tok/s |
| 258k | 0.0221 ± 0.0014 | 0.0216 ± 0.0018 | 91.75% | 92.82% | 33.1 / 10.4 tok/s |

The sparse attention costs no measurable KL at 128k or 258k, and at 258k it triples the scoring speed. The top-1 agreement at 258k is 1.1 points lower with sparse attention, which is inside the interval. The scoring speed is teacher-forced (every draft slot holds a true token), so it is higher than generation speed. The speed tables below use the sparse default.

### Long-context retrieval

A check in the style of RULER `niah_multikey`: 4 sentences "The special magic number for KEY is NNNNNNN." are put in wikitext-2 text; the question asks for one key. The target is at 0, 25, 50, 75 or 100% of the text; the other 3 are at random places. Server defaults, thinking off.

| Prompt tokens | Found (of 5 depths) | A distractor's number given | Time per request |
|---|---|---|---|
| 33,548 | 5 | 0 | 17 s |
| 130,731 | 5 | 0 | 111 s |
| 239,648 | 5 | 0 | 295 s |

This is a small check (15 requests), not a full RULER run. Per-request data: [needle.jsonl](data/needle.jsonl).

### The full context limit

The deepest earlier runs used prompts of 244,581 tokens (speed), 239,648 tokens (retrieval) and 258,048 tokens (fidelity). The server accepts at most 262,141 prompt tokens (`max_prompt_tokens` is 262,144 minus 3). This run sent a prompt of exactly that size, with the shipped defaults, thinking off, temperature 0, commit `b1d6c8b` (the engine source is the same as at `9a0fa24`). The prompt is the retrieval prompt: the sentence "The special magic number for the vault is 4821937." at the start, wikitext-2 text, and the question at the end. A one-character tag at the start stops prefix reuse. Raw data, the client and the server log: `eval-data/ctx262k/run1/`.

| Request | Prompt tokens | Prefill | Output |
|---|---|---|---|
| At the limit, `max_tokens` 16 | 262,141 (the server log says `cached 0`) | 342.5 s (766 tok/s) to the first token | `4821`, 4 tokens, then `done length (context full)` |
| Near the limit, `max_tokens` 256 | 261,773 (`cached 0`) | 341.6 s (767 tok/s) | 256 tokens, the first line is `4821937` (the right number); decode 17.7 tok/s by the client, 17.4 by the server (2.21 tokens per step, 40% of drafts accepted) |

So the full context works: the engine prefilled 262,141 tokens and found the needle at position 0 (the 4 output tokens at the limit are the first four digits; the model had no more room). Two limits to know:

- At 262,141 prompt tokens the context has room for only a few output tokens. The first run stopped after 4 tokens, and an earlier attempt that reused a cached prefix stopped after 2 tokens (`48`). A request needs prompt tokens plus output tokens to fit in 262,144. A usable answer needs a shorter prompt. The decode speed at the limit is not measured: 4 tokens came in one step. The second request (261,773 tokens, 256 output tokens) gives the decode speed at 262k depth.
- This is one request of each kind, so no spread is given. The prefill speed is equal to the 801 tok/s at 244.6k above, within 5%; the prefill speed averages over the whole prompt, and the cost per token grows with depth.

An earlier attempt at the same prompt reused a cached prefix of 186,368 tokens, because cancelled probe requests had left their state. Its time to first token (148 s) is not a prefill time and is not used. The tag was changed for the runs above; the first request of each shows `cache MISS`.

### Long-context quality (needle test with the committed client)

Date: 2026-11-12. Engine source at `e466ff2` (the last commit that changed `src/`, `include/` or `CMakeLists.txt`); repo at `8eb371c` plus the client in this change. Q4_K build, server defaults (`--kv-window 65536`, `--kv-sparse-budget 2048`), started with `--reasoning low`; the client sends `enable_thinking: false`, so no request used thinking. Sampling is the model card instruct mode, sent by the client in each request: temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5, seed 1. The GPU was idle before the run.

The earlier retrieval check above (15 requests) and the full-context run measure the same thing, but their clients are not in the repository. This run uses `tools/longctx_client.py`, which is. Its tests run without a GPU (`ctest -R test_longctx_client`).

Method:

- Filler: the real text of `wiki.test.raw` and `wiki.valid.raw` (wikitext-2). A random window for each case. No network.
- Needle: one line, "The access code for the KEY is XXXX-XXXX-XXXX." The key is two words (adjective and noun). The code is 12 random characters from an alphabet with no `0`, `1`, `I`, `L`, `O`. The code is not in the filler (checked), so the model cannot guess it.
- The question is at the end of the prompt: "What is the access code for the KEY? Answer with the code only." Each prompt starts with a different id line, so the server never reuses a cached prefix (the server log shows `cached 0` for all 21 requests).
- Score: the answer, after removal of white space, quotes, backticks, bold marks and periods, must be equal to the code. An answer with extra words is a fail. A code of another needle in the answer is a fail.
- Cases for each length: 5 depths (0, 25, 50, 75, 100% of the text), 1 distractor case, 1 multi-needle case.
  - Distractor: three needles with the same first key word (at 25, 50 and 75%). The question asks for the middle one. The other two codes are distractors.
  - Multi: three needles with other keys at 25, 50 and 75%. One question asks for all three. All three codes must be right.
- The client measures the characters for each token from the previous answer, so the real prompt length is near the target but not equal to it.

Result: **21 of 21 cases passed.** No server error, no `length` stop. The server log has 21 `done stop` lines and no error or warning line.

| Target | Prompt tokens (real) | Depth 0 | 25 | 50 | 75 | 100 | Distractor (50) | Multi (3 codes) | Time per request |
|---|---|---|---|---|---|---|---|---|---|
| 32k | 29,716 to 32,836 | pass | pass | pass | pass | pass | pass | pass | 15 to 17 s |
| 128k | 124,716 to 132,175 | pass | pass | pass | pass | pass | pass | pass | 104 to 113 s |
| 250k | 249,365 to 253,710 | pass | pass | pass | pass | pass | pass | pass | 317 to 325 s |
| Total | | 3 of 3 | 3 of 3 | 3 of 3 | 3 of 3 | 3 of 3 | 3 of 3 | 3 of 3 | |

Wall-clock: 51.6 minutes for the 21 requests (20:12 to 21:03 on 2026-11-12). The server start time was not measured. At 250k tokens the server log shows prefill at 790 to 792 tok/s, as in the speed runs above (801 tok/s at 244.6k). The answers were short (9 to 48 output tokens).

What this result says and does not say:

- It says: with the shipped defaults, the Q4_K engine reads a 12-character random code from any of 5 depths in prompts of about 30k, 128k and 250k tokens, with thinking off and model-card sampling, and it does not take the code of a similar key. The 32k prompts fit in the 65,536-token VRAM window. The 128k and 250k prompts use the CPU cold attention with the sparse budget of 2,048 positions, so this run covers the sparse path at depth. It is the quality counterpart of the speed numbers in this page: the speed runs show that the long prompts run, and this run shows that the answer is right.
- It does not say: that the model reasons well at depth. One needle among unrelated text is the easy case for retrieval. The earlier variable-tracking test (5-step chain, about 112k tokens) failed with exact attention and with the sparse budget alike, and this run does not repeat it. The filler is one kind of text (English encyclopedia articles). There is one sample for each cell, so 7 of 7 for a length has a lower 95% bound (Wilson) of about 65%, and 21 of 21 of about 84%. A deliberate fault was not injected to show that the check fails on a broken engine; the unit tests show only that the scorer rejects wrong answers.
- The sampling is not greedy (temperature 0.7 and presence penalty 1.5 from the card). The penalty could in theory hurt the copy of a code. It did not in these 21 cases.

Raw data (git ignores it): `eval-data/longctx/run1/` has `client/results.jsonl` (one record per case with the prompt SHA-256, the seed, the wanted and distractor codes, the answer, the token count and the time), `client.out`, `server.log` and `start.txt`. The prompts are not saved; the same command with the same text files and seed builds the same prompt up to the measured characters-per-token ratio, which depends on the previous answer.

```sh
make server
./bin/qwen38_server --port 8338 --reasoning low 2> eval-data/longctx/run1/server.log &
python3 -I tools/longctx_client.py http://127.0.0.1:8338 eval-data/longctx/run1/client \
  eval-data/wikitext-2-raw/wiki.test.raw eval-data/wikitext-2-raw/wiki.valid.raw
pkill -x qwen38_server
```

### Commands

```sh
# llama.cpp reference tool (needs a built llama.cpp checkout)
LLAMA_CPP_DIR=/path/to/llama.cpp make all

# short context: one file per article, BF16 reference, then the engine
./bin/ref_logprobs qwen38-27b-bf16.gguf bf16.tsv articles/*.txt --prefill 2 --max-tokens 2048 --gpu-layers 8
./bin/eval_nll q4k.tsv articles/*.txt --prefill 2 --max-tokens 2048 --reference bf16.tsv
./bin/ref_logprobs qwen38-27b-q4km.gguf llq4km.tsv articles/*.txt --prefill 2 --max-tokens 2048 --gpu-layers 30 --reference bf16.tsv

# depth D: prefill D, score the next 2,048 tokens (max-tokens = D + 2048)
# D = 8192
./bin/ref_logprobs qwen38-27b-bf16.gguf bf16_8192.tsv wiki.test.raw --prefill 8192 --max-tokens 10240 --gpu-layers 8
./bin/eval_nll q4k_8192.tsv wiki.test.raw --prefill 8192 --max-tokens 10240 --reference bf16_8192.tsv
# D = 32768
./bin/ref_logprobs qwen38-27b-bf16.gguf bf16_32768.tsv wiki.test.raw --prefill 32768 --max-tokens 34816 --gpu-layers 8
./bin/eval_nll q4k_32768.tsv wiki.test.raw --prefill 32768 --max-tokens 34816 --reference bf16_32768.tsv
# D = 131072
./bin/ref_logprobs qwen38-27b-bf16.gguf bf16_131072.tsv wiki.test.raw --prefill 131072 --max-tokens 133120 --gpu-layers 8
./bin/eval_nll q4k_131072.tsv wiki.test.raw --prefill 131072 --max-tokens 133120 --reference bf16_131072.tsv
# D = 258048
./bin/ref_logprobs qwen38-27b-bf16.gguf bf16_258048.tsv wiki.test.raw --prefill 258048 --max-tokens 260096 --gpu-layers 12
./bin/eval_nll q4k_258048.tsv wiki.test.raw --prefill 258048 --max-tokens 260096 --reference bf16_258048.tsv
```

The articles are the test set split at its top-level headings (` = Title = `); 60 have more than 2,000 characters.

## Tool calling (committed client)

Date: 2026-11-12. Engine source at `e466ff2` (the last commit that changed `src/`, `include/` or `CMakeLists.txt`); repo at `41c0ac1` plus the client in this change. Q4_K build, server defaults, started with `--reasoning low`; the client sends `enable_thinking: false`, so no request used thinking. Sampling is the model card instruct mode, sent by the client in each request: temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5. Seeds 1, 2 and 3 (`--repeats 3`). The GPU was idle before the run.

Client: `tools/toolcall_client.py` (standard library only). Its tests run without a GPU (`ctest -R test_toolcall_client`, 44 tests). It sends `POST /v1/chat/completions`, with the tools in the request, and scores by structure:

- A call must name a declared tool. Its `arguments` must be a JSON object text that passes a by-hand schema check (type, enum, required, nested properties, items, minimum, maximum, minItems, `additionalProperties: false`). Integer is not a string, a float or a bool; the check is strict.
- Then a per-case check compares the values that the prompt gave (for example the exact text, a path with backslashes, `"02134"` as a string, `false` as a boolean).
- A "no call" case passes when the answer has text, no tool call, no raw call markup in the text, and `finish_reason` `stop`.
- A follow-up case sends a `tool` result back. The answer passes when it has no new tool call and contains the value of the tool result (a plain substring test, for example `14.6`).
- A rejection case sends a request that the server must refuse. It passes on HTTP 400 with an `error.message`, and a plain request after it must still work.
- `finish_reason` must be `tool_calls` when there are calls. Call ids must not repeat. A stream must end with `[DONE]` and have one `finish_reason`.

There are 39 cases: 30 that generate (24 non-streaming, 6 streaming) and 9 rejections. The 30 generating cases ran 3 times each (90 requests), the rejections once (9 requests): 99 results.

Result: **93 of 99 results passed.** 84 of 90 generating results and 9 of 9 rejections. No server error. The server log has 109 requests received (99 results, 1 start check, 9 plain requests after the rejections), 100 `done` lines, 9 `rejected` lines (HTTP 400, each with the matching message, for example `tool_choice must be 'auto' or 'none'`), no line with error or warning. The 90 generating requests took 91.7 s in total (about 1 s each).

| Group | Cases | Results passed | Note |
|---|---|---|---|
| Single call (string, enum, integer, `"02134"` as string, boolean, number) | 6 | 16 of 18 | Both fails are `set_flag`, see failure 1 |
| Tool choice among several (5 tools declared) | 3 | 9 of 9 | |
| Nested object, array of objects, array of strings, integer | 2 | 6 of 6 | |
| Escapes: unicode, quotes, backslash, newline, call markup in a value | 5 | 11 of 15 | Quotes 2 of 3 (failure 3), call markup 0 of 3 (failure 2) |
| `tool_choice` `auto` and `none` | 2 | 6 of 6 | `none` gave text and no call |
| No tool needed | 2 | 6 of 6 | |
| Parallel calls (two cities; stock price and timer) | 2 | 6 of 6 | Two calls with distinct ids each time |
| Tool result follow-up (one result; two results) | 2 | 6 of 6 | |
| Streaming (call, nested call, parallel calls, `none`, no tool, follow-up) | 6 | 18 of 18 | The server sends each call whole in one delta, with an `index` |
| Rejections in `docs/server.md` (`tool_choice` `required`; named function; named function with `stream`; non-function tool) | 4 | 4 of 4 | |
| Rejections from the server code, not in `docs/server.md` (function tool without name, `tools` not an array, history arguments not JSON, not an object, a number) | 5 | 5 of 5 | |

Failures (6 results, 3 causes). Raw data: `eval-data/toolcall/run1/client/results.jsonl`.

1. `set_flag`, "Turn the feature flag dark_mode off.", seeds 1 and 3: the server returned `"enabled":"False"` (a string), so the schema check failed (`expected boolean`). Seed 2 gave `false`. **Cause: engine parser.** `convert_value` in `src/chat/output_parser.cpp` reads a value that the schema does not mark as a string with `Json::parse`. The text `False` (Python spelling) is not JSON, so the parse fails and the function returns the raw text as a string. The model wrote `False`; the server passed a wrong type to the client. The same path would break `True` and `None` for `null`. Regression-test idea for `tests/test_output_parser.cpp`: a `<parameter=enabled>False</parameter>` block with a schema of type `boolean` must give `false` (and `True` must give `true`). This task did not change engine code. I did not log the raw model text; the cause follows from the code and from the output (a string `"False"` for a boolean property).
2. Call markup in a value (`a </parameter> b <tool_call> c`, 3 of 3 failed): the server returned `"text":"a "`, with no error. The text ends at the first `</parameter>`. This follows from the Qwen call format (a value ends at `</parameter>`), so the parser cannot tell a literal tag from the end tag. The effect is silent data loss, not a 400. This is a case that I made hard on purpose. A real prompt rarely has this string, but a coding agent that writes XML-like files can.
3. Quotes (`She said "stop" and left, it's 'fine'.`, seed 2): the model refused with text ("I'm not able to send that message ...") and made no call. The other two seeds passed. **Cause: model behavior** (a refusal of a harmless message; the text had a quote of the word "stop"). The server log shows a normal `done stop`. This is not an engine fault.

What this result says and does not say:

- It says: with the shipped defaults, the Q4_K engine and its parser give a call that fits the declared schema in 84 of 90 generating results, on these 30 prompts, and the two server-side faults are the `False` spelling and a literal `</parameter>`. The documented 400 rejections work, and the server stays up after each. The `tool_choice` `none` and the no-tool prompts gave no call. A tool result sent back is used in the answer.
- It does not say: that tool calling is good in an agent loop. These are single-turn or one-step cases with at most 9 tools, short prompts (at most 646 tokens) and one clear intended call; nothing tests a long chain of calls, a long context, tools with large or ambiguous descriptions, or recovery after a tool error. The follow-up check is a substring test of one value; it does not judge if the answer is good. With thinking on (the card default is `xhigh`) the behavior may differ: not tested.
- Sample size: 3 seeds for each case, so a case that passes 3 of 3 can still fail often (95% lower bound for 3 of 3 is about 44%). The group results have 18 results at most (Wilson 95% lower bound for 18 of 18: 82%). 84 of 90 has an interval of 86% to 97% for these prompts, not for tool use in general.
- `tool_choice` as a named function is a documented 400, so forced calls are not possible. A client that needs a forced call cannot get one from this server.

```sh
make server
mkdir -p eval-data/toolcall/run1
./bin/qwen38_server --port 8338 --reasoning low 2> eval-data/toolcall/run1/server.log &
python3 -I tools/toolcall_client.py http://127.0.0.1:8338 eval-data/toolcall/run1/client --repeats 3
pkill -x qwen38_server
```

### Tool calling, run 2 (after the parser fixes)

Date: 2026-11-13. Engine source at `aa2d823` (HEAD `10f3cb2` changed only `Makefile` and a test). Same client, same 39 cases, seeds 1, 2 and 3, same server flags (defaults and `--reasoning low`) as run 1. The GPU was idle before the run. Data: `eval-data/toolcall/run2/` (git ignores it). The run repeats run 1 after two fixes: `582397b` (#42, `True`/`False`/`None`) and `aa2d823` (#43, a literal `</parameter>` stays in the value).

Result: **95 of 99 results passed** (run 1: 93 of 99). No server error. The server log has 109 requests received, 100 `done` lines, 9 `rejected` lines, no line with error or warning (the same counts as run 1). The 90 generating requests took 91.7 s (run 1: 91.7 s).

| Group | Run 1 | Run 2 |
|---|---|---|
| Single call | 16 of 18 | 18 of 18 |
| Tool choice among several | 9 of 9 | 9 of 9 |
| Nested object, array | 6 of 6 | 6 of 6 |
| Escapes | 11 of 15 | 11 of 15 |
| `tool_choice` `auto` and `none` | 6 of 6 | 6 of 6 |
| No tool needed | 6 of 6 | 6 of 6 |
| Parallel calls | 6 of 6 | 6 of 6 |
| Tool result follow-up | 6 of 6 | 6 of 6 |
| Streaming | 18 of 18 | 18 of 18 |
| Rejections in `docs/server.md` | 4 of 4 | 4 of 4 |
| Rejections from the server code | 5 of 5 | 5 of 5 |
| Total | 93 of 99 | 95 of 99 |

What changed:

- **Fixed: `set_flag` booleans.** `flag-boolean` passed 3 of 3 (run 1: 2 of 3 failed with `"False"`).
- **Fixed in the engine: literal `</parameter>`.** In `escape-call-markup` the server now returns `a </parameter> b  c` and not `a `. The case still fails 3 of 3, for a different cause (next point).
- **New failure: none.** The 4 failing results are the 3 results of `escape-call-markup` and 1 result of `escape-quotes`; both cases failed in run 1 too.
- **`escape-call-markup`, new cause: the model.** I replayed seed 1 with a temporary print of each token id before the parser (the print was removed; `src/` is unchanged). The model wrote `a`, ` </`, `parameter`, `>`, ` b`, ` `, ` c`. It did not write the token `<tool_call>` (id 248058) that was in the prompt text. The parser has no part in this: the output has two spaces between `b` and `c` because the model skipped the token. So the case cannot pass with this model, and the server does not lose data any more. The client does not tell the two causes apart.
- **`escape-quotes` seed 2: same model refusal as run 1** ("I'm not able to send that message ..."), same seed, same result. It did not flip. Other seeds pass. It is a model behavior with sampling noise, so it may flip in another run.

Limits of run 2: the same as run 1 (short single-step cases, thinking off, 3 seeds). Seeds 1 to 3 are fixed, so a repeat of the same seed on the same build is a repeat, not a new sample. The 2 fixed results are 2 results; the `</parameter>` fix is also covered by the unit tests in `tests/test_output_parser.cpp`.


### Tool calling, run 3 (case `escape-call-markup` rewritten)

Date: 2026-11-13. Engine source at `aa2d823` (HEAD `ffad530` changed only docs). History note: this section adds a result; the run 2 section is not changed. Same server flags (defaults and `--reasoning low`), same 39 cases, seeds 1, 2 and 3. The GPU was idle before the run. Data: `eval-data/toolcall/run3/` (git ignores it). The server log has no line with error or warning.

Why the case changed: in run 2 the prompt text had the literal `a </parameter> b <tool_call> c`. The model skipped the token `<tool_call>` when it copied the text (see run 2), so the case tested the model and could not pass. A case that cannot pass hides real regressions. The case keeps its purpose (a literal `</parameter>` in a value must reach the caller) and the check is as strict as before: the value must match exactly.

Prompt trials (seeds 1 to 3, one request each, data in `eval-data/toolcall/run3/trial-N/`):

| Variant | Text between `[[` and `]]` | Result |
|---|---|---|
| 1 (kept) | `a </parameter> b` | 3 of 3 |
| 2, 3 | not run | variant 1 passed 3 of 3 |

New case: `escape-call-markup` wants the text `a </parameter> b` exactly. The unit tests in `tests/test_output_parser.cpp` (#43) already cover the path from model text to the JSON arguments for this shape (`head </parameter> tail` and the 11 other shapes, with the real call end after them), so no unit test was added. The model-skips-a-control-token behavior is no longer tested; it is a model property, not an engine property.

Result: **98 of 99 results passed** (run 2: 95 of 99). No server error. The 90 generating requests took 91.4 s (run 2: 91.7 s).

| Case | Run 2 | Run 3 |
|---|---|---|
| `escape-call-markup` | 0 of 3 | 3 of 3 |
| `escape-quotes` | 2 of 3 | 2 of 3 (seed 2 is the same model refusal as in runs 1 and 2) |
| All other cases | same | same, all pass |
| Group "Escapes" | 11 of 15 | 14 of 15 |
| Total | 95 of 99 | 98 of 99 |

The cases are not the same in run 2 and run 3 for `escape-call-markup`, so the 3 new passes are not a gain of the engine. Limits: one fixed prompt, 3 fixed seeds, thinking off.


## MTP speculative sampling

The engine drafts 3 tokens with the model's MTP head and verifies them with speculative sampling: keep a draft with probability min(1, p/q), else sample from the residual max(p − q, 0). This keeps the output distribution exact in theory. Two checks test it:

| Check | What it does | Result |
|---|---|---|
| `tests/test_sampler.cpp` | 400,000 draws through `verify_draft` with a proposal that has a token outside the target and lacks one of the target's | Each output frequency is within 0.005 of the target; the acceptance rate is the expected 0.4 |
| `tools/check_mtp_sampling` | One fixed prompt ("My favourite animal is the", 5 tokens), 3000 full generations per mode (MTP on, MTP off), model-card sampling, the first 3 generated tokens only. Token 1 comes from the prefill logits; tokens 2 and 3 come from the first speculative step. Run: `./bin/check_mtp_sampling 3000` (19.5 min on the Q4_K build) | Two-sample chi-square p-values below |
| `tests/test_engine_no_mtp.cpp` | Greedy (temperature 0) decoding, MTP on against MTP off, 7 prompts (prose, code, numbers, a repeated pattern, German, arithmetic). For each prompt: 150 tokens, then a continuation of 150 more tokens after `prepare` of the prompt plus the first 150. 2,100 tokens per mode. Run: `./bin/test_engine_no_mtp` (3.3 min) | The token sequences are equal in 7 of 7 prompts (see below) |

| Tokens compared | Degrees of freedom | p |
|---|---|---|
| token 1 | 16 | 0.751 |
| token 2 | 15 | 0.226 |
| token 3 | 51 | 0.167 |
| tokens 1–3 together | 121 | 0.480 |

These values are from the run on the Q4_K build (the only quant), engine commit `bb2d445` (the later commits change tools, tests and docs only), 2026-11-12, run time 19 min 32 s (`real` of `time`). The check printed "all checks passed". No p-value is below 0.01. Data: `eval-data/mtp-sampling/run1/` (`check.log`, `commit.txt`, `start.txt`).

Each test compares the counts of the two modes in a 2 × k table. Token values (or triples) with fewer than 10 samples in both modes together are merged into one "other" cell, so every expected count is at least 5. That is why the joint test has 129 degrees of freedom and not thousands. 52.2% of the drafts were accepted in the MTP run (6,854 of 13,134), so drafts decided many of tokens 2 and 3. This is the share for that one prompt; the speed runs show 32% to 59% for each request. Limits: the check covers one prompt and tokens 1 to 3 only. State left after a rejected draft (for example the DeltaNet state) affects token 4 and later, which this check cannot see. The fidelity runs are teacher-forced (every draft slot holds a true token), so they never reject a draft. No run with a deliberately wrong verifier was made, so the power of this test is not measured.

The greedy test covers what the chi-square check cannot. Result of the run at commit `2e9b5bd` (engine source as at `9a0fa24`; data in `eval-data/mtp-greedy/run1/`): the greedy output with MTP on is equal, token for token, to the output with MTP off, for 7 prompts and 2,100 tokens per mode, including 2 decoding stretches per prompt that continue after hundreds of rejected drafts. The test also checks that every prompt had at least one rejected draft, that MTP off proposes none and commits one token per step, and that MTP on proposes 3 drafts per step. The draft acceptance for each prompt (greedy, the engine's own counts for the 300 tokens of each prompt):

| Prompt | Steps with MTP | Drafts proposed | Accepted | Share accepted |
|---|---|---|---|---|
| "The capital of France is" | 100 | 300 | 202 | 67.3% |
| Python function head | 82 | 246 | 220 | 89.4% |
| "1, 2, 3, 5, 8, 13, …" | 109 | 327 | 195 | 59.6% |
| "Once upon a time, …" | 119 | 357 | 185 | 51.8% |
| "abc abc abc …" | 119 | 357 | 184 | 51.5% |
| German sentence | 106 | 318 | 196 | 61.6% |
| "Q: What is 17 times 23? …" | 98 | 294 | 204 | 69.4% |

In total 2,199 drafts were proposed and 1,386 accepted (63.0%), so 813 drafts were rejected, and decoding went on after each of them. The earlier version of this test covered 13 tokens of one prompt ("The capital of France is"). Limits: this is greedy decoding, so it tests the state handling and the exactness of the batch path, and not the sampling rule (the sampler test and the chi-square check do that). The test passed at the first run; no fault was injected to show that it fails when the state restore is wrong, so its power against a specific fault is not measured. Prompts are short and the contexts are below 4,096 tokens (`max_context` of the test), so long-context paths (cold KV, sparse attention) are not covered.

## Speed

### Method

The client sends streaming OpenAI chat requests to the server: thinking off, temperature 1.0, top-p 0.95, top-k 20, a seed, at most 256 output tokens. The prompt is wikitext-2 text cut to the target length, with a unique tag at the start, so no prefix cache can serve it.

| Metric | Meaning |
|---|---|
| Decode | (output tokens − 1) / time from the first to the last streamed token |
| Prefill | prompt tokens / time to the first token (TTFT) |

Runs: 10 per depth up to 33k, 5 at 131k, 3 at 245k, for the engine and for each llama.cpp setting (the 40k setting stops at 33k). The tables give the median; the decode range is min–max. Per-run data: [engine_q4k.jsonl](data/engine_q4k.jsonl), [llama_q4km.jsonl](data/llama_q4km.jsonl), [llama40k_q4km.jsonl](data/llama40k_q4km.jsonl). Each line has the prompt tokens, `output_tokens`, TTFT and the decode and prefill speed of one request.

The output token count is the server's own count (`output N` in the engine's server log, `eval time … / N tokens` in llama-server's log), not a count of streamed chunks. The client's `output_tokens` is equal to it in 38 of 38 engine runs, 38 of 38 llama.cpp runs (262k context) and 30 of 30 llama.cpp runs (40k context). So MTP bursts do not change the decode figure.

llama.cpp runs `llama-server` with `-c 262144 -fa on -ctk q8_0 -ctv q8_0 --fit on --fit-target 1024 -b 2048 -ub 2048 --jinja -np 1`. `--fit` chooses how many layers go to the GPU; the number of layers is not in the server logs. The thread count is 8 (`n_threads = 8` in every server log). `--mmap` is not set, so the llama.cpp default applies. The KV cache is 8-bit, as in the engine. llama.cpp also ran with `-c 40960`: a smaller KV cache leaves VRAM for more layers, which is a better case for short prompts. Only `-c` changed between the two runs. No `-ngl`, `-t` or `-ot` sweep was made, so neither run is a tuned baseline. llama.cpp loads the MTP tensors but does not use them, so it has no speculative decoding.

### Decode, tokens per second

| Prompt tokens | engine Q4_K | llama.cpp Q4_K_M (262k ctx) | llama.cpp Q4_K_M (40k ctx) |
|---|---|---|---|
| 107 | 37.3 (33.9–41.2) | 5.72 (5.69–5.76) | 13.2 (12.7–13.2) |
| 4,054 | 35.4 (34.2–37.2) | 5.55 (5.50–5.55) | 12.9 (12.7–12.9) |
| 33,478 | 29.7 (28.3–33.3) | 4.64 (4.62–4.66) | 11.4 (11.3–11.4) |
| 130,661 | 24.6 (21.2–28.5) | 3.04 (3.03–3.04) | – |
| 244,581 | 19.1 (18.7–19.6) | 2.17 (2.17–2.17) | – |

The engine's spread comes from MTP: the share of accepted drafts depends on the text and on the sampling settings (32% to 59% of drafts per request here, at temperature 1.0; a lower temperature or more predictable text gives more). llama.cpp's speed varied little between runs at a fixed depth.

MTP is part of the engine and cannot be turned off in the server, so the speed without MTP is not measured. The median was 2.29 tokens per step (38 requests, from the `tokens/step` value of each request in the server log).

### Prefill, tokens per second (time to first token)

| Prompt tokens | engine Q4_K | llama.cpp Q4_K_M (262k) | llama.cpp Q4_K_M (40k) |
|---|---|---|---|
| 4,054 | 2,314 (1.8 s) | 1,070 (3.8 s) | 1,425 (2.8 s) |
| 33,478 | 1,933 (17.3 s) | 1,059 (31.6 s) | 1,357 (24.7 s) |
| 130,661 | 1,178 (111 s) | 754 (173 s) | – |
| 244,581 | 803 (305 s) | 566 (432 s) | – |

### Long-context speed at HEAD

The speed tables above are from commit `cafd485`. This run measures the same method again at commit `dcc2828` (HEAD when the run was made; the engine source is the same as at `9a0fa24`), with the shipped defaults (`--kv-window 65536 --kv-sparse-budget 2048`, thinking off per request). The client is the one described in the method above. It is a one-off script that is not in the repository. The prompt is the first N characters of the wikitext-2 test set from a shifted start, with a unique tag at the start; each request has a different seed. Per-run data: [engine_q4k_head.jsonl](data/engine_q4k_head.jsonl) (raw data and server log in `eval-data/speed-head/run1/`). The server's own `output N` count equals the client's `output_tokens` in 21 of 21 requests.

| Prompt tokens | Runs | Decode, tok/s (min–max) | Prefill, tok/s (TTFT) | Output tokens per run |
|---|---|---|---|---|
| 3,974 to 4,054 | 5 | 37.5 (36.9–39.5) | 2,293 (1.7 s) | 256, 256, 211, 256, 256 |
| 33,240 to 33,273 | 5 | 30.8 (29.2–34.2) | 1,937 (17.2 s) | 256 in all 5 |
| 126,798 to 126,847 | 5 | 24.7 (22.1–25.2) | 1,195 (106 s) | 256 in all 5 |
| 239,417 to 239,462 | 3 | 19.8 (15.6–19.9) | 813 (295 s) | 187, 8, 94 |
| 244,626 to 244,672 | 3 | 20.2 (14.9–23.4) | 801 (305 s) | 256, 256, 13 |

The median is given. Two runs ended by themselves after 8 and 13 tokens (finish reason `stop`). Their decode speed comes from 7 and 12 intervals and is not reliable; they are the minimum of the last two rows. Without them the median decode is 19.8 at 239k (19.8 and 19.9) and 21.8 at 245k (20.2 and 23.4). The first 245k attempt used a shorter prompt (239k tokens) because the characters-per-token ratio was off; a second set has the 244.6k tokens of the earlier run. The prompts here have 126.8k and 244.6k tokens against 130.7k and 244.6k in the table above, so the 131k row is a 3% shorter prompt. The text also differs from the earlier runs.

At HEAD, the decode speed is equal to or a few percent higher than in the table above: 37.5 against 35.4 at 4k, 30.8 against 29.7 at 33k, 24.7 against 24.6 at 127k to 131k, and 20.2 against 19.1 at 245k. These differences are small against the spread between requests (the share of accepted MTP drafts, 29% to 56% of the requests of this run, calibration requests included). They are not a claim of an improvement. The prefill speed is also equal: 801 against 803 tok/s at 245k. Memory over the run (1,317 samples, one every 2 s): VRAM peak 15,890 MiB, server RSS peak 15.2 GiB (15.16 GiB), the same as in the memory table.

The older measurements in [server.md](server.md#long-context) (2.54 tok/s at 262k with `--kv-window 8192` and exact attention; 7.5 tok/s at 229k with exact attention) use other flags and earlier commits. This run does not say how much each change gave: no run changed one flag at a time.

### Checkpoint restore: RAM tier against disk (2026-11-13)

Server with `--use-disk-kv-checkpoints --ram-kv-checkpoint-size 16G`, uncommitted tree on top of e8e7688. Data: `eval-data/ram-tier/2026-11-13/` (`client.log`, `server.log`). Each request has `max_tokens 1` and reasoning off. A short unrelated request between two runs of a prompt replaces the held state, so the prompt cannot be a `HIT`. The restore time is the `restore of N tokens took X ms` value in the server log. It includes the copy of the 157 MB recurrent state to the GPU.

| Prompt | Full prefill | RAM restore (3 runs) | DISK restore (1 run) | Time to first token: RAM / DISK |
|---|---|---|---|---|
| 7,537 tokens | 3.4 s | 100, 105, 102 ms | 1,836 ms | 0.23 s / 1.97 s |
| 62,387 tokens | 38.9 s | 306, 309, 307 ms | 5,616 ms | 0.57 s / 5.89 s |
| 74 tokens (checkpoint at 66) | 0.2 s | 76 to 114 ms (5 runs) | none | 0.19 s |

- A RAM restore is 18 times faster than a disk restore at both lengths. It is 34 (7.5k) and 127 (62k) times faster than the full prefill.
- The RAM restore has a floor of about 75 ms, the recurrent state. The KV adds about 3.7 ms per 1,000 tokens.
- The disk run came after 8 prompts of 62k tokens (about 24 GiB of new checkpoint data) pushed the two prompts out of the 16 GiB tier. The log then shows `DISK`, and the next restore of the short system-prompt checkpoint is `RAM` again.
- Limit: one disk run for each length. The machine had about 30 GiB of OS file cache, and the run did not clear it. Some file reads can come from that cache, so a cold-disk restore can be slower. The disk path also checks a checksum of all bytes it reads.
- The disk tier was at its 32 GiB limit, with 131 older checkpoints, during the whole run.

### Memory

| Peak over the speed run | engine Q4_K | llama.cpp Q4_K_M (262k ctx) |
|---|---|---|
| VRAM, whole GPU (GiB) | 15.5 (15,890 MiB) | 14.3 (14,690 MiB) |
| RAM, resident set of the server process (GiB) | 15.2 (15,896,616 KiB) | 23.3 (24,444,444 KiB) |

All values are GiB (1 GiB = 1,024 MiB). The GPU has 16,026 MiB (15.65 GiB) in total. Each value is the maximum of one sample every 2 s during the speed run (columns: time, VRAM in MiB, RSS in KiB; file `eval-data/runs/speed/*.mem`): 908 samples for the engine, 1,483 for llama.cpp. They are peak values. The engine's VRAM is between 15,888 and 15,890 MiB from the first sample. In the 60-minute robustness run the engine's VRAM stayed at 15,890 MiB and its RSS grew from 15,519 MiB (15.16 GiB) to 15,562 MiB (15.20 GiB); see [Robustness](#robustness).

### Why decode is this fast, and what limits it

Each decode step reads all weights once. The attention, DeltaNet and the hot half of each FFN are in VRAM. The cold FFN neurons are in host RAM; 8 CPU cores compute part of them, and the GPU streams another part over PCIe. The CPU part is limited by DRAM bandwidth. The engine keeps 12,800 of 17,408 FFN neurons per layer on the GPU, so the CPU cores and the PCIe stream read the other 4,608 neurons per layer. MTP verifies 3 drafts in the same weight pass, which gives about 2.3 tokens per step on these prompts (median 2.29).

**Measurement of the cold-FFN read.** Tool: `tools/cold_ffn_bench.cpp`. It reads the real repacked neurons (`repacked/qwen38_cpu_neurons.bin`, 1.58 GiB for 64 layers) and cycles through all 64 layers, so each layer comes from DRAM. Commit `5570997`, AMD Ryzen 7 7800X3D, GPU and DRAM idle. The command ran 3 times, one run at a time. Each run makes 5 passes over the 64 layers, and the first pass is not counted (256 layers per run). Raw output: `eval-data/cold-ffn/run1/run1.txt`, `run2.txt`, `run3.txt`.

```sh
./bin/cold_ffn_bench repacked 5
```

| Mode | What it times | Run 1 | Run 2 | Run 3 |
|---|---|---|---|---|
| `stream` | The 8 cores only read every packet byte (DRAM ceiling) | 0.266 ms | 0.265 ms | 0.265 ms |
| `up` | Up pass of the 8 cores | 0.216 ms | 0.207 ms | 0.214 ms |
| `down` | Down pass of the 8 cores | 0.253 ms | 0.204 ms | 0.227 ms |
| `up-L2` | Up pass on data in L2 cache | 0.143 ms | 0.110 ms | 0.110 ms |
| `down-L2` | Down pass on data in L2 cache | 0.256 ms | 0.205 ms | 0.205 ms |
| `worker` | The real worker threads, gate to done | 0.413 ms | 0.363 ms | 0.363 ms |

Each value is the median per layer. The bench uses random activations and dense gates, so every cold neuron is live. A real decode step can skip work, so these times are an upper bound for the work.

| Quantity | Value | Kind |
|---|---|---|
| Bytes per layer, CPU part (2,560 neurons of 5,760 bytes) | 14,745,600 | Computed from the constants in `include/qwen38_common.hpp` |
| Bytes per layer, GPU stream over PCIe (2,048 neurons) | 11,796,480 | Computed from the same constants |
| Bytes per layer, both paths (4,608 neurons) | 26,542,080 | Computed |
| Bytes per decode step, both paths (x 64 layers) | 1,698,693,120 (943,718,400 CPU, 754,974,720 GPU) | Computed |
| DRAM read ceiling of the 8 cores | 55.6 GB/s (runs 2 and 3), 55.4 GB/s (run 1) | Computed: 14,745,600 bytes / `stream` time |
| `stream` time, CPU part, per layer | 0.265 to 0.266 ms (17.0 ms per 64 layers) | Measured |
| `worker` time, CPU part, per layer | 0.363 ms (runs 2 and 3), 0.413 ms (run 1); 23.2 ms and 26.4 ms per 64 layers | Measured |
| Read speed of the `worker` path | 40.6 GB/s (0.363 ms), 35.7 GB/s (0.413 ms) | Computed |
| Decode step time at 4k depth | 62.2 ms (median of 5 requests: 62.20, 61.85, 62.89, 62.97, 61.88) | Computed: tokens per step / decode tok/s from `eval-data/speed-head/run1/server.log`, requests 3 to 7 |
| Share of the step for the CPU cold read | 37% (23.2 / 62.2); 42% with the run 1 time (26.4 / 62.2) | Computed |

The raw files `run1.txt` to `run3.txt` were made with a tool version that printed GB/s too high by a factor 4,608 / 2,560 (1.8). That version divided the bytes of all 4,608 cold neurons by the time, but the 8 cores read only 2,560 of them (the GPU streams the other 2,048). For example, run 2 printed 100.3 GB/s for `stream`; the true value is 100.3 x 2,560 / 4,608 = 55.7 GB/s. This page uses the corrected values. The tool now counts only the 2,560 neurons of the cores (issue #41). A new run of the fixed tool is in `eval-data/cold-ffn/run2/run1.txt`: `stream` 0.265 ms and 55.7 GB/s, `worker` 0.364 ms and 40.5 GB/s, as this page states. The 55.6 GB/s ceiling agrees with the "about 53 GB/s" Infinity Fabric figure in `include/qwen38_common.hpp`.

What the numbers show:

- The CPU part of the cold FFN takes about 0.36 ms per layer and about 23 ms per step. That is about 37% of the 62.2 ms step at 4k depth. This is the time of the CPU path alone. The GPU works in the same time, so this share does not add to the other 63%.
- The `worker` path is 1.37 times slower than the pure DRAM read (0.363 against 0.265 ms). So DRAM bandwidth is the main limit, but not the only one. The `down` pass takes 0.205 ms even when its data is in L2 (`down-L2`), so compute limits the down pass. The `up` pass is limited by DRAM (0.110 ms in L2, 0.207 ms from DRAM).
- The share is not measured in one decode step. The bench has no GPU work. The share is a bench time divided by a step time from a different run. The time that the GPU stream over PCIe needs (11.8 MB per layer) is not measured here.

### Exact-kernel speed work (2026-11-13)

Commits `faef474`, `58058fa` and `df2ba94` against `8ff1710`, at the server defaults (window 65536, sparse budget 2048, prefill batch 2048). Prompts from wikitext-2 with sampling (temperature 1.0, top-p 0.95, top-k 20, thinking off, 256 output tokens). One request per row; the qemu VM ran during the runs, so single rows can differ by a few percent. Raw logs: `eval-data/speed-opt/final-ab/` (ref = `8ff1710`, new = `df2ba94`).

| Prompt tokens | Decode `8ff1710` | Decode `df2ba94` | Step `8ff1710` | Step `df2ba94` | Prefill `8ff1710` | Prefill `df2ba94` |
|---|---|---|---|---|---|---|
| 4,056 | 36.3 tok/s | 56.1 tok/s | 62.8 ms | 40.8 ms | 2,181 tok/s | 2,091 tok/s (with the 944 MB cache upload) |
| 3,977 / 3,979 | 37.7 | 51.0 | 62.1 | 41.6 | 2,154 | 2,131 |
| 29,058 / 29,062 | 30.1 | 49.7 | 76.4 | 43.7 | 1,950 | 1,933 |
| 124,343 | 23.9 | 29.4 | 95.8 | 76.2 | 1,192 | 1,190 |
| 233,278 | 18.4 | 27.9 | 114.7 | 106.5 | 821 | 821 |

Decode tokens per second also depend on the share of accepted drafts per request; the step time does not. Prefill at 4k, interleaved A/B (2 rounds x 8 requests per build, `eval-data/speed-opt/prefill-ab/`): 2,140 against 2,134 tok/s mean (ranges 2,103 to 2,177 and 2,093 to 2,172), equal within the noise.

Quality, `eval_nll` against `8ff1710` (`eval-data/speed-opt/quality/`):

| Scored at | Tokens | NLL shift | Same top-1 |
|---|---|---|---|
| Short (README, server.md, routes.cpp), split change | 2,094 | +0.0002 ± 0.0017 | 98.2% |
| 28k prefill, split change | 1,921 | +0.0010 ± 0.0015 | 98.0% |
| 124k prefill, `df2ba94` | 2,500 | −0.0008 ± 0.0013 | 97.8% |

The MMA decode attention was checked with the 15,872-neuron build (short −0.0005 ± 0.0020, 28k −0.0009 ± 0.0018). The ± is one standard error. The draft-vocabulary change does not enter `eval_nll`; it keeps the output distribution exact by construction (paired A/B, 16 requests: accepted drafts 41.9% against 41.5%, step −2.2 ms).

Measured limits found on the way:

- Host DRAM is shared. The 8 cores read about 29.5 GB/s while the copy engine reads 26.6 GB/s, about 56 GB/s together, the same as the cores alone. With the per-layer copy turned off (wrong output, timing only) the step fell from 50.4 to 43.3 ms. This is why the stream cache in the KV ring tail gives most at short context.
- Prefill attention runs at 51 to 63% of the fp16 tensor-core peak (`bench_depth`). The int8 GEMM runs at about 184 TOPS in the server; cuBLASLt reaches 311 TOPS for plain int8 at 2048 x 10240 x 5120. The GEMM loop has about 14 integer instructions per int8 MMA (4 of them the Q4_K sub-block scales) and 254 registers, so it is issue-bound; a faster prefill needs a new GEMM design.

## Task evals

To run these evals again, and for the place of the raw samples and logs (`eval-data/`), see [eval.md](eval.md).

These show that the whole server path (chat template, reasoning parser, sampler, stop sequences) gives a working model. They are not a comparison with the model card: the card uses long thinking, and these runs use thinking off or reasoning low, to fit the time budget.

In the table, the ± is a 95% interval, as for top-1 agreement above: 1.96 times the standard error that lm-evaluation-harness prints for the run (normal approximation). The earlier version of this table printed the standard error itself (1.7, 1.5, 1.4 and 2.4), which is half as wide. Instruction-level scores (834 instructions in the 541 prompts): strict 87.1% ± 2.3 (726 of 834), loose 89.9% ± 2.0 (750 of 834). Their ± treats the instructions as independent; instructions in one prompt are correlated, so the true interval is somewhat wider.

Commit `3b5e608`, lm-evaluation-harness 0.4.13 (`local-chat-completions`, `--apply_chat_template`) against the server, one request at a time.

| Task | Setting | Score (± is a 95% interval) |
|---|---|---|
| IFEval, all 541 prompts | Thinking off; T 0.7, top-p 0.8, top-k 20, presence penalty 1.5; seed 1 | Prompt strict 81.5% ± 3.3, prompt loose 85.0% ± 3.0; instruction strict 87.1%, loose 89.9% |
| GSM8K (`gsm8k_cot_llama`, first 250, 8-shot) | Thinking off; same sampling; seeds 1, 2, 3 | 94.4% ± 2.9, 95.2% ± 2.7, 95.6% ± 2.5 |
| MMLU-Pro (first 20 per subject, 280, 5-shot as turns) | Reasoning low; T 1.0, top-p 0.95, top-k 20; at most 16,384 tokens; seed 1; answer regex allows bold marks | 78.9% ± 4.6 (221 of 280); 80.7% on the 274 readable answers (see below) |

MMLU-Pro, final run (engine commit `528b220`, at most 16,384 tokens, answer regex `answer is[\s*]*\(?([A-J])\)?`): 221 of 280 are right (78.9%). 6 answers have no text, and they count as wrong. Over the 274 readable answers the score is 221 of 274 (80.7%).

The harness default regex is `answer is \(?([A-J])\)?`. It does not read "The answer is **(D)**." because of the bold marks. The final run uses a regex that allows `*` and spaces after "answer is". This is the only change to the lm-evaluation-harness task.

The 6 empty answers are the same 6 questions as in the first run (below). A replay with the same prompt and seed shows the model ends its turn inside its thinking and writes no answer text; the server returns the thinking as reasoning. 4 of the 6 name the right letter in the thinking, 1 names a wrong letter, and 1 names none. This was checked for these 6 only. If the 4 right letters were counted, the score would be 225 of 280 (80.4%); this number is not the result.

**First run: at most 4,096 tokens, default regex, commit `3b5e608`.** 211 of 280 right (75.4%), 211 of 258 readable (81.8%). All 22 unreadable answers were examined in the saved per-sample logs. The 16 empty answers were run again with the same prompt, seed 1 and 4,096 tokens, to learn why they were empty.

| Class | Count | What it is | Letter in the text or thinking |
|---|---|---|---|
| Truncation | 10 | Thinking reached the 4,096-token limit. No answer text. | None. The final answer is not known. |
| Turn ended inside thinking | 6 | The model ends its turn with no answer text. | 4 right, 1 wrong, 1 none |
| Regex miss | 6 | The text ends "The answer is **(D)**." The bold marks stop the default regex. | 4 right, 2 wrong |

The 10 truncated questions, run again with a 32,768-token limit, all ended by themselves after 4,879 to 9,756 tokens, and 6 of 10 were right. In the final run, which uses a 16,384-token limit, no answer reached the limit. So the 4,096-token limit and the bold-mark regex together cost 10 right answers (211 to 221 of 280).

All three tasks use the same `--model` and `--model_args`. The server flag `--reasoning` sets the thinking level. The harness version is 0.4.13. Before the MMLU-Pro run, change its answer regex as shown in [eval.md](eval.md#mmlu-pro-answer-regex).

```sh
M="--model local-chat-completions --model_args base_url=http://127.0.0.1:8338/v1/chat/completions,model=qwen3.8-27b,num_concurrent=1,tokenized_requests=False"

# IFEval: server with --reasoning off
./bin/qwen38_server --port 8338 --reasoning off
lm_eval $M --apply_chat_template --tasks ifeval \
  --gen_kwargs temperature=0.7,top_p=0.8,top_k=20,presence_penalty=1.5,max_gen_toks=1280,seed=1

# GSM8K, seeds 1, 2 and 3: server with --reasoning off
lm_eval $M --apply_chat_template --tasks gsm8k_cot_llama --num_fewshot 8 --limit 250 \
  --gen_kwargs temperature=0.7,top_p=0.8,top_k=20,presence_penalty=1.5,max_gen_toks=1024,seed=1

# MMLU-Pro: server with --reasoning low
./bin/qwen38_server --port 8338 --reasoning low
lm_eval $M --apply_chat_template --fewshot_as_multiturn \
  --tasks mmlu_pro --num_fewshot 5 --limit 20 \
  --gen_kwargs temperature=1.0,top_p=0.95,top_k=20,max_gen_toks=16384,seed=1
```

`--limit 250` takes the first 250 test questions of GSM8K. `--limit 20` takes the first 20 test questions of each of the 14 MMLU-Pro subjects (280 in total). The 5 examples of each MMLU-Pro prompt come from the validation split. No other subset selection is used. The `--limit` flag is for tests in the harness, so these are subset scores and not full-benchmark scores. The settings in the result files (`config.gen_kwargs`, `limit`, `n-shot`) match these commands. `--log_samples` and `--output_path` are also set, as in [eval.md](eval.md). Smoke check of these commands at commit `9a0fa24` with `--limit 3`: see [Smoke runs of the task commands](#smoke-runs-of-the-task-commands).

### Smoke runs of the task commands

The GSM8K and MMLU-Pro commands above were run with `--limit 3` at commit `9a0fa24` (the engine, Q4_K, server defaults except `--reasoning`) to check that they work. These runs are not scores: 3 GSM8K questions and 3 questions for each of the 14 MMLU-Pro subjects (42 in total). The data is in `eval-data/gsm8k/smoke/` and `eval-data/mmlu-pro/smoke/`, with the server logs.

| Task | Server | Result | Time |
|---|---|---|---|
| GSM8K, `--limit 3`, 8-shot, seed 1 | `--reasoning off` | flexible-extract 3 of 3; strict-match 2 of 3 (one answer lacks the strict pattern) | 16 s |
| MMLU-Pro, `--limit 3` (42 questions), 5-shot, seed 1 | `--reasoning low` | 36 of 42 right (85.7%); 0 answers with no letter; 0 answers at the token limit (`done      length`) | 9.4 min |

## GPQA Diamond pilot at xhigh (thinking on)

Date 2026-11-12. Engine commit `74ba08f` (Q4_K, server defaults, `--reasoning xhigh`, which is the model-card default). lm-evaluation-harness 0.4.13, task `gpqa_diamond_cot_zeroshot`, `local-chat-completions`, one request at a time. This is a pilot: 20 of the 198 items. It measures thinking length, time and extraction. It is not a GPQA score.

Method:

```sh
export HF_TOKEN=...   # the dataset is gated; the token stays in the shell environment
./bin/qwen38_server --port 8338 --reasoning xhigh 2> eval-data/gpqa/pilot1/server.log
M="--model local-chat-completions --model_args base_url=http://127.0.0.1:8338/v1/chat/completions,model=qwen3.8-27b,num_concurrent=1,tokenized_requests=False,timeout=7200,max_retries=1"
G="--gen_kwargs temperature=1.0,top_p=0.95,top_k=20,max_gen_toks=32768,seed=1"
# items 0 to 9
lm_eval $M --apply_chat_template --tasks gpqa_diamond_cot_zeroshot --limit 10 --log_samples --output_path eval-data/gpqa/pilot1 $G
# items 10 to 19 (--limit cannot skip items; --samples selects them)
lm_eval $M --apply_chat_template --tasks gpqa_diamond_cot_zeroshot --log_samples --output_path eval-data/gpqa/pilot2 \
  --samples '{"gpqa_diamond_cot_zeroshot":[10,11,12,13,14,15,16,17,18,19]}' $G
```

| Setting | Value |
|---|---|
| Sampling | Model-card thinking sampling: temperature 1.0, top_p 0.95, top_k 20, seed 1 |
| Token limit | `max_gen_toks=32768` for thinking and answer together. The default `timeout=300` of the harness client is too short (a 32,768-token item takes 14 minutes), so the run uses `timeout=7200` and `max_retries=1`. |
| Items | The first 20 of the 198 items, in dataset order. Both batches ran in one server process, so `eval-data/gpqa/pilot1/server-both-batches.log` has all 20 requests (`req#1` to `req#10` are batch 1, `req#11` to `req#20` are batch 2). Batch 2 was added because batch 1 took 38.7 minutes (3.9 minutes per item), under the 6 minutes set as the limit for an extension. |
| Prompt | The task prompt "What is the correct answer to this question: ... Let's think step by step:". It does not tell the model how to write the answer. |
| Scoring | The task has two filters. `strict-match` needs the text "The answer is " (the model never writes it: 0 of 20). `flexible-extract` takes the last `(A)` to `(D)` in the reply. |

Per-item data (item = `doc_id`; tokens are the server's own counts from the `done` line of each request; "reading" is my reading of the final answer):

| Item | Prompt tokens | Output tokens | Thinking tokens | Time (s) | Finish | Harness `flexible-extract` | Reading of the reply | Target |
|---|---|---|---|---|---|---|---|---|
| 0 | 172 | 1,210 | 925 | 24.4 | stop | (D) | D, right | D |
| 1 | 181 | 27,333 | 27,045 | 644.5 | stop | (C) | C, right | C |
| 2 | 201 | 1,694 | 1,299 | 34.8 | stop | (D) | D, right | D |
| 3 | 178 | 8,354 | 7,978 | 188.0 | stop | (C) | C, right | C |
| 4 | 409 | 4,712 | 3,886 | 99.8 | stop | (C) | C, right | C |
| 5 | 227 | 1,351 | 797 | 26.9 | stop | [invalid] | `\boxed{\text{A}}`, right | A |
| 6 | 213 | 3,045 | 2,654 | 68.3 | stop | [invalid] | `\boxed{\text{C } ...}`, right | C |
| 7 | 494 | 7,159 | 6,620 | 164.0 | stop | (A) | A, right | A |
| 8 | 285 | 32,768 | 32,768 | 824.6 | length | [invalid] | no answer (empty reply) | D |
| 9 | 176 | 10,217 | 9,935 | 244.7 | stop | (B) | B, right | B |
| 10 | 416 | 17,949 | 17,542 | 402.7 | stop | (B) | B, right | B |
| 11 | 200 | 1,336 | 952 | 27.5 | stop | [invalid] | `\boxed{\text{D: ...}}`, right | D |
| 12 | 365 | 32,768 | 32,768 | 827.3 | length | [invalid] | no answer (empty reply) | B |
| 13 | 172 | 15,979 | 15,618 | 383.3 | stop | (B) | "at repeats" = B, wrong | A |
| 14 | 330 | 1,460 | 1,048 | 30.0 | stop | (A) | A, right | A |
| 15 | 244 | 32,768 | 32,768 | 804.0 | length | [invalid] | no answer (empty reply) | A |
| 16 | 182 | 1,456 | 1,035 | 31.1 | stop | (C) | C, right | C |
| 17 | 269 | 14,687 | 14,291 | 329.0 | stop | (C) | C, wrong | B |
| 18 | 565 | 22,995 | 22,480 | 526.2 | stop | (C) | C, right | C |
| 19 | 225 | 2,250 | 1,975 | 47.7 | stop | (D) | "1, 2, and 4" = D, right | D |

Summary of the 20 items:

| Quantity | Value |
|---|---|
| Output tokens (thinking and answer) | mean 12,075; median 7,757; max 32,768 (the cap); 7 of 20 items below 2,300 and 8 of 20 above 14,000 |
| Thinking tokens | mean 11,719; median 7,299; max 32,768 (the cap) |
| Answer tokens (output minus thinking) | 275 to 826 on the 17 finished items |
| Time for each item | mean 286 s (4.8 minutes); median 176 s; range 24 s to 827 s; standard deviation 292 s |
| Time of the two batches | 38.7 minutes for items 0 to 9 (232 s each), 56.8 minutes for items 10 to 19 (341 s each); 95.5 minutes in total |
| Speed | 42.2 output tokens per second over all items; 39.6 to 50.4 for single items (long items are slower: 39.6 to 40.8 at the cap, 47 to 50 for items under 1,500 tokens). MTP: 54% to 68% of drafts accepted (the `done` line of each request). |
| Items that hit the token limit | 3 of 20 (items 8, 12, 15). All 32,768 tokens were thinking. The reply is empty, so the harness scores these as `[invalid]` (wrong). They took 805 to 827 s each, 43% of all request time. I did not read their thinking text: the harness saves only the reply, and the server log has no text. |
| Server errors | 0. The server log has no line with "error", "warn" or "fail". |

Accuracy (n = 20, so the 95% Wilson interval is wide):

| Count | Right | Interval |
|---|---|---|
| Harness `flexible-extract` (batch 1: 7 of 10; batch 2: 5 of 10) | 12 of 20 = 60% | 39% to 78% |
| My reading of the final answer, truncated items counted as wrong | 15 of 20 = 75% | 53% to 89% |
| My reading, only the 17 items that finished | 15 of 17 = 88% | 66% to 97% |
| `strict-match` | 0 of 20 | The model never writes "The answer is " |

Extraction with long thinking:

- Thinking is separate from the reply. The server puts it in `reasoning_content`, so the harness regex reads only the final answer text, and a long thinking text does not disturb it.
- The 17 finished replies are short (275 to 826 tokens) and all state one answer. The regex needs a letter in brackets, like `(C)`. In 3 of 17 replies (items 5, 6, 11) the model wrote `\boxed{\text{A}}` or `\boxed{\text{D: ...}}`. The regex found no letter, and the harness scored them wrong, but they are right. So the harness number (60%) is lower than my reading (75%) because of 3 extraction misses and 3 truncations.
- Two cases need care. In items 13 and 19 the only bracketed letter in the reply is near the start (character 24, an echo of the choices), and the final line gives the answer as text ("at repeats", "1, 2, and 4"). The regex took that early letter. For both, it is the same option as the final text (B is "At repeats"; D is "1,2,4"), so the score is right here. A reply that names one option first and then chooses another would be scored by the wrong letter. I found no such case in 20 items, but the regex cannot tell.
- A fix for scoring is a task-prompt or regex change (for example, a regex for `\boxed{...}` or an instruction "End with: The answer is (X)"). I did not make it, because the pilot measures the default task as it is.

Full-run estimate (198 items, same settings): 198 x 286 s = 15.8 hours. A bootstrap of the 20 times (20,000 resamples) gives a 95% interval of 9.2 to 23.0 hours. The two batches alone give 12.8 hours (items 0 to 9) and 18.7 hours (items 10 to 19). Three reasons the number is uncertain:

1. The sample has 20 items and the time per item has a long tail (a standard deviation as large as the mean).
2. Time is cut at the 32,768-token cap in 15% of items. The real mean is higher than 286 s if the cap is raised. If the 3 capped items needed 65,000 tokens (a guess, not a measurement), the mean would be about 410 s and the full run about 22 hours.
3. The first 20 items may not represent the 198 items (the subjects are mixed in dataset order, but I did not check the split).

The earlier assumption of 8,000 to 20,000 tokens per item (9 to 31 hours) agrees with the measured mean of 12,075 tokens; the measured median (7,757) is lower, and the long tail is what costs time. Also, a run with a cap of 32,768 would leave about 30 of 198 items without an answer. Data: `eval-data/gpqa/pilot1/` and `eval-data/gpqa/pilot2/` (results, samples, harness output, server log).

## Robustness

Server defaults, Q4_K build (`./bin/Q4_K/qwen38_server`), commit `3b5e608`. The first 60-minute run used the Q4_K build: the Claude Code session of that day (script step "soak, 60 minutes, Q4_K server defaults") started `./bin/Q4_K/qwen38_server --port 8338`, and the server log and `soak.jsonl` of the run end at the same minute (2026-11-11 21:03 +0800). The client of that run was a one-off script. `tools/soak_client.py` is a rewrite of it, with the same five kinds of record and the same 15 checks (one change: it wants 400, not 200, for invalid UTF-8 in `content`; see below). Its tests need no GPU: `tests/test_soak_client.py` (ctest `test_soak_client`).

```sh
python3 -I tools/soak_client.py http://127.0.0.1:8338 <server pid> <minutes> out.jsonl <text file>
```

The text file is any plain text (the runs used wikitext-2 raw `wiki.test.raw`). The client does not overwrite an existing output file. Exit code 0 means that every check and request gave the wanted result.

| Check | Result |
|---|---|
| Malformed JSON, a JSON array body, an empty body, raw invalid UTF-8 bytes | 400, server stays healthy |
| Wrong types (`messages` a string, `temperature` a string), negative or huge `max_tokens`, unknown role | 400 with the field named |
| `seed` above 2^64 | The run here gave 200: the server cast a double that was out of range to an integer, which is undefined behavior in C++. Fixed in `d5fecfa`, after this run (commit `3b5e608`): a seed must be an integer in [0, 2^64), else 400 (see [Failures](#failures-found-during-development)). The fix is verified by unit tests only (`tests/test_server_http.cpp`, lines 539 to 543); the robustness check was not run again |
| Prompt of about 600k tokens, plain and streaming | 400 `context_length_exceeded` before any prefill |
| Client leaves during a 100k-token prefill | Prefill stops; the next request is answered in 0.6 s |
| Client leaves during decode | Decode stops; the next request is answered in 0.3 s |
| 60 minutes of mixed traffic: 698 client records, 989 HTTP requests | 0 errors in the 698 records; every tool request gave a tool call; VRAM 15,890 MiB in every record; server RSS 15,519 MiB at start, 15,562 MiB at end |

The 60-minute run (3,599 s) has five kinds of record. Per-record data and the validation checks: [soak.jsonl](data/soak.jsonl). The kinds do not overlap. A "group" of 4 concurrent requests is one record.

| Kind | Records | HTTP requests | Output limit per request | Note |
|---|---|---|---|---|
| short prompt | 241 | 241 | 200 | |
| long prompt | 134 | 134 | 100 | 30,532 to 34,000 prompt tokens; no prefix-cache hit (`cached 0` in every log line); 16.4 to 20.2 s each; 2,467 s of the run |
| tool call | 129 | 129 | 300 | |
| client leaves early | 97 | 97 | 500 | Server log: `cancelled client left during decode` |
| concurrent group | 97 | 388 | 64 | 4 requests at once; the server queues them |
| Total | 698 | 989 | | |

The server log shows 1,017 requests received. The 28 extra requests come from the 15 checks above (11 were rejected with 400, 17 ran). Of the 15 checks, 14 gave the wanted status. The check "invalid UTF-8 in content" gave 400, and the test script wanted 200. The 400 is correct: a JSON body must be valid UTF-8, and the server rejects the body as `invalid_json`. The test expectation was wrong. The earlier row "raw invalid UTF-8 bytes: 400" is the right result.

RSS grew from 15,519 to 15,562 MiB (+43 MiB) in the first 36 minutes (client records, one per request). It was 15,545 MiB at minute 6, 15,556 MiB at minute 11.5 and 15,561 MiB at minute 15.7. After minute 36.5 it did not change (15,562 MiB). VRAM did not change.

### Smoke run of the committed client

The committed client ran for 5 minutes against the Q4_K server at commit `bb2d445` (server defaults, GPU otherwise idle). Data: `eval-data/soak/smoke1/` (`soak.jsonl`, `server.log`, `client.stdout`, `exit_code.txt`). It is a smoke run of the client, not a second robustness run, and the 60-minute numbers above stay as they are.

| Item | Result |
|---|---|
| Exit code | 0 |
| Input checks | 15 of 15 gave the wanted result. `seed` 2^70 gave 400, as the fix `d5fecfa` makes it (the 60-minute run, which was before the fix, gave 200). Invalid UTF-8 in `content` gave 400 and was wanted. The next request after a client left was answered in 0.7 s (during prefill) and 0.3 s (during decode) |
| Soak records | 53 in 5 minutes (short 18, long 12, tool 8, client leaves early 7, concurrent group 8); 0 errors |
| VRAM | 15,890 MiB in every record |
| Server RSS | 15,477 MiB at start, 15,497 MiB at end |
| Server log | 106 requests received: 86 done, 12 rejected (the invalid-input checks), 8 cancelled (a client left); 0 lines with "error" or "warn" |

## Failures found during development

These are real faults that the checks above, or earlier forms of them, found. They are listed because they show where an engine like this goes wrong.

| Fault | How it was found | Effect |
|---|---|---|
| DeltaNet `v_pred` read the state before the decay was applied | NLL check against the reference formula | Fixed: NLL −0.018 ± 0.007 nats/token |
| fp16 accumulation in prefill attention | Quality was fine at 4k depth, wrong at 28k | Rejected: +0.011 nats/token at 28k. Since then every quality check also runs at depth |
| Sparse FFN gate (skip cold neurons with small gate values, factor 1.15) | Short prompts passed; a 291-token tool-calling prompt failed | The gate was removed (`220894f`); the FFN is always dense |
| Output depended on the other tokens in the batch | Exact-equality test | Fixed with fixed 16-neuron CPU tiles; `test_cold_ffn_kernel` guards it |
| The server rejected OpenAI `stop` | lm-eval GSM8K failed on every request | `stop` is supported (`3b5e608`). Its unit test also found that a first version gave a different result when the text streamed in different pieces |
| An out-of-range `seed` went through a double-to-integer cast (undefined behavior), and seeds above 2^53 lost bits | A review of this page | The seed is now read as a JSON integer; out-of-range, negative and fractional seeds give 400 |

## Known gaps

| Gap | Detail |
|---|---|
| Q4_K is worse than llama.cpp Q4_K_M | KL 0.029 against 0.019. The control run (llama.cpp with every tensor at Q4_K, no imatrix) lands between them: KL 0.026. So the Q6_K tensors of Q4_K_M give about three quarters of the KL gap and 36% of the NLL-shift gap. The rest, and the engine's NLL shift being worse than pure Q4_K, has no tested cause. |
| One model, one GPU class | Qwen3.8-27B only. Tested only on sm_89 with AVX-512. |
| No batching | Concurrent requests queue. |
| ik_llama.cpp | Not compared. |
| Context limit | Tested to the declared limit: one prompt of 262,141 tokens was prefilled and the needle at position 0 was found (see [The full context limit](#the-full-context-limit)). Only one request each was run, and a prompt at the limit leaves room for 2 to 4 output tokens. |
| Task evals and retrieval | Short thinking, subsets. GPQA only as a 20-item pilot at `xhigh` ([GPQA Diamond pilot](#gpqa-diamond-pilot-at-xhigh-thinking-on)), no full GPQA run, no coding benchmark; tool calling has only the single-step cases of [Tool calling](#tool-calling-committed-client), no llama.cpp task baseline (it decodes at about 5 tok/s here). |
| MTP-off speed | Not measured: the server has no switch for it. |
