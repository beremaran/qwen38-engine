# Benchmarks

This page gives the evidence for the claims in the README: how close the engine is to the BF16 model, how fast it is, and what it costs. Every number has its commit and sample size. The fidelity, MTP and task-eval sections give the exact commands. The speed, retrieval and robustness sections describe the method; their clients were one-off scripts and are not in the repository. The raw result files are not in the repository either (they are large).

All results are from one machine:

| Item | Value |
|---|---|
| GPU | RTX 4070 Ti SUPER, 16 GB, driver 615.71.10, CUDA 13.4 |
| CPU | Ryzen 7 7800X3D (8 cores, AVX-512) |
| RAM | 64 GB DDR5 |
| OS | Linux 7.0.0-42, g++ 15.2 |
| Engine | commit `17cde21` (fidelity), `cafd485` (speed, MTP), `3b5e608` (task evals, retrieval, robustness) |
| llama.cpp | commit `372dc5ca1`, CUDA build |
| Model | Qwen3.8-27B, BF16 safetensors from Hugging Face; GGUFs converted from the same weights |

The machine was idle during the runs: no VM, no other GPU program.

## Summary

| Question | Answer |
|---|---|
| Does the engine compute the same model? | Yes. Q5_K agrees with BF16 on the top token 95.4% of the time (KL 0.010), close to llama.cpp's own Q5_K (95.8%, KL 0.009). |
| Does quality hold at long context? | Mostly. Top-1 agreement stays at about 95% (Q5_K) from 8k to 258k. KL grows a little with the default sparse attention (Q5_K 0.0066 at 8k, 0.0095 at 258k); with exact attention it is 0.0073 at 258k. A 4-key needle test (Q4_K) finds 15 of 15 needles up to 240k tokens. |
| What does Q4_K cost? | KL 0.029, about 3x Q5_K, and 55% more than llama.cpp Q4_K_M. See [Known gaps](#known-gaps). |
| Is the server stable? | 698 mixed requests in 60 minutes with 0 errors, no VRAM growth, and correct 400 answers for bad input. |
| Does MTP speculation change the output? | No measurable change: a chi-square test of 3000 samples per mode gives p = 0.20 to 0.44. |
| How fast is it? | Decode at 4k context: Q5_K 15.3 tok/s, Q4_K 35.4 tok/s. llama.cpp on the same machine and context: 4.8 / 5.6 tok/s (9.3 / 12.9 with a 40k context). At 245k: 11.2 / 19.1 vs 2.1 / 2.2 tok/s. Two cautions: the engine uses MTP speculation and llama.cpp does not (without MTP the engine would be about 2.3x slower, see [Speed](#speed)); and engine Q4_K is less accurate than llama.cpp Q4_K_M, so that pair is not at equal quality. Q5_K against Q5_K is the fair pair. |

## Fidelity against BF16

### Method

The reference is llama.cpp running the BF16 GGUF (CPU, with 8 to 12 layers on the GPU), through `tools/ref_logprobs.cpp`. It scores every token of a public text teacher-forced and writes its top 32 tokens with their log-probabilities. `eval_nll --reference` then runs the engine's real decode path (`Engine::score`: the same kernels, CPU split and MTP batch as generation) on the same tokens and reads the engine's log-probabilities at the reference's top 32 ids.

| Metric | Meaning |
|---|---|
| Top-1 agreement | Share of positions where the engine's most likely token is the reference's. The interval is 95% (binomial). |
| KL | KL(BF16 ‖ engine) over the reference's top 32 tokens plus one bucket for the rest of the vocabulary. Merging tokens can only lower a KL divergence, so this is a lower bound of the true KL. |
| NLL shift | Mean change in the log-probability of the real next token, in nats per token, with its standard error. Positive is worse. |

Text: the wikitext-2 raw test set (sha256 `173c87a5…dd08`, from the llama.cpp CI mirror). Both tokenizers give the same tokens; the comparison stops if one token differs.

### Short context: 60 articles, 110,160 tokens

Each article is one document, scored from position 2 to 2047.

| Run vs BF16 | Weights | Top-1 agreement | KL mean ± SE | KL p99 | NLL shift |
|---|---|---|---|---|---|
| engine Q5_K | Q5_K on every matrix | 95.40% ± 0.12 | 0.0102 ± 0.0003 | 0.094 | +0.0117 ± 0.0006 |
| llama.cpp Q5_K | Q5_K mix | 95.79% ± 0.12 | 0.0089 ± 0.0003 | 0.081 | +0.0138 ± 0.0005 |
| engine Q4_K | Q4_K on every matrix | 92.01% ± 0.16 | 0.0289 ± 0.0005 | 0.283 | +0.0283 ± 0.0010 |
| llama.cpp Q4_K_M | Q4_K, 42 tensors Q6_K (4.92 bpw) | 93.92% ± 0.14 | 0.0186 ± 0.0004 | 0.186 | +0.0120 ± 0.0007 |

A few positions have a very large KL (13 to 18 nats). They are the same positions for the engine and for llama.cpp, so they come from the quantization, not from the engine.

### Long context: 2,048 tokens after a long prefix

The whole test set is one document. The engine prefills the first N tokens, then scores the next 2,048. The BF16 reference holds the full context in its KV cache (f16), up to 260,096 tokens.

| Depth | Q5_K top-1 | Q5_K KL | Q5_K NLL shift | Q4_K top-1 | Q4_K KL | Q4_K NLL shift |
|---|---|---|---|---|---|---|
| 8k | 96.14% ± 0.83 | 0.0066 ± 0.0005 | +0.0007 ± 0.0032 | 93.85% ± 1.04 | 0.0200 ± 0.0010 | +0.0148 ± 0.0058 |
| 32k | 95.12% ± 0.93 | 0.0069 ± 0.0004 | +0.0056 ± 0.0035 | 91.85% ± 1.19 | 0.0207 ± 0.0008 | +0.0146 ± 0.0062 |
| 128k | 96.14% ± 0.83 | 0.0092 ± 0.0005 | +0.0047 ± 0.0035 | 93.46% ± 1.07 | 0.0244 ± 0.0016 | +0.0218 ± 0.0057 |
| 258k | 95.36% ± 0.91 | 0.0095 ± 0.0005 | +0.0054 ± 0.0038 | 91.75% ± 1.19 | 0.0221 ± 0.0014 | +0.0159 ± 0.0057 |

These runs use the server defaults: KV window 65,536 in VRAM, int8 KV, and sparse attention over older positions (`--kv-sparse-budget 2048`, the same flag in the server and in `eval_nll`). So the 128k and 258k rows include the cost of the int8 KV cache, the CPU attention and the sparse attention. These rows are 2,048 tokens of one long text, so do not compare them with the short-context table above, which is 110k tokens of 60 short texts.

The same depths with exact attention over every old position (`--kv-sparse-budget 0`) show what the sparse attention costs:

| Depth | Quant | KL, sparse (default) | KL, exact | Top-1, sparse | Top-1, exact | Scoring speed, sparse / exact |
|---|---|---|---|---|---|---|
| 128k | Q5_K | 0.0092 ± 0.0005 | 0.0091 ± 0.0006 | 96.14% | 95.90% | 23.0 / 16.4 tok/s |
| 128k | Q4_K | 0.0244 ± 0.0016 | 0.0242 ± 0.0015 | 93.46% | 93.21% | 41.7 / 23.1 tok/s |
| 258k | Q5_K | 0.0095 ± 0.0005 | 0.0073 ± 0.0005 | 95.36% | 95.36% | 19.6 / 8.8 tok/s |
| 258k | Q4_K | 0.0221 ± 0.0014 | 0.0216 ± 0.0018 | 91.75% | 92.82% | 33.1 / 10.4 tok/s |

At 128k the sparse attention costs nothing measurable. At 258k it adds about 0.002 KL on Q5_K, about 4 standard errors, and doubles the speed. The scoring speed is teacher-forced (every draft slot holds a true token), so it is higher than generation speed. The speed tables below use the sparse default.

### Long-context retrieval

A check in the style of RULER `niah_multikey`: 4 sentences "The special magic number for KEY is NNNNNNN." are put in wikitext-2 text; the question asks for one key. The target is at 0, 25, 50, 75 or 100% of the text; the other 3 are at random places. Engine Q4_K, server defaults, thinking off.

| Prompt tokens | Found (of 5 depths) | A distractor's number given | Time per request |
|---|---|---|---|
| 33,548 | 5 | 0 | 17 s |
| 130,731 | 5 | 0 | 111 s |
| 239,648 | 5 | 0 | 295 s |

This is a small check (15 requests, Q4_K only), not a full RULER run.

### Commands

```sh
# llama.cpp reference tool (needs a built llama.cpp checkout)
LLAMA_CPP_DIR=/path/to/llama.cpp QUANT=Q5_K make all

# short context: one file per article, BF16 reference, then the engine
./bin/Q5_K/ref_logprobs qwen38-27b-bf16.gguf bf16.tsv articles/*.txt --prefill 2 --max-tokens 2048 --gpu-layers 8
./bin/Q5_K/eval_nll q5k.tsv articles/*.txt --prefill 2 --max-tokens 2048 --reference bf16.tsv
./bin/Q5_K/ref_logprobs qwen38-27b-q5k.gguf llq5k.tsv articles/*.txt --prefill 2 --max-tokens 2048 --gpu-layers 30 --reference bf16.tsv

# depth D (8192, 32768, 131072, 258048)
./bin/Q5_K/ref_logprobs qwen38-27b-bf16.gguf bf16_D.tsv wiki.test.raw --prefill D --max-tokens D+2048 --gpu-layers 8
./bin/Q5_K/eval_nll q5k_D.tsv wiki.test.raw --prefill D --max-tokens D+2048 --reference bf16_D.tsv
```

The articles are the test set split at its top-level headings (` = Title = `); 60 have more than 2,000 characters.

## MTP speculative sampling

The engine drafts 3 tokens with the model's MTP head and verifies them with speculative sampling: keep a draft with probability min(1, p/q), else sample from the residual max(p − q, 0). This keeps the output distribution exact in theory. Two checks test it:

| Check | What it does | Result |
|---|---|---|
| `tests/test_sampler.cpp` | 400,000 draws through `verify_draft` with a proposal that has a token outside the target and lacks one of the target's | Each output frequency is within 0.005 of the target; the acceptance rate is the expected 0.4 |
| `tools/check_mtp_sampling` | 3000 full generations per mode (MTP on, MTP off), model-card sampling, first 3 tokens. Run: `./bin/Q5_K/check_mtp_sampling 3000` (52 min) | Two-sample chi-square p-values below |

| Tokens compared | Degrees of freedom | p |
|---|---|---|
| token 1 | 16 | 0.205 |
| token 2 | 13 | 0.424 |
| token 3 | 50 | 0.444 |
| tokens 1–3 together | 129 | 0.326 |

Each test compares the counts of the two modes in a 2 × k table. Token values (or triples) with fewer than 10 samples in both modes together are merged into one "other" cell, so every expected count is at least 5. That is why the joint test has 129 degrees of freedom and not thousands. 51.6% of the drafts were accepted in the MTP run, so drafts decided many of tokens 2 and 3. Limit: no run with a deliberately wrong verifier was made, so the power of this test is not measured.

## Speed

### Method

The client sends streaming OpenAI chat requests to the server: thinking off, temperature 1.0, top-p 0.95, top-k 20, a seed, at most 256 output tokens. The prompt is wikitext-2 text cut to the target length, with a unique tag at the start, so no prefix cache can serve it.

| Metric | Meaning |
|---|---|
| Decode | (output tokens − 1) / time from the first to the last streamed token |
| Prefill | prompt tokens / time to the first token (TTFT) |

Runs: 10 per depth up to 33k, 5 at 131k, 3 at 245k. The tables give the median; the decode range is min–max.

llama.cpp runs `llama-server` with `-c 262144 -fa on -ctk q8_0 -ctv q8_0 --fit on --fit-target 1024 -b 2048 -ub 2048 --jinja -np 1`. `--fit` chooses how many layers go to the GPU. The KV cache is 8-bit, as in the engine. llama.cpp also ran with `-c 40960`: a smaller KV cache leaves VRAM for more layers, which is its best case for short prompts. llama.cpp loads the MTP tensors but does not use them, so it has no speculative decoding.

### Decode, tokens per second

| Prompt tokens | engine Q5_K | engine Q4_K | llama.cpp Q5_K (262k ctx) | llama.cpp Q4_K_M (262k ctx) | llama.cpp Q5_K (40k ctx) | llama.cpp Q4_K_M (40k ctx) |
|---|---|---|---|---|---|---|
| 107 | 15.4 (13.6–18.6) | 37.3 (33.9–41.2) | 4.95 | 5.72 | 9.51 | 13.2 |
| 4,054 | 15.3 (13.4–16.6) | 35.4 (34.2–37.2) | 4.82 | 5.55 | 9.28 | 12.9 |
| 33,478 | 14.7 (13.7–16.3) | 29.7 (28.3–33.3) | 4.13 | 4.64 | 7.97 | 11.4 |
| 130,661 | 13.1 (11.9–14.4) | 24.6 (21.2–28.5) | 2.81 | 3.04 | – | – |
| 244,581 | 11.2 (10.9–11.4) | 19.1 (18.7–19.6) | 2.06 | 2.17 | – | – |

The engine's spread comes from MTP: the share of accepted drafts depends on the text and on the sampling settings (32% to 59% of drafts per request here, at temperature 1.0; a lower temperature or more predictable text gives more). llama.cpp's speed is almost constant.

MTP is part of the engine and cannot be turned off in the server. The median was 2.29 tokens per step (Q5_K) and 2.28 (Q4_K). A step reads the weights once whatever the number of drafts, so without MTP the engine would decode at about the measured speed divided by 2.3: about 6.7 tok/s for Q5_K and 15.5 tok/s for Q4_K at 4k. This is derived, not measured. So for Q5_K against llama.cpp Q5_K at a 262k context, the engine's kernels and CPU/GPU split give about 1.4x (6.7 against 4.8 tok/s), and MTP gives the rest. Against llama.cpp with a 40k context, Q5_K without MTP would be slower (6.7 against 9.3 tok/s): at short context, most of the engine's decode lead comes from MTP.

### Prefill, tokens per second (time to first token)

| Prompt tokens | engine Q5_K | engine Q4_K | llama.cpp Q5_K (262k) | llama.cpp Q4_K_M (262k) | llama.cpp Q5_K (40k) | llama.cpp Q4_K_M (40k) |
|---|---|---|---|---|---|---|
| 4,054 | 2,087 (1.9 s) | 2,314 (1.8 s) | 994 (4.1 s) | 1,070 (3.8 s) | 1,286 (3.2 s) | 1,425 (2.8 s) |
| 33,478 | 1,824 (18.4 s) | 1,933 (17.3 s) | 1,004 (33.3 s) | 1,059 (31.6 s) | 1,252 (26.7 s) | 1,357 (24.7 s) |
| 130,661 | 1,134 (115 s) | 1,178 (111 s) | 730 (179 s) | 754 (173 s) | – | – |
| 244,581 | 781 (313 s) | 803 (305 s) | 551 (444 s) | 566 (432 s) | – | – |

### Memory

| | engine Q5_K | engine Q4_K | llama.cpp Q5_K (262k ctx) | llama.cpp Q4_K_M (262k ctx) |
|---|---|---|---|---|
| Peak VRAM (whole GPU) | 15.7 GB | 15.9 GB | 15.1 GB | 14.7 GB |
| Peak RAM (server process) | 18.1 GB | 15.2 GB | 25.1 GB | 23.3 GB |

### Why decode is this fast, and what limits it

Each decode step reads all weights once. The attention, DeltaNet and the hot half of each FFN are in VRAM. The cold FFN neurons are in host RAM; 8 CPU cores compute part of them, and the GPU streams another part over PCIe. The CPU part is limited by DRAM bandwidth: one layer's slice for Q5_K is 86 MB, and the measured read ceiling is 53 GB/s (1.61 ms per layer); the kernel runs at about 1.9 ms per layer. Q4_K keeps more neurons on the GPU (12,800 of 17,408 per layer, against 5,632 for Q5_K), so the CPU reads fewer bytes and decode is about 2.3x faster. MTP verifies 3 drafts in the same weight pass, which gives about 2.2 tokens per step on these prompts.

## Task evals

To run these evals again, and for the place of the raw samples and logs (`eval-data/`), see [eval.md](eval.md).

These show that the whole server path (chat template, reasoning parser, sampler, stop sequences) gives a working model. They are not a comparison with the model card: the card uses long thinking, and these runs use thinking off or reasoning low, to fit the time budget.

Engine Q4_K, commit `3b5e608`, lm-evaluation-harness 0.4.13 (`local-chat-completions`, `--apply_chat_template`) against the server, one request at a time.

| Task | Setting | Score |
|---|---|---|
| IFEval, all 541 prompts | Thinking off; T 0.7, top-p 0.8, top-k 20, presence penalty 1.5; seed 1 | Prompt strict 81.5% ± 1.7, prompt loose 85.0% ± 1.5; instruction strict 87.1%, loose 89.9% |
| GSM8K (`gsm8k_cot_llama`, first 250, 8-shot) | Thinking off; same sampling; seeds 1, 2, 3 | 94.4%, 95.6%, 95.2% (each ± 1.4) |
| MMLU-Pro (first 20 per subject, 280, 5-shot as turns) | Reasoning low; T 1.0, top-p 0.95, top-k 20; at most 16,384 tokens; seed 1; answer regex allows bold marks | 78.9% ± 2.4 (221 of 280); 80.7% on the 274 readable answers (see below) |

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

```sh
lm_eval --model local-chat-completions \
  --model_args base_url=http://127.0.0.1:8338/v1/chat/completions,model=qwen3.8-27b,num_concurrent=1,tokenized_requests=False \
  --apply_chat_template --tasks ifeval \
  --gen_kwargs temperature=0.7,top_p=0.8,top_k=20,presence_penalty=1.5,max_gen_toks=1280,seed=1
```

## Robustness

Engine Q4_K, server defaults, commit `3b5e608`.

| Check | Result |
|---|---|
| Malformed JSON, a JSON array body, an empty body, raw invalid UTF-8 bytes | 400, server stays healthy |
| Wrong types (`messages` a string, `temperature` a string), negative or huge `max_tokens`, unknown role | 400 with the field named |
| `seed` above 2^64 | The run here gave 200: the server cast a double that was out of range to an integer, which is undefined behavior in C++. Fixed after this run: a seed must be an integer in [0, 2^64), else 400 (see [Failures](#failures-found-during-development)) |
| Prompt of about 600k tokens, plain and streaming | 400 `context_length_exceeded` before any prefill |
| Client leaves during a 100k-token prefill | Prefill stops; the next request is answered in 0.6 s |
| Client leaves during decode | Decode stops; the next request is answered in 0.3 s |
| 60 minutes of mixed traffic: 698 requests (241 short, 134 with 33k-token prompts, 129 tool calls, 97 streams the client leaves early, 97 groups of 4 concurrent requests) | 0 errors; every tool request gave a tool call; VRAM 15,890 MiB at start and end; server RSS 15,519 → 15,562 MiB |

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
| Q4_K is worse than llama.cpp Q4_K_M | The engine uses one format for every matrix; Q4_K_M keeps the most sensitive tensors at Q6_K. KL 0.029 against 0.019. |
| Q5_K is a little worse than llama.cpp Q5_K | KL 0.0102 against 0.0089; top-1 95.4% against 95.8%. The NLL shift is a little better (+0.0117 against +0.0138). |
| One model, one GPU class | Qwen3.8-27B only. Tested only on sm_89 with AVX-512. |
| One request at a time | No batching across requests. |
| ik_llama.cpp | Not compared. |
| Task evals and retrieval | Q4_K only, short thinking, subsets. No GPQA yet, no tool-calling or coding benchmark, no llama.cpp task baseline (it decodes at about 5 tok/s here). |
| MTP-off speed | Derived from tokens per step, not measured: the server has no switch for it. |
