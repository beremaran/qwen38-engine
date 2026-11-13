# Run the task evals

This guide shows how to run the task evals in [benchmarks.md](benchmarks.md) and where to keep their data.

## Keep all data in `eval-data/`

`eval-data/` is in the repository root and Git ignores it. Put every eval run there: the lm-evaluation-harness output, the server log, and any replay of single questions. A result in `benchmarks.md` must have its raw samples and server log in this folder.

```
eval-data/
  lm-eval-venv/               lm-evaluation-harness install (made by the Set up step)
  <task>/<run>/               one folder for each run
    results_*.json            scores from lm_eval
    samples_*.jsonl           one line for each question (needs --log_samples)
    server.log                stderr of qwen38_server for the run
    replay-*.jsonl            single questions that were run again
```

Older data is in the same folder:

| Path | Content |
|---|---|
| `runs/` | Logs and `.tsv` files of the depth, needle, soak, speed and quantize runs in `benchmarks.md` |
| `runs/tasks/` | IFEval, GSM8K (seeds 1 to 3) and MMLU-Pro outputs of the first runs, and the server logs of those runs |
| `ram-tier/2026-11-13/` | Client output and server log of the checkpoint restore run (RAM tier against disk) in `benchmarks.md`. The client is `client.py` in the same folder (a one-off, not a tool): per prompt length, one cold request, three RAM restores, eight 62k fill prompts, then one disk restore. |
| `articles/`, `wikitext-2-raw/`, `w2.zip` | Text inputs for the fidelity and speed runs |
| `gguf-headers/` | Headers of the GGUF files used for the llama.cpp comparison |
| `venv/lmeval/` | Copy of the first harness venv. Its scripts point to `/mnt/warehouse/eval-data/venv/lmeval`, so it does not run from here. Use `lm-eval-venv`. |

The MMLU-Pro runs in `benchmarks.md` are in `eval-data/mmlu-pro/`: `run1-4096` is the first run (4,096 tokens, default regex) and `run2-16384` is the final run.

## Set up

```sh
python3 -m venv eval-data/lm-eval-venv
eval-data/lm-eval-venv/bin/pip install "lm-eval[api]==0.4.13"
```

## MMLU-Pro answer regex

The default regex of the `mmlu_pro` task does not read "The answer is **(D)**." because of the bold marks. Change it in the installed task file before you run:

```sh
sed -i "s/regex_pattern: 'answer is .*/regex_pattern: 'answer is[\\\\s*]*\\\\(?([ABCDEFGHIJ])\\\\)?'/" \
  eval-data/lm-eval-venv/lib/python3*/site-packages/lm_eval/tasks/mmlu_pro/_default_template_yaml
```

Check that the file now shows `answer is[\s*]*\(?([ABCDEFGHIJ])\)?`. This edit is lost when you reinstall the package.

## Run MMLU-Pro

1. Start the server with the same quant as the row in `benchmarks.md`, and write its log to the run folder:

   ```sh
   mkdir -p eval-data/mmlu-pro/run3
   make server
   ./bin/qwen38_server --port 8338 --reasoning low 2> eval-data/mmlu-pro/run3/server.log
   ```

2. Run the harness (20 questions for each of the 14 subjects, 280 in total):

   ```sh
   eval-data/lm-eval-venv/bin/lm_eval --model local-chat-completions \
     --model_args base_url=http://127.0.0.1:8338/v1/chat/completions,model=qwen3.8-27b,num_concurrent=1,tokenized_requests=False \
     --apply_chat_template --fewshot_as_multiturn \
     --tasks mmlu_pro --num_fewshot 5 --limit 20 --log_samples \
     --output_path eval-data/mmlu-pro/run3 \
     --gen_kwargs temperature=1.0,top_p=0.95,top_k=20,max_gen_toks=16384,seed=1
   ```

   The run takes about 1.5 hours at 16,384 tokens (one request at a time, about 20 s for each).

3. Check the server log. Count lines with `done      length`. A `length` line means an answer reached the token limit.

4. Find the answers with no letter: a line of a `samples_*.jsonl` file with `filtered_resps` equal to `["[invalid]"]`. Read each one before you write about it in `benchmarks.md`.

## Other tasks

The IFEval, GSM8K and MMLU-Pro commands are in [benchmarks.md](benchmarks.md#task-evals). GSM8K data goes to `eval-data/gsm8k/<run>/`.

## Run the long-context needle test

The client `tools/longctx_client.py` needs only Python and the wikitext-2 files in `eval-data/wikitext-2-raw/`. Data goes to `eval-data/longctx/<run>/`. The client refuses an output folder that exists. The run takes about 52 minutes (21 requests, 32k, 128k and 250k tokens).

```sh
mkdir -p eval-data/longctx/run2
./bin/qwen38_server --port 8338 --reasoning low 2> eval-data/longctx/run2/server.log &
python3 -I tools/longctx_client.py http://127.0.0.1:8338 eval-data/longctx/run2/client \
  eval-data/wikitext-2-raw/wiki.test.raw eval-data/wikitext-2-raw/wiki.valid.raw | tee eval-data/longctx/run2/client.out
pkill -x qwen38_server
```

Options: `--lengths`, `--depths`, `--seed`. The exit code is 0 when all cases pass, 1 when a case fails or has a server error, 2 for bad arguments or no server. Do not use `pgrep -f` or `pkill -f` with the client name while you wait for it: the pattern also matches your own shell. Method and result: [benchmarks.md](benchmarks.md#long-context-quality-needle-test-with-the-committed-client).

## Run the tool-call test

The client `tools/toolcall_client.py` needs only Python. Data goes to `eval-data/toolcall/<run>/`. The client refuses an output folder that exists. It sends 39 cases (30 that generate, 9 rejections); with `--repeats 3` that is 99 requests, about 2 minutes of requests (the first run took 92 s for the 90 generating requests).

```sh
mkdir -p eval-data/toolcall/run2
./bin/qwen38_server --port 8338 --reasoning low 2> eval-data/toolcall/run2/server.log &
python3 -I tools/toolcall_client.py http://127.0.0.1:8338 eval-data/toolcall/run2/client --repeats 3 | tee eval-data/toolcall/run2/client.out
pkill -x qwen38_server
```

Options: `--repeats` (1 to 50, a rejection case always runs once), `--seed`. Each record in `results.jsonl` has the full request, the raw reply, the calls and the cause of a fail. The exit code is 0 when all pass, 1 when a result fails or has a server error, 2 for bad arguments or no working server. The tests run without a GPU: `ctest -R test_toolcall_client`. Method and result: [benchmarks.md](benchmarks.md#tool-calling-committed-client).

## Run the GPQA Diamond pilot

The dataset `Idavidrein/gpqa` is gated. Set `HF_TOKEN` in the shell environment before you start the harness; never write the token in a file, a log or a command line that is saved. Data goes to `eval-data/gpqa/<run>/`. The server runs with the default `--reasoning xhigh`. The task is `gpqa_diamond_cot_zeroshot` (198 items). The default client timeout of 300 s is too short for long thinking, so set `timeout=7200,max_retries=1` in `--model_args`, and `max_gen_toks=32768` in `--gen_kwargs`. The full commands are in [benchmarks.md](benchmarks.md#gpqa-diamond-pilot-at-xhigh-thinking-on).

- `--limit N` takes the first N items. To take other items, use `--samples '{"gpqa_diamond_cot_zeroshot":[10,11,...]}'` (the two flags do not work together).
- Answer regex: the task has no instruction for the answer format. `strict-match` needs "The answer is " and finds nothing. `flexible-extract` needs a letter in brackets, like `(C)`, and gives `[invalid]` for `\boxed{\text{C}}`. Read every `[invalid]` item (`filtered_resps` in `samples_*.jsonl`) and every item with `done      length` in the server log before you write a score.
- The harness saves only the reply, not the thinking text. Get the thinking length from the `done` line of the server log (`output N (thinking M)`).
- A 32,768-token item takes about 14 minutes. A full run is about 16 hours (9 to 23 hours); run it in the background and wait with `kill -0 <pid>`.
