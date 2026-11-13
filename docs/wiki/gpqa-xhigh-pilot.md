# GPQA Diamond pilot at xhigh

Date of this page: 2026-11-12. Repo commit for code claims: `74ba08f` (engine and server unchanged by this work). Full method, per-item table and numbers: [benchmarks.md](../benchmarks.md#gpqa-diamond-pilot-at-xhigh-thinking-on). This page is a historical record.

## 1. Why (2026-11-12)

[eval-coverage-gaps.md](eval-coverage-gaps.md) ranks "the default `xhigh` mode has no task eval" as gap 1. The user plan of 2026-11-12 sets a GPQA Diamond pilot of 10 to 20 items as step 3. The goal: measure the real thinking length, the time for each item, and whether the answer extraction works with long thinking.

## 2. What was done (2026-11-12)

| Step | Result |
|---|---|
| Preflight | GPU idle, no server. `ctest` in `build`: 27 of 27 passed. `test_toolcall_client` was not in the list: the build folder had an old CMake configure. `CMakeLists.txt` already registers it (line 165). After `cmake .` in `build`, 28 tests are listed and `test_soak_client`, `test_longctx_client`, `test_toolcall_client` pass. No file changed. |
| Dataset | `Idavidrein/gpqa` config `gpqa_diamond` (198 items) downloads with the harness venv and the `HF_TOKEN` of the shell. The token was not printed or saved. |
| Run | Task `gpqa_diamond_cot_zeroshot`, `--reasoning xhigh`, temperature 1.0, top_p 0.95, top_k 20, seed 1, `max_gen_toks=32768`. Items 0 to 9 took 38.7 minutes (3.9 minutes each, under the 6 minutes limit), so items 10 to 19 were added with `--samples`. Total 95.5 minutes. |
| Data | `eval-data/gpqa/pilot1/` (items 0 to 9, plus the server log of both batches) and `eval-data/gpqa/pilot2/` (items 10 to 19). |

## 3. Result (2026-11-12)

| Quantity | Value |
|---|---|
| Output tokens for each item | mean 12,075; median 7,757; max 32,768 (cap) |
| Thinking tokens for each item | mean 11,719; median 7,299 |
| Time for each item | mean 286 s; median 176 s; range 24 s to 827 s |
| Speed | 42.2 output tokens per second |
| Items at the token limit | 3 of 20; the reply is empty; 43% of all time |
| Accuracy | Harness 12 of 20 (60%); my reading 15 of 20 (75%); 15 of 17 finished items. n = 20: the 95% interval is 39% to 78% (harness) and 53% to 89% (my reading). |
| Extraction | `strict-match` 0 of 20. `flexible-extract` missed 3 right answers written as `\boxed{\text{A}}`. Thinking length did not disturb extraction: the reply is separate and short. |
| Full run, 198 items | 15.8 hours; bootstrap 95% interval 9.2 to 23.0 hours; a higher token cap makes it longer |

## 4. Limits (2026-11-12)

- 20 items, one sample each. The accuracy has a wide interval and is not a GPQA score.
- A cap of 32,768 tokens cuts 15% of items. The accuracy and the time are for this cap. I did not read the thinking of the 3 cut items, so I do not know if they were loops or long valid work.
- The scoring regex of the task is weak (see section 3). The "my reading" number is one person's reading of the final answer, not a second grader.
- No unquantized baseline and no card number from the same harness, so this does not say if the engine is below the model card.
- The shuffle of the answer order comes from the harness seed. I did not check that batch 2 had the same shuffle as a one-batch run would have.

## Sources

- `docs/benchmarks.md`, section "GPQA Diamond pilot at xhigh (thinking on)"
- `docs/eval.md`, section "Run the GPQA Diamond pilot"
- `eval-data/gpqa/` (git ignores it)

## 5. Owner decision on the full run (2026-11-12)

History note: this section adds a claim. Sections 1 to 4 are not changed.

On 2026-11-12 the owner declined the full run of 198 items at `xhigh`. The numbers behind the decision are in section 3 (repo commit `86d380d`):

| Quantity | Value |
|---|---|
| Measured estimate for 198 items | 15.8 hours |
| Bootstrap 95% interval | 9.2 to 23.0 hours |
| Items cut at the 32,768-token cap | 3 of 20 (15%) |

No full GPQA Diamond score exists as of 2026-11-13 (repo commit `b3ab97c`). The pilot stays the only GPQA evidence.
