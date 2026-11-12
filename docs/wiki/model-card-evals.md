# Model card evals and our evals

Date of this page: 2026-11-12. Repo commit for code claims: `d17f1f1`.
This page is a historical record. Sources are cited by path. The numbers stay in the sources; this page does not copy them.

## 1. What the model card states (checked 2026-11-12)

Source: `model/README.md`, section "Benchmark Results".

| Item | Card statement |
|---|---|
| Thinking | On by default. |
| Reasoning level | `xhigh` is the default. Other levels: `medium`, `low`. |
| Sampling, thinking mode | T 1.0, top_p 0.95, top_k 20, min_p 0.0 (section "API Usage"). |
| Sampling in the table footnotes | Only the agentic rows (SWE-bench Pro, DeepSWE 1.1, QwenSWEBench) state sampling in their footnotes. The other rows state none. |
| Harness | The agentic rows use the Claude Code harness. |
| Judges | HLE is judged by GPT-4o. Vision2Web is judged by `gpt-5.4-2026-03-05`. |
| Missing cells | The card says `--` means "not yet available or not applicable". |

Text benchmarks in the card table: Terminal Bench 2.1, SWE-bench Pro, NL2Repo-Bench, DeepSWE 1.1, QwenSWEBench, CoWorkBench, JobBench, Agents' Last Exam, IFBench, GPQA Diamond, HLE, LiveCodeBench v6. The card also has a vision table.

## 2. Our runs (data of 2026-11-11 and 2026-11-12)

Sources: `docs/benchmarks.md` (section "Task evals", engine commit `3b5e608` for IFEval and GSM8K, `528b220` for the final MMLU-Pro run), `docs/eval.md`, and the result files in `eval-data/`.

| Task | Result | Time | Data |
|---|---|---|---|
| IFEval, 541 prompts, thinking off | 81.5% prompt strict | 1.2 h (4,314 s in the result file) | `eval-data/runs/tasks/ifeval/` |
| GSM8K, first 250, 8-shot, thinking off, seeds 1 to 3 | About 95% (94.4%, 95.2%, 95.6% in `docs/benchmarks.md`) | 19 min for seed 1 (1,158 s) | `eval-data/runs/tasks/gsm8k_s1/` to `gsm8k_s3/` |
| MMLU-Pro, 280 items (20 for each of 14 subjects), reasoning low | 78.9% (221 of 280) | 88 min (5,294 s) | `eval-data/mmlu-pro/run2-16384/` |

Notes, checked 2026-11-12:

- None of these three tasks is in the card table. They are not a comparison with the card.
- The card uses long thinking. These runs use thinking off or reasoning low, to fit the time budget (`docs/benchmarks.md`).
- GSM8K and MMLU-Pro are subsets (`--limit`). They are not full-benchmark scores.
- The IFEval and GSM8K sampling is the card instruct mode (T 0.7, top_p 0.8). It is not the thinking-mode sampling.
- Dates: the result files of IFEval and GSM8K carry 2026-11-11. The result file of the final MMLU-Pro run carries 2026-11-12T12-57. The first MMLU-Pro run (`run1-4096`) carries 2026-11-11T19-00. So the final MMLU-Pro run is dated 2026-11-12, not 2026-11-11.

## 3. Which card benchmarks we can run (assessed 2026-11-12)

| Card benchmark | Feasible? | Reason, checked 2026-11-12 |
|---|---|---|
| GPQA Diamond | Yes, with work | lm-evaluation-harness 0.4.13 in `eval-data/lm-eval-venv` has `gpqa_diamond_generative_n_shot` (dataset `Idavidrein/gpqa`). The dataset is not in the local Hugging Face cache (cache holds `mmlu-pro`, `if_eval`, `gsm8k` only), so the run needs Hugging Face access. The GPQA CoT task configs set temperature 0.0 (`do_sample: false`), so the run needs a temperature override to the card sampling. |
| IFBench | Needs a new task | No IFBench task in lm-evaluation-harness 0.4.13 at the venv path above. |
| LiveCodeBench v6 | Needs a sandbox | No LiveCodeBench task in the harness. Running model code needs a sandbox. |
| HLE | No | The card judge is GPT-4o. We have no judge. |
| Agentic rows (Terminal Bench, SWE-bench Pro, NL2Repo, DeepSWE, QwenSWEBench, CoWorkBench, JobBench, Agents' Last Exam) | No | They need the Claude Code harness or in-house benchmarks, long runs and sandboxes. |
| Vision table | No | The engine has no vision path. `docs/benchmarks.md` (2026-11-12) reports no vision eval. |

The statements about the harness tasks come from a directory listing of the installed package on 2026-11-12. The statement about the vision path is from the absence of a vision eval in `docs/benchmarks.md`; it is not a code check.

## 4. Time estimates (2026-11-12)

| Run | Estimate | Basis |
|---|---|---|
| GPQA Diamond, reasoning low | About 1.5 to 3 h | ASSUMED. Scaled from the measured MMLU-Pro low run (88 min for 280 items). |
| GPQA Diamond, `xhigh` | About 9 to 31 h | ASSUMED. No `xhigh` measurement exists in `eval-data/` or `docs/benchmarks.md` on 2026-11-12. |

Do not cite the estimates as results.

## 5. User decisions (2026-11-12)

| Proposal | Decision |
|---|---|
| Keep the wiki in `docs/wiki/` | Accepted. |
| GPQA `xhigh` pilot | Declined: "not right now". |
| IFBench task | Declined: "not right now". |

The GPQA decision was reversed later on 2026-11-12. See [eval-coverage-gaps.md](eval-coverage-gaps.md).

## Sources

- `model/README.md`
- `docs/benchmarks.md`
- `docs/eval.md`
- `docs/server.md` (reasoning levels and defaults)
- `eval-data/` (git ignores it)
