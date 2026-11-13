# Eval coverage gaps

Date of this page: 2026-11-12. Repo commit for code claims: `d17f1f1`.
This page is a historical record. It records an opinion (the chief-of-staff assessment of 2026-11-12) and a plan (the user decision of 2026-11-12). The opinion is not a measured result.

Limit of the assessment: the chief of staff did not read again the fidelity data in `eval-data/fidelity` for it. The "existing evidence" list below comes from earlier reports, not from a new check of that data.

## 1. Existing evidence (as reported on 2026-11-12)

| Evidence | Result as reported | Source |
|---|---|---|
| NLL and logprob fidelity tools | Exist. Data in `eval-data/fidelity`. Not re-read on 2026-11-12. | `docs/benchmarks.md`, `eval-data/fidelity` |
| MTP chi-square test | p from 0.17 to 0.75 | `docs/benchmarks.md` (commit `31af0d3`) |
| Soak test | 60 minutes | `docs/benchmarks.md` (commit `e466ff2`) |
| ctx262k run | Measures speed only | `docs/benchmarks.md` |
| IFEval, GSM8K, MMLU-Pro | Thinking off, or reasoning low | `docs/benchmarks.md`, `docs/wiki/model-card-evals.md` |

## 2. Gaps by priority (opinion, 2026-11-12)

| Priority | Gap | Reason |
|---|---|---|
| 1 | The default `xhigh` mode has no task eval. The thinking length at `xhigh` is not measured. | All task evals use thinking off or reasoning low. The card default is `xhigh` (`docs/wiki/model-card-evals.md`, section 1). |
| 2 | Long-context quality is not tested. | The ctx262k run measures speed only. The memory notes record that fp16 attention lost quality at depth. A speed run cannot find a quality loss. |
| 3 | Tool calling is not tested. | No eval or test of tool-call output exists in the evidence list. |
| 4 | Sample size is small. | 280 items give about plus or minus 5 points at 95% confidence. The MMLU-Pro move of 3.5 points (4096 to 16384 token budget) is inside this noise. |
| 5 | No unquantized baseline from the same harness. | A score from the Q4_K build has no reference score from the same harness. A gap to the card cannot be assigned to quantization or to the harness. |

## 3. Plan (user decision, 2026-11-12)

| Step | Work |
|---|---|
| 1 | Long-context quality check. |
| 2 | Tool-call test. |
| 3 | GPQA Diamond `xhigh` pilot, 10 to 20 items. |

This decision reverses the earlier answer "not right now" for the GPQA pilot (`docs/wiki/model-card-evals.md`, section 5).

Open dependency, checked 2026-11-12: the GPQA dataset (`Idavidrein/gpqa`) is not in the local Hugging Face cache. The pilot needs access to the dataset.

## 4. Status update (2026-11-12, later the same day)

Plan step 1 is done: see [longctx-quality.md](longctx-quality.md). This page keeps the original opinion and plan as written.

Plan step 2 is done: see [toolcall-quality.md](toolcall-quality.md) (2026-11-12, repo commit `41c0ac1` plus the client commit). Result: 93 of 99 results passed on easy single-step cases, with one engine parser bug found. Gap 3 is closed for single-step calls only; chains of calls, long context and thinking on are still untested.

Plan step 3 is done as a pilot: see [gpqa-xhigh-pilot.md](gpqa-xhigh-pilot.md) (2026-11-12, repo commit `74ba08f`). Result: 20 items at `xhigh`, mean 12,075 output tokens and 286 s for each item, 3 of 20 items cut at the 32,768-token cap, 12 of 20 right by the harness and 15 of 20 by my reading. Gap 1 is closed for thinking length and time only. There is still no full GPQA score. The dataset dependency above is solved: the venv downloads it with `HF_TOKEN`.

## 5. Owner decision on the full GPQA run (2026-11-12)

History note: this section adds a claim. Sections 1 to 4 are not changed.

On 2026-11-12 the owner declined the full run of 198 GPQA Diamond items at `xhigh`. The numbers come from the pilot page ([gpqa-xhigh-pilot.md](gpqa-xhigh-pilot.md), section 3, repo commit `86d380d`): estimate 15.8 hours, 95% bootstrap interval 9.2 to 23.0 hours, about 15% of items (3 of 20) cut at the 32,768-token cap. Gap 1 stays closed for thinking length and time only.

## 6. Status of the five gaps (2026-11-13, repo commit `b3ab97c`)

History note: this table supersedes the statements of section 2 about what is open, and the "closed" wording of section 4 where the table is narrower. Those sections are not edited.

| Gap | Status on 2026-11-13 | Evidence |
|---|---|---|
| 1. No task eval at `xhigh` | Pilot only (20 items). Full run declined on 2026-11-12 (section 5). | [gpqa-xhigh-pilot.md](gpqa-xhigh-pilot.md), `86d380d` |
| 2. Long-context quality not tested | Done for the easy case: needle test, 21 of 21 passed, one sample per cell. | [longctx-quality.md](longctx-quality.md), `41c0ac1` |
| 3. Tool calling not tested | Done for single-step cases: 98 of 99 passed in run 3. Two parser bugs found and fixed. Chains, long context and thinking on are not tested. | [toolcall-quality.md](toolcall-quality.md), [tool-call-parser-fixes.md](tool-call-parser-fixes.md), `d8c82d7` |
| 4. Small sample size | Untouched. | No commit |
| 5. No unquantized baseline from the same harness | Untouched. | No commit |

## Sources

- `docs/wiki/model-card-evals.md`
- `docs/benchmarks.md`
- `eval-data/` (git ignores it)
- Project memory notes (Q4_K speed work)
