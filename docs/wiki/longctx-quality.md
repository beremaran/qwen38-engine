# Long-context quality: needle test

Date of this page: 2026-11-12. Repo commit for code claims: `8eb371c` (engine source last changed in `e466ff2`). The client and its tests are in the commit that adds this page.
This page is a historical record. The numbers are in `docs/benchmarks.md`, section "Long-context quality (needle test with the committed client)". This page does not copy them.

## 1. Why (2026-11-12)

`docs/wiki/eval-coverage-gaps.md` ranks "long-context quality is not tested" as gap 2. The user plan of 2026-11-12 puts it as step 1. The ctx262k run measured speed only.

## 2. What was built (2026-11-12)

| Item | Path |
|---|---|
| Client | `tools/longctx_client.py` (standard library only) |
| Tests, no GPU | `tests/test_longctx_client.py`, ctest name `test_longctx_client` |
| Run guide | `docs/eval.md`, section "Run the long-context needle test" |
| Raw data (git ignores it) | `eval-data/longctx/run1/` |

Design choices:

| Choice | Reason |
|---|---|
| Random 12-character code, no `0 1 I L O` | The model cannot guess it. No loss from look-alike characters. |
| Filler from wikitext-2 in `eval-data/` | Real text, no network. The code is checked to be absent from the filler. |
| Exact match after removal of markup | The task is retrieval. Extra words and a distractor code are fails. |
| A different id line at the start of each prompt | The server must not reuse a cached prefix. |
| Thinking off, model-card instruct sampling sent by the client | Same as the other task evals. The record shows the sampling used. |
| Server errors are results, three in a row stop the run | A dead server must not fill the file. Bad arguments and a length above the server context give exit code 2 before any request. |

## 3. Result of run1 (2026-11-12)

| Item | Value |
|---|---|
| Cases | 21: for 3 lengths (about 30k, 128k, 250k tokens), 5 depths, 1 distractor, 1 multi-needle |
| Passed | 21 of 21 |
| Server errors | 0. The server log has 21 `done stop` lines and no error or warning line. |
| Time | 51.6 minutes for the requests: 15 to 17 s, 104 to 113 s and 317 to 325 s for each request at the three lengths |
| Build and flags | Q4_K, defaults (`--kv-window 65536`, `--kv-sparse-budget 2048`), `--reasoning low` with thinking off in each request |

## 4. Limits of this result (2026-11-12)

- One sample for each cell. 7 of 7 for a length has a lower 95% bound of about 65% (Wilson); 21 of 21, about 84%.
- A single random code in unrelated text is the easy retrieval case. The earlier variable-tracking test (`docs/server.md`, "Sparse cold attention") failed at about 112k tokens with exact and with sparse attention, and run1 does not repeat it.
- One filler type (English encyclopedia text).
- No fault was injected into the engine to show that the check fails on a broken engine. The unit tests show only that the scorer rejects wrong answers.
- The result is for the sparse attention default. The 32k prompts fit in the VRAM window; the 128k and 250k prompts use the CPU cold attention.
- The tests for the client also hold a known trap for the person who waits for the run: `pgrep -f longctx_client.py` matches the waiting shell itself.

## Sources

- `docs/benchmarks.md` (section "Long-context quality (needle test with the committed client)")
- `docs/eval.md`
- `docs/wiki/eval-coverage-gaps.md`
- `eval-data/longctx/run1/` (git ignores it)
