# Wiki index

This wiki is a historical record. Each claim has a date. A claim about code names the repo commit. Last update: 2026-11-13, repo commit `b3ab97c`.

## Evaluation

| Page | Summary |
|---|---|
| [model-card-evals.md](model-card-evals.md) | What the model card reports (2026-11-12), what our own task evals measured on 2026-11-11 and 2026-11-12, which card benchmarks we can run, and the user decisions of 2026-11-12. |
| [eval-coverage-gaps.md](eval-coverage-gaps.md) | Chief-of-staff opinion of 2026-11-12 on gaps in eval evidence, ranked, and the user plan of 2026-11-12 (long-context quality, tool calls, GPQA xhigh pilot). Sections 5 and 6 (2026-11-13): GPQA full-run decision and a status table of the five gaps. |
| [longctx-quality.md](longctx-quality.md) | Needle test at about 30k, 128k and 250k tokens with the committed client (2026-11-12): design, result (21 of 21 passed, one sample per cell) and limits. Closes the first step of the plan in the coverage-gaps page. |
| [toolcall-quality.md](toolcall-quality.md) | Tool-call test with the committed client (2026-11-12): design, result (93 of 99 passed; one parser bug with `False`, one format limit, one model refusal) and limits. Section 6 (2026-11-13): run 2 after the parser fixes, 95 of 99, no new failure. Section 7: case `escape-call-markup` rewritten, run 3 98 of 99. Closes the second step of the plan in the coverage-gaps page. |
| [gpqa-xhigh-pilot.md](gpqa-xhigh-pilot.md) | GPQA Diamond pilot at `xhigh` (2026-11-12, 20 items): thinking length (mean 12,075 tokens), time (286 s each, full run about 16 h), 3 of 20 items at the 32,768-token cap, extraction misses, accuracy with its wide interval. Closes the third step of the plan in the coverage-gaps page. Section 5: the owner declined the full 198-item run on 2026-11-12. |
| [tool-call-parser-fixes.md](tool-call-parser-fixes.md) | Issues #42 and #43 (2026-11-12), the owner decision on #43, fix commits `582397b` and `aa2d823`, the lint fix `10f3cb2`, the case rewrite `d8c82d7`, and run 1 to 3 results (93, 95, 98 of 99). |
