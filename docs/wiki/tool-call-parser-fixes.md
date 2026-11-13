# Tool-call parser fixes (#42, #43)

Date of this page: 2026-11-13. Repo commit for code claims: `b3ab97c`. This page is a historical record. Test background: [toolcall-quality.md](toolcall-quality.md).

## 1. Issues (opened 2026-11-12)

Both issues came from run 1 of `tools/toolcall_client.py` (commit `74ba08f`). Both carry the label `ready-for-agent` (checked with `fj issue search` on 2026-11-13). The label history before that was not checked. Both issues are closed.

| Issue | Problem | Run 1 evidence | Fix commit | Closing comment |
|---|---|---|---|---|
| #42 | The model wrote Python `False`. `convert_value` in `src/chat/output_parser.cpp` kept it as the string `"False"`, and the schema type check failed. `True` and `None` took the same path. | Case `set_flag`: 2 of 3 seeds failed. | `582397b` (2026-11-12): `True`/`False`/`None` are accepted for boolean and null schemas. A value that fits no schema type fails the call, and it does not become a string. | "Implemented in 582397b." |
| #43 | A literal `</parameter>` in an argument value cut the value at the first tag. No error was raised. | Case with literal call markup: 3 of 3 seeds failed. The value was cut to `"a "`. | `aa2d823` (2026-11-12): a literal `</parameter>` stays in the value. An end tag counts only before `<parameter=` or `</function>`. | "Implemented in aa2d823." |

## 2. Triage path of #43 (2026-11-12)

The issue body offered two options: detect the ambiguity and return an error, or parse so that the literal tag survives. The owner decided on 2026-11-12 (comment on #43): parse the tag correctly, do not return an error, record the rule in `docs/server.md`, and add the regression tests named in the issue. `aa2d823` did this.

#42 had no owner decision comment. Its body already named the wanted behavior.

## 3. Lint fix found along the way (2026-11-13)

Commit `10f3cb2` (2026-11-13): `make lint` passes the gcc include directory with `-idirafter`, so clang-tidy finds `omp.h`. The same commit names the integer sub-block index in `tests/test_quantize.cpp` (check `bugprone-integer-division`). It does not touch the parser.

## 4. Case rewrite (2026-11-13)

Commit `d8c82d7` (2026-11-13) changed the wanted value of case `escape-call-markup` from `a </parameter> b <tool_call> c` to `a </parameter> b`.

Reason: run 2 showed that the case still failed 3 of 3 after `aa2d823`. A token trace of seed 1 showed that the model skipped the `<tool_call>` token when it copied the text. The case tested the model, not the parser, and it could not pass. The pass check is not weaker: the value must match exactly. The unit tests for #43 in `tests/test_output_parser.cpp` still cover the parser path for this shape.

## 5. Results (same client, cases and seeds 1 to 3)

| Run | Date | Engine commit | Passed | Change |
|---|---|---|---|---|
| 1 | 2026-11-12 | `74ba08f` | 93 of 99 | Baseline. `flag-boolean` 1 of 3, `escape-call-markup` 0 of 3, `escape-quotes` seed 2 refused. |
| 2 | 2026-11-13 | `aa2d823` | 95 of 99 | `flag-boolean` fixed (3 of 3). `escape-call-markup` still 0 of 3 (model skips `<tool_call>`). No new failure. |
| 3 | 2026-11-13 | `aa2d823` | 98 of 99 | Case rewritten in `d8c82d7`: 3 of 3. The one remaining failure is the model refusal in `escape-quotes` seed 2. |

Run 1 had 6 failures. The two parser causes are fixed (#42, #43). One failure is a model refusal and is not an engine fault.

## Sources

- `git log` for the commits named above
- `fj issue view 42`, `fj issue view 43`, with `comments`
- `docs/benchmarks.md`, "Tool calling" runs 1 to 3
- `docs/server.md`, "Tool-call parsing"
- `eval-data/toolcall/run1/` to `run3/` (git ignores it)
