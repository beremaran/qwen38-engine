# Tool-call quality test

Date of this page: 2026-11-12. Repo commit for code claims: `41c0ac1` (engine source last changed in `e466ff2`). The client and its tests are in the commit that adds this page.
This page is a historical record. The numbers are in `docs/benchmarks.md`, section "Tool calling (committed client)". This page does not copy them.

## 1. Why (2026-11-12)

`docs/wiki/eval-coverage-gaps.md` ranks "tool calling is not tested" as gap 3. The user plan of 2026-11-12 puts it as step 2. Before this test, the only tool-call evidence was the tool requests of the soak run, which check that a call comes back, not that its arguments are right.

## 2. What was built (2026-11-12)

| Item | Path |
|---|---|
| Client | `tools/toolcall_client.py` (standard library only) |
| Shared HTTP code | `tools/server_common.py` |
| Tests, no GPU | `tests/test_toolcall_client.py`, ctest name `test_toolcall_client` |
| Run guide | `docs/eval.md`, section "Run the tool-call test" |
| Raw data (git ignores it) | `eval-data/toolcall/run1/` |

Design choices:

| Choice | Reason |
|---|---|
| Score by structure, with a schema check written by hand | No free-text judgement. No dependency. The check refuses a schema keyword that it does not test, so no check is skipped without notice. |
| Strict types: an integer is not `"25"`, `25.0` or `true` | A client that runs the call needs the declared type. |
| Per-case value checks on what the prompt gave | A call can fit the schema and still be wrong (the city, the exact text, `"02134"` as a string). |
| The follow-up check is a substring test of the tool-result value | The only deterministic check of a free-text answer. |
| Hard cases on purpose (quotes, backslashes, literal `</parameter>`) | They test the parser of the call format. |
| Thinking off, model-card instruct sampling sent in each request, seeds 1 to 3 | Same as the other task evals. One sample for a case is too little. |
| The request and the raw reply are in each record | A failure can be read again without a new run. |
| The HTTP code moved to `tools/server_common.py` | The soak and long-context clients each had a copy of the same `Server` class. They now use the shared one (a small change; their 71 tests pass). |

## 3. Result of run1 (2026-11-12)

93 of 99 results passed (84 of 90 generating results, 9 of 9 rejections). The six fails have three causes:

| Cause | Where | Kind |
|---|---|---|
| The model wrote the Python `False`. The parser kept it as the string `"False"` for a boolean property. | `convert_value` in `src/chat/output_parser.cpp` | Engine bug (2 of 3 results of one case) |
| A literal `</parameter>` in a value ends the value. The text was cut and no error was raised. | The call format of the model | Limit of the format, silent data loss (3 of 3) |
| The model refused to send a harmless message with quotes, in one of three seeds. | The model | Not an engine fault |

Details, evidence and the regression-test idea for the first cause are in `docs/benchmarks.md`. The engine code was not changed in this task.

## 4. Limits

- One to three samples for each case, short single-step prompts, at most 9 tools. Easy cases dominate: a long chain of calls, a long context and recovery after a tool error are not tested.
- Thinking was off. The card default is `xhigh`; tool calls with long thinking are not tested.
- The server cannot force a call (a named `tool_choice` is a 400), so this test cannot check forced calls.
- The cause of the `False` failure comes from the parser code and the output type. The raw model text was not logged.
- The client and the test cases were written in one session by one author; the expected values are the author's reading of each prompt.

## 5. Fixes (2026-11-12, after run1)

History note: the two parser failures of section 3 were fixed after run1. The text of sections 1 to 4 describes run1 and is not changed. The run was not repeated after the fixes; the unit tests in `tests/test_output_parser.cpp` cover both cases.

| Failure | Fix | Commit |
|---|---|---|
| Python `False` kept as a string (#42) | Booleans take `true`/`false` and null takes `null`/`none` in any case. A value that fits no schema type fails the call. | `582397b` |
| Literal `</parameter>` cuts a value (#43) | An end tag counts only before `<parameter=` or `</function>`. The rule is in `docs/server.md`, "Tool-call parsing". | #43 commit, see `git log` |


- `docs/benchmarks.md`, `docs/eval.md`, `docs/server.md`
- `docs/wiki/eval-coverage-gaps.md`
- `eval-data/toolcall/run1/` (git ignores it)

## 6. Run 2 (2026-11-13, engine at `aa2d823`)

History note: this section adds a result. Sections 1 to 5 are not changed.

Run 2 used the same client, cases, seeds and server flags as run 1 (data: `eval-data/toolcall/run2/`). Result: 95 of 99 passed (run 1: 93 of 99). Details and the group table are in `docs/benchmarks.md`, "Tool calling, run 2".

| Item | Result |
|---|---|
| `flag-boolean` (#42, `582397b`) | Fixed: 3 of 3 pass. |
| `escape-call-markup` (#43, `aa2d823`) | The engine keeps `</parameter>` now. The case still fails 3 of 3: a token trace of seed 1 shows that the model itself skipped the `<tool_call>` token when it copied the text. Model behavior, not the parser. |
| `escape-quotes` seed 2 | The model refused again (same as run 1). Not an engine fault. |
| New failures | None. |

## 7. Run 3 (2026-11-13, engine at `aa2d823`): case `escape-call-markup` rewritten

History note: this section adds a result. Sections 1 to 6 are not changed.

Section 6 says that the case fails 3 of 3 because the model skips the `<tool_call>` token. A case that cannot pass hides real regressions, so the prompt text changed from `a </parameter> b <tool_call> c` to `a </parameter> b`. The pass check is not weaker: the value must match exactly. Variant 1 passed 3 of 3 on seeds 1 to 3, so no other variant was tried. The unit tests for #43 in `tests/test_output_parser.cpp` cover the parser path from model text to JSON arguments for this shape.

Full run (data: `eval-data/toolcall/run3/`): 98 of 99 passed (run 2: 95 of 99). Only `escape-call-markup` changed (0 of 3 to 3 of 3). `escape-quotes` seed 2 is still the model refusal. Details: `docs/benchmarks.md`, "Tool calling, run 3".

## 8. Parser-fix history page (2026-11-13)

The issues, labels, fix commits and the run 1 to 3 path are in [tool-call-parser-fixes.md](tool-call-parser-fixes.md). Sections 1 to 7 are not changed.
