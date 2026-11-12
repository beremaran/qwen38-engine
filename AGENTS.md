# qwen38-engine

Custom C++/CUDA inference engine for Qwen3.8-27B. See `README.md` for build and
run, `docs/server.md` for the server API, and `docs/benchmarks.md` for the
measured results and their method.

## Agent skills

### Issue tracker

Forgejo issues on `git.kwilabs.net`, driven by the `fj` CLI. See
`docs/agents/issue-tracker.md`.

### Triage labels

Five default triage roles, one label each (`needs-triage`, `needs-info`,
`ready-for-agent`, `ready-for-human`, `wontfix`). See
`docs/agents/triage-labels.md`.

### Domain docs

Single-context: one root `GLOSSARY.md` and one `docs/adr/`. See
`docs/agents/domain.md`.

## Eval data

- Raw eval data (samples, logs, `.tsv` files, text inputs) is in `eval-data/`. Git ignores it. `docs/eval.md` lists the content and shows how to run the task evals again.
- A number in `docs/benchmarks.md` comes from a run in `eval-data/`. Open the samples and the server log before you write about the cause of a result.
- Keep the data of every new eval run in `eval-data/<task>/<run>/`, with the server log.
