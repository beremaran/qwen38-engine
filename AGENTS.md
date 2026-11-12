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
