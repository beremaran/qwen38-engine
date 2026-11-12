# Issue tracker: Forgejo

Issues and specs for this repo live as Forgejo issues on `git.kwilabs.net`.
Use the `fj` CLI for all operations. Auth is already configured
(`fj auth list` shows `git.kwilabs.net`). Run every `fj` command from inside a
clone; `fj` infers the repo from the local `origin` remote.

## Conventions

- **Create an issue**: `fj issue create "<title>" --body "<text>"`.
  This `fj` has no `--body-file` and no `--no-template`. For a multi-line body,
  write the text to a file and pass it with `--body "$(cat <path>)"`.
- **Read an issue**: `fj issue view <number>`.
- **List issues**: `fj issue search`. Open issues by default. Filters:
  `-s <open|closed|all>`, `-l <labels>`, `-a <assignee>`, `-c <creator>`,
  `-m <milestones>`, `--all` for every page.
- **Comment on an issue**: `fj issue comment <number> "<text>"`. The body is
  the second argument; there is no `--body-file`.
- **Apply / remove labels**: `fj issue edit <number> labels --add "<label>"`
  and `--rm "<label>"`. The label must already exist; `--add` does not create
  it and fails with `'<label>' doesn't exist`. See the note below.
- **Create a label** (no `fj` command for this): POST to the Forgejo API. The
  repo token is in `~/.fj-key-for-issues`:
  `curl -X POST https://git.kwilabs.net/api/v1/repos/beremaran/qwen38-engine/labels -H "Authorization: token $(cat ~/.fj-key-for-issues)" -H "Content-Type: application/json" -d '{"name":"<name>","color":"#<hex>"}'`
- **Set a milestone**: `fj issue edit <number> milestone <name>`,
  or `--unset` to clear it.
- **Assign**: `fj issue assign <number> <user>` and
  `fj issue unassign <number> <user>`.
- **Close**: `fj issue close <number>`. This takes no message, so post the
  explanation first with `fj issue comment <number> "<text>"`, then close.

## Pull requests as a triage surface

**PRs as a request surface: no.** Set this to `yes` if this repo treats
external pull requests as feature requests. `/triage` reads this flag.

When set to `yes`, PRs run through the same labels and states as issues, using
the `fj pr` equivalents:

- **Read a PR**: `fj pr view <number>`.
- **List external PRs for triage**: `fj pr search`, then keep only PRs whose
  author is not a collaborator (a contributor's PR, not a maintainer's in-flight work).
- **Comment**: `fj pr comment <number> "<text>"`.
- **Status / CI**: `fj pr status <number>`. Add `--wait` to block until checks finish.
- **Close / merge**: `fj pr close <number>` and `fj pr merge <number>`.

Forgejo numbers issues and PRs separately, so `#42` is unambiguous once you
know which surface the maintainer means.

## When a skill says "publish to the issue tracker"

Create a Forgejo issue with `fj issue create`.

## When a skill says "fetch the relevant ticket"

Run `fj issue view <number>`.
