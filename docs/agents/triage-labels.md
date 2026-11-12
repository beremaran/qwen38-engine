# Triage Labels

The skills speak in terms of five canonical triage roles. This file maps those
roles to the actual label strings used in this repo's Forgejo tracker.

| Role in skills        | Label in our tracker | Meaning                                  |
| --------------------- | -------------------- | ---------------------------------------- |
| `needs-triage`        | `needs-triage`       | Maintainer needs to evaluate this issue  |
| `needs-info`          | `needs-info`         | Waiting on reporter for more information |
| `ready-for-agent`     | `ready-for-agent`    | Fully specified, ready for an AFK agent  |
| `ready-for-human`     | `ready-for-human`    | Requires human implementation            |
| `wontfix`             | `wontfix`            | Will not be actioned                     |

When a skill mentions a role (for example "apply the AFK-ready triage label"),
use the matching label string from this table, then apply it with
`fj issue edit <number> labels --add "<label>"`.

Labels must exist before they can be applied. `fj` has no label-creation
command, and `fj issue edit <n> labels --add` does NOT create a missing label:
it fails with `'<label>' doesn't exist`. Create a label first through the
Forgejo API, then apply it. The repo token is in `~/.fj-key-for-issues`:

    curl -X POST https://git.kwilabs.net/api/v1/repos/beremaran/qwen38-engine/labels \
      -H "Authorization: token $(cat ~/.fj-key-for-issues)" \
      -H "Content-Type: application/json" \
      -d '{"name":"ready-for-agent","color":"#2da44e","description":"Fully specified, ready for an AFK agent"}'

All seven labels (the five states plus `bug` and `enhancement`) already exist
on the repo as of the first triage pass.

Every triaged issue carries exactly one state label and one category label
(`bug` or `enhancement`).

Edit the "Label in our tracker" column to match any vocabulary you actually use.
