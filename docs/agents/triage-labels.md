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
use the matching label string from this table, then apply it through the
Forgejo API (see below). This `fj` has no label command.

Labels must exist before they can be applied. `fj` has no command to create
or apply labels. Use the Forgejo API with the repo token. The token file
`~/.fj-key-for-issues` is not on every machine. If it is missing, ask the user.

    B=https://git.kwilabs.net/api/v1/repos/beremaran/qwen38-engine
    # create a label
    curl -X POST $B/labels -H "Authorization: token $TOKEN" \
      -H "Content-Type: application/json" \
      -d '{"name":"ready-for-agent","color":"#2da44e","description":"Fully specified, ready for an AFK agent"}'
    # apply labels to an issue (label IDs come from GET $B/labels)
    curl -X POST $B/issues/<n>/labels -H "Authorization: token $TOKEN" \
      -H "Content-Type: application/json" -d '{"labels":[<id>]}'
    # remove a label from an issue
    curl -X DELETE $B/issues/<n>/labels/<id> -H "Authorization: token $TOKEN"

All seven labels (the five states plus `bug` and `enhancement`) already exist
on the repo as of the first triage pass.

Every triaged issue carries exactly one state label and one category label
(`bug` or `enhancement`).

Edit the "Label in our tracker" column to match any vocabulary you actually use.
