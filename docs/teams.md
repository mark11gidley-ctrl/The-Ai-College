# Teams: shared projects and admin controls

## Shared projects

A shared project is a folder under `projects/` with its own members, roles, audit log, library and model
registry. Anyone not listed has no access to it.

    python3 -m aistudio team project create fraud-checks --description "card fraud"
    python3 -m aistudio team project add fraud-checks sam --role trainer
    python3 -m aistudio team project list
    cd projects/fraud-checks && python3 -m aistudio train ...

- The person who makes a project, and every workspace admin, is an admin in it.
- Project admins add and remove members (viewer, trainer or admin). The last admin cannot be removed.
- Work inside the project's folder. Every command there uses the project's roles, so its runs, library and
  registry stay private to its members.
- Each project keeps its own audit log; `admin audit-export` gathers them all.

Inside a project, `.aistudio/roles.json` holds `"*": "none"`. That key sets the role of anyone not listed.
A workspace can use it too, for example `"*": "viewer"`.

## Admin controls

    python3 -m aistudio admin policy show
    python3 -m aistudio admin policy set monthly_spend_cap 20
    python3 -m aistudio admin policy set publish_roles '["admin"]'

| Policy | What it does | Default |
|---|---|---|
| `publish_roles` | which roles may publish to the library | `["admin", "trainer"]` |
| `monthly_spend_cap` | the most the spend ledger allows a month, in dollars | none |
| `monthly_token_cap` | the most tokens any hosted-model budget allows a month | none |
| `allow_hosted_models` | whether paid hosted models may be used at all | `true` |
| `max_retention_days` | the longest sensitive data may be kept | none |
| `require_accounts` | the Studio must run with sign-in accounts | `false` |

Limits only tighten. A command can ask for a smaller budget than the policy allows, never a larger one.
Only admins can change the policy, and every change is audited.

## Health check and audit export

    python3 -m aistudio admin check
    python3 -m aistudio admin audit-export -o audit.csv --since 2026-12-01

`admin check` exits 0 only when it finds nothing. It looks for a missing roles file or admin, audit logs
that have been changed, datasets past their retention date or kept longer than the policy allows, and
missing sign-in accounts when the policy requires them. The audit export is one CSV across the workspace
and every project, with cells that a spreadsheet would run as formulas made safe.
