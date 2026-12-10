# Manual test script

Run these by hand after a change, or before a release. Each step lists the command and what you should
see. Every step below was run in this repository on 2026-12-09, with the outcome shown. Work in a scratch
folder, not in the repository, so the test data and `.aistudio/` state do not mix with your own.

    export PYTHONPATH=/path/to/The-Ai-College
    mkdir -p ~/scratch/ai-test && cd ~/scratch/ai-test

## 1. Automated suite

    python3 -m pytest -q    (from the repository root)

Expect: `309 passed`. Any failure means stop and fix it before the manual steps.

## 2. Demo workflow

| Command | Expect |
|---|---|
| `python3 -m aistudio presets new support-triage ./bot --per-label 30` | exit 0; `bot/data.jsonl`, `bot/config.json`, `bot/README.md` created |
| `python3 -m aistudio presets train support-triage ./bot/data.jsonl ./bot/run` | exit 0; output has `"data_kind": "demo"` |
| `python3 -m aistudio data validate ./bot/data.jsonl` | exit 0; `150 valid, 0 error(s)` |
| `python3 -m aistudio quality --out ./bot/quality.csv ./bot/data.jsonl` | exit 0; `edits_made: 0` |
| `python3 -m aistudio eval ./bot/run ./bot/data.jsonl` | exit 0; JSON with metrics |
| `python3 -m aistudio curves ./bot/run` | exit 0; best epoch and `stopped_by_patience` |
| `python3 -m aistudio export --out ./bot/model.aisb ./bot/run` | exit 0; `"files": 4` |
| `python3 -m aistudio verify-bundle ./bot/model.aisb` | exit 0; `"ok": true` |
| `python3 -m aistudio audit verify` | exit 0; `audit log intact` |
| `python3 -m aistudio doctor` | one line per check; a fix line for each failure |

## 3. Refusals

| Command | Expect |
|---|---|
| `python3 -m aistudio bench --profile baseline-fast --data ./bot/data.jsonl --seeds 0 1` | exit 1; `use at least 3 seeds` |
| `python3 -m aistudio bench --profile baseline-fast --data ./bot/data.jsonl --seeds 0 1 2` | exit 0; mean and spread over seeds, no test number |
| `python3 -m aistudio data delete ./bot/data.jsonl --ids x` | exit 2; asks for `--yes` (nothing deleted) |

## 4. Roles

Create a viewer:

    mkdir -p .aistudio && echo '{"alice": "viewer"}' > .aistudio/roles.json
    AISTUDIO_USER=alice python3 -m aistudio data delete ./bot/data.jsonl --ids x --yes
    AISTUDIO_USER=alice python3 -m aistudio settings set profile x

Expect for both: exit 3, `blocked: alice (viewer) may not ...`. Then:

    grep denied .aistudio/audit.log | tail -2

Expect: a `denied` line for each attempt, with `"role": "viewer"`. Delete `.aistudio/roles.json` when you are done.

## 5. Keys

    python3 -m aistudio keys issue app-1 --scope classify --days 30
    python3 -m aistudio keys list
    python3 -m aistudio keys revoke app-1

Expect: the key is printed once, with a line saying it will not be shown again. `keys list` shows names,
scopes and expiry, and no secret and no hash. After `revoke`, the key is refused. The tests cover this
at `tests/test_phase8_keys.py` and the HTTP checks at `tests/test_phase7_security.py`. Serving with keys
needs a registered model, so check the HTTP behaviour with those tests rather than by hand.

## 6. Tampering

Edit one line of `.aistudio/audit.log`, then run `audit verify`.

Expect: exit 2, `audit log broken at line N`. Restore the log from a backup if you have one.

## 7. Web UI

    python3 -m aistudio ui --port 8099

In another terminal:

    curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8099/

Expect: `200`. Then `curl ... /nope` gives `404`. Stop the UI with Ctrl+C.

## 8. Scripting output

    python3 -m aistudio skill list --json

Expect one JSON object with `exit_code`, `ok`, `output` and `error`.

## 9. Shell completion

    python3 -m aistudio completion bash > ~/aistudio.bash

Scripts for bash, zsh and PowerShell are also in `docs/completions/`. Regenerate them after adding a command:

    for s in bash zsh powershell; do python3 -m aistudio completion $s > docs/completions/aistudio.$s.txt; done

## Not covered by this script

- Serving with keys and the rate limits: `tests/test_phase7_security.py`.
- Training options (lazy AdamW, label smoothing, class weights, restore): `tests/test_phase2_train_options.py`.
- Webhook and provider network gates: `tests/test_provider_transport_gate.py`.
- Anything that needs torch, a hosted provider, or a GUI: blocked, see `docs/STATUS.md`.
