# The Ai College

A local, privacy-first studio for building and training small specialist text classifiers.
Everything runs on your machine. Nothing leaves it unless you turn on a network feature yourself
(see "Network and secrets" below). Run every command from the repository root.

## Install and launch

    ./install.sh      # Linux and macOS: checks Python and numpy, creates .aistudio/, offers to link ai-hub
    ./ai-hub          # opens the AI Hub: setup check, Studio UI, and browser app links

    install.ps1       # Windows (PowerShell): same checks, plus an optional Start menu shortcut
    ai-hub.cmd        # Windows launcher for the hub

The hub listens on localhost only (`http://127.0.0.1:8770/`, Studio on `8765`). `./ai-hub --check` prints the
setup check and exits. The Windows scripts were written without a Windows machine to test on; see `docs/limitations.md`.

## Quick start

    python3 -m aistudio presets list
    python3 -m aistudio presets new support-triage ./my-bot --per-label 30
    python3 -m aistudio presets train support-triage ./my-bot/data.jsonl ./my-bot/run
    python3 -m aistudio data validate ./my-bot/data.jsonl
    python3 -m aistudio eval ./my-bot/run ./my-bot/data.jsonl
    python3 -m aistudio curves ./my-bot/run
    python3 -m aistudio doctor
    python3 -m aistudio hardware      # GPU, RAM and which model sizes this machine can train

The `presets new` data is generated demo data. Replace it with real labelled examples before you rely on
any number the model reports. `presets train` says `"data_kind": "demo"` in its output for that reason.

Built-in presets: `support-triage`, `sentiment`, `intake-router`, `tutor-topic`, `code-router`,
`recipe-tagger`, `email-intent`, `legal-clause-type`, `medical-intake-urgency`, `meeting-action-tagger`,
`product-review-aspect`, `code-review-severity`. Training refuses labels that are not in the preset.

## Guided creation

    python3 -m aistudio create --profile balanced --data ./my-bot/data.jsonl --run-dir ./my-bot/run --dry-run
    python3 -m aistudio create --profile balanced --data ./my-bot/data.jsonl --run-dir ./my-bot/run

`create` checks the data first and stops before training if the check fails. It never promotes a model.
See `docs/how-to-build-a-good-specialist.md` for the full workflow.

## The guided flow (no command line)

    python3 -m aistudio desktop        # the Studio in its own window (pywebview), or your browser

**Start here** walks through one project: add examples (email export, CSV, pasted text or a zip of
labelled folders), check them, label one at a time, train and test against simple baselines, then try
the model, download it, make it live and start the local API. See `docs/getting-started.md`.
For the window, install the extra: `python3 -m pip install -e ".[desktop]"`.

## Your own data

    python3 -m aistudio project init my-mail --labels bills,work,personal
    python3 -m aistudio project import my-mail inbox.mbox
    python3 -m aistudio project label my-mail
    python3 -m aistudio project experiment my-mail

A project keeps your examples, your labels and a locked test set together, and `experiment` reports
whether the trained model really beats simple baselines. See `docs/real-data-guide.md`.

## PyTorch models

    pip install "aistudio[torch]"
    python3 -m aistudio family train-torch runs/tf data/train.jsonl --val data/val.jsonl
    python3 -m aistudio family export-onnx runs/tf -o export/model.onnx   # needs aistudio[onnx]

Two more model types for when the numpy ones are not enough: `tinyformer`, a small transformer that
reads word order, and `embedhead`, a fast sentence-embedding model. They use your graphics card when
there is one. See `docs/pytorch-models.md`.

## Specialist chat models

    python3 -m aistudio chat build-data --qa faq.csv --docs my-docs/ -o chatdata/
    python3 -m aistudio chat plan --data chatdata/train.jsonl
    python3 -m aistudio chat lora-train --base models/Qwen2.5-1.5B-Instruct --data chatdata/train.jsonl --plan -o adapters/shop
    python3 -m aistudio chat lora-gguf adapters/shop
    python3 -m aistudio chat test --set chat/tests/shop.jsonl --model shop-helper --base qwen2.5:1.5b

Build chat training data from your own documents (with PII redaction), see which small model fits
your graphics card, fine-tune it with LoRA (needs `pip install "aistudio[torch,lora]"`), turn the
adapter into a GGUF file for Ollama, and test the result against its base with checkable answers. Uses the
Ollama app on your computer; the Studio's **Chat** page shows two models side by side. See
`docs/chat-specialists.md`.

## Profiles and benchmarks

    python3 -m aistudio profiles list
    python3 -m aistudio profiles show balanced --classes 12
    python3 -m aistudio bench --profile balanced --data data.jsonl --seeds 0 1 2

| Profile | Version | Notes |
|---|---|---|
| `balanced` | 1 | Default. Unchanged. |
| `balanced-v2` | 2 | Same settings with best-epoch restore and lazy AdamW. Proposed; not the default. |
| `baseline-fast` | 1 | Quick first result. |
| `low-memory` | 1 | For small machines. |
| `thorough` | 1 | More search, slower. |

`bench` reports validation accuracy as mean ± sd over seeds and refuses fewer than three seeds.
Pass `--report-test` only for the final number. Options can be overridden with `--set KEY=VALUE`.

## Data quality and evaluation

    python3 -m aistudio data scan-pii ./data.jsonl
    python3 -m aistudio quality --out ./quality.csv ./data.jsonl
    python3 -m aistudio noise-review --out ./suspects.csv ./data.jsonl
    python3 -m aistudio holdout-lock --lock ./holdout.lock ./data.jsonl
    python3 -m aistudio holdout-verify --lock ./holdout.lock ./data.jsonl
    python3 -m aistudio slices ./run ./data.jsonl
    python3 -m aistudio compare-stats RUN_A RUN_B ./data.jsonl
    python3 -m aistudio model report ./run ./data.jsonl --out ./report.md --format markdown

`quality` and `noise-review` write new files and never edit your data. `holdout-lock` refuses to change an
existing lock. `compare-stats` uses a paired bootstrap, so two runs are compared on the same examples.
`curves` shows the best epoch and whether early stopping fired.

## Serving, keys and the web UI

    python3 -m aistudio keys issue app-1 --scope classify --days 30
    python3 -m aistudio keys list
    python3 -m aistudio keys revoke app-1
    python3 -m aistudio serve MODEL_NAME --api-keys .aistudio/api_keys.json
    python3 -m aistudio ui --port 8080

- `keys issue` prints the key once. Only its hash is stored. Keys have scopes and an expiry (1 to 365 days).
- When a keys file exists, `/predict` and `/metrics` need `Authorization: Bearer <key>` with the `classify`
  scope. Each key has its own rate limit.
- `serve` binds to loopback unless you give it HTTPS (`--tls-cert`, `--tls-key`) and a keys file with a
  live key, so a team on the same network can use it. See `docs/serving.md`.
- `ui` binds to loopback in solo mode. `ui --accounts` is team mode: everyone signs in with a local
  account (`aistudio users add NAME --role trainer`) and acts with that account's role. Team mode with
  `--tls-cert` and `--tls-key` can listen on your network. See `docs/team-mode.md`.
- Issuing and revoking keys needs the `configure` permission (admin by default).

## Skill packs

    python3 -m aistudio skill list
    python3 -m aistudio skill new support-bot --labels billing,shipping,returns --out ./packs
    python3 -m aistudio skill validate ./packs/support-bot
    python3 -m aistudio skill pack ./packs/support-bot --out ./support-bot.json
    python3 -m aistudio skill install builtin:review-sentiment --dir ./installed

A pack is JSON with a SHA-256 checksum for each file. Validation rejects unknown keys, secret-like
values and executable content. `install` copies files and never runs them, and it refuses to overwrite
an existing folder.

## Sharing presets and plugins

    python3 -m aistudio presets export my-preset -o my-preset.preset.json
    python3 -m aistudio presets install their-preset.preset.json
    python3 -m aistudio plugin new ./tidy --name tidy
    python3 -m aistudio plugin install ./tidy
    python3 -m aistudio plugin trust tidy
    python3 -m aistudio plugin run tidy --input raw.jsonl --output tidy.jsonl

A shared preset carries a checksum and is fully validated before it's installed. Plugins never run when
installed. A plugin runs only after an admin trusts it, and any change to its files takes that trust
away. It runs in its own Python process with no API keys, an empty working folder and a time limit.
That isn't a sandbox, so read a plugin's code before you trust it. See `docs/sharing.md`.

## Learning as you build

    python3 -m aistudio learn lesson overfitting --run runs/my-run
    python3 -m aistudio learn check spam-hour --run runs/my-run

Short lessons that look at your own run or data, and challenges scored on a hidden test set. Progress
and a local completion page (not an accredited qualification). The Studio has the same under **Learn**.
See `docs/college.md`.

## The specialist library

    python3 -m aistudio library pack runs/my-run --test my-test.jsonl -o mood.aicspec --name mood \
        --licence MIT --author "Your name" --description "Sorts reviews by mood"
    python3 -m aistudio library publish mood.aicspec
    python3 -m aistudio library install mood

Share a specialist with its own test set. The College scores that test set itself before listing it, and
refuses unknown licences and files with personal details. Rate, report, remix and take down. See
`docs/library.md`.

## Teacher-student training

    python3 -m aistudio distill check-teacher --input my-labelled.jsonl --labels a,b,c --ollama-model qwen2.5:7b
    python3 -m aistudio distill label --input unlabelled.jsonl --output labelled.jsonl --labels a,b,c \
        --ollama-model qwen2.5:7b --votes 3

A bigger model labels your text and a small local model learns from it. Every teacher label is marked as
the teacher's, and the teacher is measured against your own labels first. See `docs/teacher-student.md`.

## Picture and sound specialists

    python3 -m aistudio image train --data photos --run runs/parts
    python3 -m aistudio sound predict --run runs/noises today.wav

One subfolder per label. Quick, numpy-only models for clear-cut jobs; see `docs/media.md`.

## Agent specialists

    python3 -m aistudio agent ask --toolbox toolbox.json --ollama-model qwen2.5:7b "Is the blue mug dishwasher safe?"
    python3 -m aistudio agent safety --toolbox toolbox.json --ollama-model qwen2.5:7b

An agent that uses only the tools you list. Writes need a yes each time, and the safety suite must pass
before you rely on it. See `docs/agents.md`.

## Run anywhere

    python3 -m aistudio portable --run runs/triage --to html -o triage.html

One file, nothing to install: Python for a Raspberry Pi, JavaScript for Node, or an HTML page for a
browser or phone. See `docs/run-anywhere.md`.

## Teams

    python3 -m aistudio team project create fraud-checks
    python3 -m aistudio admin policy set monthly_spend_cap 20
    python3 -m aistudio admin check

Shared projects private to their members, and admin controls for publishing, spending, hosted models and
retention. See `docs/teams.md`.

## On-site server

    python3 -m aistudio server init --host 0.0.0.0 --tls-cert tls/cert.pem --tls-key tls/key.pem
    python3 -m aistudio server doctor
    python3 -m aistudio server start

Run the Studio for a team on your own network, with sign-in, HTTPS, a service file and nightly encrypted
backups. See `docs/onsite.md`.

## The router

    python3 -m aistudio router add banking --run runs/banking
    python3 -m aistudio router fallback --ollama qwen2.5:14b
    python3 -m aistudio router ask "my card hasn't arrived"
    python3 -m aistudio router eval test.jsonl --sweep

One front door for a team of specialists: each question goes to the specialist that fits it, and questions
no specialist is sure about go to a bigger model in Ollama. `router eval --sweep` shows the score and the
share sent to the big model at each confidence threshold. See `docs/router.md`.

## The scorecard

    python3 -m aistudio scorecard new banking77 test.jsonl
    python3 -m aistudio scorecard add banking77 test.jsonl --as "Big model" --ollama qwen2.5:32b --reference
    python3 -m aistudio scorecard add banking77 test.jsonl --as "Small transformer" --run runs/tiny
    python3 -m aistudio scorecard show banking77

Small specialists, the router's team and a big model side by side on one locked test set: macro-F1 with a
95% range, each label's F1, speed, size and memory, and a verdict on whether the small setup matched the
big one. See `docs/scorecard.md`.

## Public API and apps

    python3 -m aistudio serve support-triage

A stable `/v1` API with Python and JavaScript clients in `clients/` (`docs/public-api.md`). The Studio can
be installed as an app on a phone or computer from the browser. `aistudio library site -o site` writes the
library as static web pages for a community site.

## Scripting, exit codes and roles

Every command takes `--json`. The output is one object: `{"exit_code", "ok", "output", "error"}`.

| Code | Meaning |
|---|---|
| 0 | success |
| 1 | user error (missing file, bad arguments) |
| 2 | validation failure |
| 3 | blocked by a safety check, including a role denial |
| 4 | internal error |

Roles are `viewer` (read), `trainer` (train, eval, classify, register) and `admin` (everything, including
delete, purge, promote, rollback, encrypt and configure). The current user comes from `AISTUDIO_USER`. With
no roles file, the user is admin. Use `access whoami` to check. Every denial is written to the audit log.

## Engine

- Hashed 1–2-gram features. Trigrams are opt-in with `ngram_max = 3`. Numpy logistic regression with AdamW,
  or lazy AdamW (opt-in, see limitations), warmup then cosine, linear or constant schedules.
- Options: label smoothing, balanced class weights, and best-epoch restore (`restore_best`).
- Checkpoints with exact resume, SIGTERM preemption, and a spike detector.
- AES-256-GCM encryption at rest when `AISTUDIO_KEY` is set. It covers data files, checkpoints, the spend
  ledger and bundles. The audit log is plain text by design, so that its hash chain stays readable.
- Data validation, PII scanning and redaction, dataset classification, retention, and deletion with taint
  tracking for runs that used the deleted records.
- Evaluation with accuracy, macro-F1, NLL, slice metrics, paired bootstrap, and temperature-scaled
  calibration with ECE.
- Model registry with safetensors export, checksums, promote, rollback and tags. Export bundles (`.aisb`)
  are verified before import.
- A hash-chained audit log, checked with `audit verify`.

## Network and secrets

- Webhook notifications and the hosted-provider transport are off by default. They refuse to send unless
  `privacy.network_allowed` is turned on in settings.
- No provider is wired in by default.
- Secrets come only from environment variables. Config files may reference them as `${env:NAME}`, and
  literal secrets are rejected.

## Development

    python3 -m pytest -q

The suite currently has 317 tests. `docs/STATUS.md` has what is done and what is blocked, and
`docs/limitations.md` lists what is not implemented and why. Other docs: quickstart, data-prep guide,
privacy and retention, config reference, cost guide, serving, openapi.yaml, the manual test script, and
the shell completion scripts in `docs/completions/`.

## License

MIT. See `LICENSE`.
