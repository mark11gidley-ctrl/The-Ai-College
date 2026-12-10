# Project status

Last updated: 2026-12-09. Repository `/home/claude/The-Ai-College`, branch `main`. Tests: 317 passing (`python3 -m pytest -q`). Published at `github.com/mark11gidley-ctrl/The-Ai-College`: commits `44a08cb` (phases 1 to 8) and `c6268d6` (MIT license). The installer and AI Hub (this round) are not yet committed.

Only `/home/claude/The-Ai-College` is the working copy. The older `/home/claude/ai-studio-platform` copy is out of date and must not be used.

## Browser app (`/home/claude/ai-studio/index.html`)

Separate from the Python repo. Left unchanged in this round. Whether to retire, merge or keep it is still open, and the app stays as it is until that is decided. Artifact `b706eda8-…`.

## The spec, phase by phase

Spec: "Make The Ai College Substantially Better", Phases 1 to 8.

### Phase 1: confirm and measure (done)
- Sweep on `hard.jsonl` (18,000 records, 12 classes, 12% noise) over 1- to 3-gram features, 2^14 and 2^16 hash sizes, and weight decay, with three seeds. Validation accuracy only. Script and results live outside the repo in `/home/claude/bench/`.
- Findings on that data: unigrams and bigrams did as well as trigrams. The trigram gain was within noise and driven by one early-stopped seed. Weight decay had at most a small effect. Epochs, patience and batch size mattered about as much as the features.
- Trigrams are now possible with `ngram_max = 3`, but only as an opt-in. No default changed.
- Not done: the `thorough` sweep, and a 2^18 hash size (about 125 s per run). It is noted, not proposed as a profile.

### Phase 2: training speed and quality (done, opt-in where noted)
- Lazy AdamW (`optimizer = "lazy_adamw"`): opt-in. Faster but less accurate on the benchmark data, so off by default. It matches dense AdamW exactly only when every feature appears in every step.
- Label smoothing: measured worse (0.773 against 0.811 validation). Available, off by default.
- Balanced class weights: no measurable change on the balanced benchmark. Available, off by default.
- Best-epoch restore (`restore_best`): +3.7 points on validation. Off by default in `balanced`; on in `balanced-v2`.
- `balanced-v2` (version 2): restore and lazy AdamW together, 85.9% validation on `hard.jsonl`. Proposed, not the default. Its test accuracy has not been reported.
- LR finder: now returns a smoothed curve and a suggested rate. It flags when the loss never diverged, rather than suggesting the top of the range.
- Early-stopping review: the overfitting is after epoch 1 on this data. `curves` reports the best epoch and whether patience stopped the run.
- Config and profile hashes omit new fields at their defaults. The four existing profile hashes and the default config hash are unchanged, so existing runs still resume.

### Phase 3: data quality (done)
- Per-example quality flags written to a new CSV. Never edits data.
- Label-noise review: suspect rows go to a CSV for a person to decide. `edits_made` is always 0.
- Holdout lock and verify: refuses to change an existing lock.
- Column mapping preview and write to a new JSONL. Label queue to new records.
- Augmentation applies to training data only.

### Phase 4: evaluation (done)
- Slice metrics by length bucket, paired bootstrap comparison, temperature-scaled calibration with ECE, and markdown or HTML model reports.

### Phase 5: skills and creation (done)
- Skill packs: create, validate, pack, install and list. Per-file and manifest checksums. Validation rejects unknown keys, secret-like values and executable content. Install never runs code and never overwrites.
- Three built-in demo packs. They are marked as demo.
- `create` runs a data check and stops before training if it fails. It never promotes.

### Phase 6: web UI and CLI (done)
- `ui`: loopback only, with a CSRF token, Origin check, escaped output and a strict Content-Security-Policy. Mutating actions check the role.
- Uniform `--json` envelope `{exit_code, ok, output, error}` for every command.
- Exit codes: 0 success, 1 user error, 2 validation, 3 blocked, 4 internal. `main` maps exceptions to these. Individual handlers still return their own codes in some places.

### Phase 7: serving, security and audit (done)
- API keys: stored as hashes, with scopes, expiry and revocation. Issued, listed and revoked from the CLI (`keys`). `serve --api-keys` enforces them on `/predict` and `/metrics`.
- Per-key rate limits, and denials counted and written to the audit log.
- Role gates on every audited mutation. A test scans the source and fails on any gap. Read-only exceptions are listed in the test with a reason.
- A live check confirmed that a viewer's delete and settings change both exit 3 and leave a denial in the hash-chained audit log.
- Webhook notifications and the hosted-provider transport are off by default (`privacy.network_allowed`).
- Not done: exit codes on every handler's return path.

### Install and launch (added 2026-12-09)
- `install.sh` (Linux and macOS): checks Python 3.10+ and numpy, asks before installing numpy, creates `.aistudio/`, offers to link `ai-hub`, and runs the setup check.
- `./ai-hub` starts the AI Hub: a localhost page with the setup check, a link to the Studio UI (started in the same process), a link to the browser app, and links to docs. `./ai-hub --check` prints the check.
- Tested on Linux: the setup check, hub page, 404 and 405 responses, loopback binding, shutdown on Ctrl+C or timeout, and bash syntax of the Linux scripts.
- Not tested: `install.ps1` and `ai-hub.cmd` (written for Windows, PowerShell not available here), the macOS path, and a machine without numpy.

### Phase 8: docs and release readiness (in progress)
- Done in this round: README, limitations, OpenAPI (route list unchanged; security and error responses added), this status file, the manual test script, the specialist guide, and shell completion scripts in `docs/completions/`.
- Still to do: regenerate the handoff document at `/home/claude/handoff/THE_AI_COLLEGE_HANDOFF.md`.

## Blocked (needs something outside this environment or a decision from you)

- torch, and any LLM or vision model: no package installs and no network.
- Name and face PII detection: needs a model or a library that is not installed.
- GUI wrapper: needs a Rust crate cache.
- SSH and cloud backends: need a host or an account.
- Keychain key storage: needs a keychain library and approval to add it.
- Hosted provider: needs a named provider and a monthly budget.
- GitHub push: the token is invalid.
- Commit: not requested yet.

## Earlier work, kept for reference

- Data pipeline, training engine, config validation, spend ledger, audit chain, encryption at rest, registry, bundles, sweeps, tracking and evaluation were built in earlier rounds. Their tests are in `tests/`.
- Phase 0 audit: `docs/phase0-audit.md`.
- Scraper and browser-based sources: no sites approved. Policy in `docs/scraping-policy.md`.
