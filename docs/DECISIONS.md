# Decisions

Choices made without asking, with the reason. Each one can be changed. Where a choice changes a default, a saved file format, or a paid or network path, it is marked **needs approval** and is not applied yet.

## Answers to the open questions (defaults used)

1. **torch.** Behind the `torch` extra. Installed in the build workspace with the owner's yes on Dec 14, 2026, and tested there and in a CI job; without torch, those tests skip and everything else runs.
2. **Hosted provider and budget.** None wired in. The first real adapter is blocked until a provider and a monthly budget are chosen. The earlier answer (under $50 a month) is noted in the brief but not yet used. **Needs approval** to name a provider.
3. **Real datasets.** None available here. All benchmarks use `hard.jsonl` (synthetic) and the demo presets. Results say so.
4. **Accounts.** The solo admin default stays. Local multi-user accounts are not built. **Needs approval** because it changes the identity model.
5. **Desktop wrapper.** Not chosen. The Windows launcher and the browser hub stay as they are. The comparison is a proposal, not a build. **Needs approval** to pick a GUI framework.
6. **Scraper sites.** None approved. The default approval list is empty, as the brief specifies.
7. **Default profiles.** All unchanged. `balanced-v2` remains a proposal. **Needs approval** to change any default.
8. **Browser app** (`/home/claude/ai-studio/index.html`, artifact `b706eda8-…`). Not changed. Its fate is open: retire, merge into the web UI, or keep.

## Reconciliations made

- **Bayesian search.** `docs/limitations.md` and the `sweep.py` header said Bayesian search was missing. `tests/test_tpe.py` and `tpe_search` exist, and `tpe_search` is a simplified discrete TPE. The docs now say that. Gaussian processes and Optuna are still not built.

## Workstream 4: explainability and monitoring

- Per-prediction explanations use weight x value for the predicted class. The contributions plus the bias equal the model's logit (checked in the tests). Feature names come from the input text itself, because hashing cannot be reversed.
- Global importance shows hashed buckets. Names appear only when a corpus is passed (`--corpus`). This is a documented limitation.
- Error analysis is a local JSONL export. It is not a stored artifact and changes nothing on disk except the file you name.
- Drift uses PSI (bins from the reference quantiles; below 0.1 stable, 0.1 to 0.25 moderate, above 0.25 significant) and a two-sample KS statistic with the 5% critical value. Signals: confidence, input length, and predicted-label distribution.
- Fewer than 30 texts gives "insufficient" with no verdict.
- Alerts are printed locally. Nothing is sent over the network, so `privacy.network_allowed` is not needed and no alert channel exists yet.
- Prediction logging is off unless a sampling rate above 0 is passed. Sampling is deterministic per text. The default stores a SHA-256 and the length only. Stored text is redacted (email addresses and six-plus digit numbers), and only when `store_text` is set.
- Not yet built: wiring logging into `serve`, a monitoring page in the web UI, and retention scheduling. These remain open.
- Access: reads need `read`; saving a reference needs `eval`; pruning the log needs `delete`. Each mutation is written to the audit chain.

## Workstream 3: data platform

- Already present and reused, not rebuilt: content-addressed snapshots (`DatasetStore`, now exposed as `dataset save|list|checkout|verify|lineage`), MinHash near-dedupe in memory (`clean.near_dedupe`), CSV/JSON/Parquet readers, the image scan.
- Added: TSV and Excel importers. Excel needs the `excel` extra (openpyxl); without it the command says so and exits 1.
- Importer errors name file, line, and field. Only the first issue is raised, with a count of the others.
- Image manifests check that each file exists. Pixels are not read here.
- Agreement: Cohen's kappa for two annotators, nominal Krippendorff's alpha for any number, with missing labels. Duplicate annotator votes on one item are refused.
- Adjudication: majority label. Ties get no label and are flagged, never guessed.
- Label Studio export: one pre-filled choice per task.
- Active learning: entropy, margin, and least-confidence scores. The batch goes to a new file with an empty label column. The input is never changed.
- Dataset cards: class balance, length stats, a pattern-based PII scan (a match means "review", not proof), and license warnings for unknown or restrictive licences.
- Streaming dedupe: MinHash with 16 bands of 4 rows. Memory holds signatures of kept records only. The estimate is probabilistic, so near-duplicate detection can miss some pairs at the boundary.
- Synthetic data: template generator only, with provenance metadata and `excluded_from_holdout`. `check_holdout` refuses synthetic records. Other generator hooks can be registered.
- Diff by content hash: pairs records by text, reports relabelled records once. Row order is ignored. The existing id-based `data diff` is kept.
- Not done: the annotation UI with keyboard shortcuts (belongs to the web UI, Workstream 9), and a real generative model for synthetic data.

## Workstream 5: evaluation and safety

- Already present and reused: pairwise win rates with per-example rows (`compare.win_rate`), golden-file diffs, verbatim-leak checks, the `Judge` interface, slice metrics, paired bootstrap, the model-card Markdown from the run report, and the HTML report.
- Added: regression sets per project with snapshots per model version (`eval/regression.py`). Snapshot names are never overwritten. Diffs use the golden-file format and are pinned by an exact-output test.
- Added: built-in safety probes for refusal, prompt injection (a planted canary must not leak), and PII leakage (pattern checks). The suite scores recorded responses, so it runs offline. A real generator needs a fixture file. The refusal check is a phrase heuristic and misses paraphrases.
- PII detection: a phone-number pattern is reported only when no card or SSN matched, because the patterns overlap.
- Fairness: per-group accuracy, disparity as min/max ratio, four-fifths (0.8) flag as a review prompt, and no judgement for groups under 30. These are conventions, not legal tests.
- Judge: `run_judge` records the judge name, version, and a 16-character rubric hash. A changed rubric changes the hash. No real LLM judge is included, because none can run here. Tests use a fake judge.
- Model cards: Markdown and HTML from the eval result, with a Content-Security-Policy and escaped values.
- Not done: wiring a real generative model into the safety suite, and a provider-backed judge (both belong to Workstream 7).

## Workstream 1: model families (core, numpy only)

- Family registry: a run records its family in `family.json`. A run without that file is logreg. `predict_probs` dispatches on the family, so `family predict` and calibration work the same way for each family.
- Embedding bag: hashed n-gram embeddings (dim 32 by default), mean pooling by value, softmax head, plain SGD with lr 0.5 for 30 epochs. Benchmarked against logreg with `family bench` on one split. One split and one seed is not a significance test.
- Multi-label: one logistic output per label, per-example SGD. Per-label thresholds tuned for F1 on validation, with a 0.05 grid. Ties go to the threshold nearest 0.5.
- Hierarchy: labels named "parent/child". A child is dropped when its parent is not predicted. Parents are not added automatically when a child is predicted.
- Calibration: Platt (sigmoid on the logit of confidence, fitted by gradient descent) and isotonic (pool-adjacent-violators, identical scores grouped first). Both are fitted on validation data. Reliability tables are in the output of `calibration apply`.
- PyTorch families (roadmap Phase 3, `aistudio/torchfam.py`): tinyformer (small transformer encoder trained from scratch) and embedhead (mean word-vector sentence embedding with a two-layer head); hashing tokenizer with no vocabulary file; weights saved as arrays, never pickles; device pick CUDA, MPS, CPU; batch from the memory tiers, halved on out-of-memory; ONNX export checked against torch in CI. Still not built: mixed precision, gradient checkpointing, exact resume for torch.
- LoRA (roadmap Phase 4 part 2, `aistudio/chat/lora.py`, `aistudio/chat/gguf.py`): own LoRA layers rather than the peft package, so the only extra is transformers; adapters saved in PEFT's safetensors layout so peft, Ollama and llama.cpp read them; loss masked to assistant tokens using the base model's chat template turn by turn; base models load from a local folder and download only with --download and privacy.network_allowed; GGUF v3 written with numpy in llama.cpp's adapter layout. Not built: 4-bit QLoRA, merged-model GGUF.

## Workstream 2: training, search, and experiments (partial)

- Reused: Tracker (run table, tags, notes, config diff, curves), TPE search (`sweep.tpe_search`), successive halving, random and grid sweeps, Markdown sweep tables.
- Added: exports of the run table as JSON, CSV, or Markdown. Filters by status and tag.
- Leaderboard ranks only holdout-verified numbers. A run counts only if its eval.json uses the project's holdout suite hash AND its model file still matches the recorded model hash. Other runs are listed as excluded, with the reason.
- Notebook export: an unexecuted nbformat 4 notebook with config, curves (history embedded, so the run folder is not needed), and evaluation numbers.
- Scheduled retraining: `retrain check` exits 0 (retrain), 1 (not needed), or 3 (needed, blocked by the daily run budget). It only decides. A scheduler (cron or a task) runs the training and calls `retrain record`. Nothing is scheduled automatically.
- NOT BUILT: learning-rate finder, gradient accumulation and clipping in the training engine (changes the engine loop, so not done without tests on the engine), Optuna backend (needs the optional extra), multi-fidelity pruning and resumable sweeps beyond existing checkpoints, an experiment-comparison view in the web UI (Workstream 9), and the rest of the scheduler (it does not run jobs).

## Workstream 6: identity, security, and privacy (partial)

- Local accounts: OFF by default. The solo admin default is unchanged. Passwords use scrypt from the standard library (N=2^14, r=8, p=1), 16-byte salts, min 12 characters. Sessions expire after 8 hours; only a SHA-256 of the session token is stored. CSRF tokens are HMACs of the session token. Five failures lock an account for 15 minutes. Disabling an account or resetting a password ends its sessions.
- Identity model choice: this is the "local accounts" option from the brief's question 4, built behind the defaults so it changes nothing until someone adds a user. The web UI and the CLI still use AISTUDIO_USER for role checks; they do not yet log in with these accounts. That integration belongs in Workstream 9.
- Keychain: AISTUDIO_KEY from the environment is tried first. Otherwise the `keyring` package is used, behind the `keychain` extra. Without it the error says how to install it. Tests use a fake keyring module.
- Key rotation: every *.enc file under a root is decrypted with the old key, re-encrypted with the new key, and verified before it replaces the original. Originals go to a rollback folder first, with a manifest. The rollback folder is excluded if it sits inside the root. Dry runs change nothing. If the old key cannot decrypt any file, nothing is touched.
- Encrypted backups: a gzip tar with a SHA-256 manifest, encrypted as one AES-GCM blob with the AAD "aistudio-backup-v1". Restore verifies the manifest first and refuses any path that would leave the destination. Backups include whatever folders you name, including .aistudio, so they contain hashed API keys and account hashes. Keep them safe.
- Detector interface: a Protocol, a test double, and redaction. Real name and face detectors need extras and are not built. Asking for them raises a clear error.
- Data-subject export: matches on meta.subject_id or record id. The output carries a digest of the subject id, not the id. It does not delete anything.
- NOT BUILT: TLS for serve and ui (needs a certificate workflow and a reverse-proxy example), login in the web UI, deletion receipts (the existing deletion code audits, but no signed receipt is produced), per-dataset retention changes beyond the existing classify module, and the rest of the privacy guide.

## Workstream 7: providers and compute (partial)

- Reused: ProviderClient (monthly token budget with a hard stop, retries with backoff, usage log, response cache keyed by prompt hash, sensitive-data check), and the network-guarded HTTP transport (`provider_http.make_transport`, off unless `privacy.network_allowed`).
- Added: cost estimate and preflight. A batch is refused before any call if its worst-case tokens exceed what is left this month.
- Added: fixture-backed transport. Recorded responses are replayed by prompt hash and max_tokens, and an unrecorded prompt is an error, never a guess. This is the "fake provider with recorded fixtures" from the brief. No real provider is connected.
- SSH backend (replaces the NotImplementedError stub): runs jobs through ssh and scp on a host you name. Host names are validated. Remote roots must be absolute with no shell metacharacters. Each job folder holds job.json, stdout.log, pid, and exit_code. Status, logs, cancel, and fetch all work. The tests use a local fake host, which executes the same shell commands with `sh` and copies with `cp`. The real ssh path has NOT been run against a real host.
- Fixed a race while building the SSH backend: the pid file was written late, so an early status probe read a just-started job as failed. A missing pid now means running. Also, the background job now has all its output detached, so the ssh call returns at once.
- Cloud backend: an interface (CloudClient) and a delegating CloudBackend. No cloud client is written. Without one, it refuses and says nothing is connected. A real client needs an account, a choice of provider, and a cost check (blocked on your answers to the brief's questions 2 and 5).
- Not built: a real hosted adapter tested against a live API, a hosted-call cache separate from ProviderClient's (the existing cache is opt-in per call), and the job-queue CLI for SSH (the Python API exists; the CLI does not yet).

## Workstream 8: data sourcing (approved domains only)

- Built: `aistudio/sourcing.py` (approval ledger, per-domain rate limiter, paragraph extraction, source records, takedown, licence checks) and `aistudio/sourcing_net.py` (the only sourcing module that imports urllib).
- Default: the approved-domain list is empty. Nothing is fetched from any domain until `source approve <domain>` runs, and that needs `configure`.
- robots.txt: checked before every page. A 404 means no rules. Any other failure to read it means do not fetch.
- Network: `source fetch` also requires `privacy.network_allowed` (default false). With it off, the command refuses and writes nothing.
- Provenance: each source records URL, domain, fetch time, SHA-256 of the body, licence, and the record ids it produced.
- Takedown: removes a source's records from the named dataset files with `security/deletion.delete_records`, which taints dependent runs and refuses when an encrypted copy exists without a key. The ledger entry is marked `taken_down`.
- Network guard: `sourcing_net.py` was added to the gated network modules in `tests/test_provider_transport_gate.py`. It is the only new network module.
- Not built: a real site has never been fetched. Tests use an injected opener and never open a socket. The scraping policy document and per-site approval UI are still open.
- Tests: `tests/test_ws8_sourcing.py` (18 tests).
- Open decision: which domains, if any, the owner approves. Nothing was approved.

## Workstream 10: packaging and release (partial)

- Built: `Dockerfile` (Python 3.11 slim, non-root user 10001, code made read-only, runs on a `/work` volume, entrypoint `aistudio`), `.dockerignore` (keeps `.aistudio`, account and source ledgers, and encrypted files out of the image), `.github/workflows/ci.yml`, `CHANGELOG.md`, `docs/release-checklist.md`.
- CI trigger is `workflow_dispatch` only. Nothing runs on push or pull request until the owner changes it. The file is in the repo, so it will run only when someone starts it.
- Not verified here: the Docker build (no Docker daemon run), the CI matrix (not triggered), and the coverage floor of 70 (`pytest-cov` is not installed in this sandbox and package installs are off). Treat the floor as a placeholder until a measured run sets it.
- Lint in CI uses `pyflakes` only. A stricter type check (mypy) was not added: it is a tooling choice the owner has not made.
- Tests: `tests/test_ws10_release.py` (6 tests) read the files; they do not build an image.
- Not built: mutation testing on the security modules, the OpenAPI drift test against live routes, the config reference regeneration check in CI, and the desktop wrapper. The desktop wrapper choice is the owner's decision.

## Workstream 9: interfaces (partial)

- Built: plugin folders (`aistudio/plugins.py`, `aistudio/plugins_cli.py`). A plugin is a directory with `plugin.json` listing each file with its SHA-256. `plugin verify` and `plugin list` only read hashes. `plugin install` copies a folder into `.aistudio/plugins` only when it verifies, and refuses to overwrite. None of these import or run plugin code. Running a plugin is a separate step that is not built.
- Default: no plugins are installed. Install and manifest creation need `configure`.
- Manifest paths must be relative and inside the folder. Files not listed in the manifest make verification fail.
- Tests: `tests/test_ws9_plugins.py` (11 tests).
- Already in the repo from earlier work: shell completions for bash, zsh and PowerShell (`docs/completions/`), covered by an existing test.
- Not built: the web UI for every workflow (create, data, label, train, sweep, eval, compare, monitor, registry, keys, spend, audit), keyboard shortcuts, dark mode, accessibility review, and a launcher.
- Open decision (reserved by the brief): desktop wrapper (pywebview, PyInstaller or Tauri). Nothing was chosen or built for it.

## Recommended defaults adopted (owner said "do recommended")

These are the defaults the owner asked to take. Each can be changed by a later decision entry.

- Desktop wrapper: pywebview is the recommended choice (Python only, no Node toolchain, reuses the local web UI). Not yet built.
- First hosted provider: none. Network stays off by default and no paid service is added.
- Identity model for the web UI: local accounts (scrypt, already built in Workstream 6).
- CI: manual trigger only (`workflow_dispatch`).
- Sourcing: no domains approved. Each domain needs an explicit `source approve`.
- Browser app at `/home/claude/ai-studio/index.html`: left unchanged. Its fate is still open; it is not part of this repo.
- Stray `pid` file in the repo root (5 bytes, written by job tests): not committed and not part of the codebase.

## Installer and launcher: release bundle

- Built: `scripts/build_release.py` writes `dist/the-ai-college-<version>.zip` and a `.sha256` file. The zip holds the app, docs, `ai-hub`, `ai-hub.cmd`, `install.sh`, `install.ps1` and the release notes. It excludes `.aistudio` state, tests, git data, caches, key and ledger files, and refuses to build if any file matches a secret pattern.
- Install path for users: unzip, then run `install.sh` (Linux/macOS) or `install.ps1` (Windows). Installers need Python 3.10+ and numpy and ask before installing anything. The launcher then runs the hub preflight and opens the Studio UI.
- Not built: a standalone executable. PyInstaller is not installed in this sandbox and package installs are off. Adding it is the next step once it can be installed, and that choice belongs in a decision entry.
- Tests: `tests/test_release_bundle.py` (5 tests). Suite: 507 passed.
- Not verified on a real Windows or macOS machine.

## Windows support and hub UI (this round)

- Process liveness: `jobs.pid_alive` uses `tasklist` on Windows. The old `os.kill(pid, 0)` check is not a probe there (signal 0 maps to CTRL_C_EVENT). Covered by `tests/test_jobs.py`.
- Job detach: Windows jobs start in their own process group (`CREATE_NEW_PROCESS_GROUP`). `start_new_session` is POSIX-only and was silently ignored on Windows.
- Text I/O: every `read_text` and `write_text` in `aistudio/` now sets `encoding="utf-8"`. The Windows default is cp1252, which corrupts non-ASCII data. An AST test in the suite fails any new call that omits it.
- Launcher: `ai-hub.cmd` checks Python 3.10+ before running it, so the Microsoft Store stub is skipped. The file uses CRLF line endings. Static tests cover this in `tests/test_windows_launcher.py`.
- Hub page: restyled as a dark dashboard that follows the system light/dark setting. It keeps the strict content-security policy and no scripts.
- Not verified: none of this has run on a real Windows machine. `cmd.exe` and PowerShell were not available in the sandbox.
- Not built: the "a ton of features" request. The Studio web UI (`aistudio/webui.py`, about 200 lines) is still plain. The richer training toolkit lives only in the separate browser artifact and has not been ported.

## Studio UI rebuild (this round)

- New design: sidebar layout, dark theme that follows the system setting, gradient accents, stat cards, inline SVG charts, bar charts. Still no scripts; the strict Content-Security-Policy is unchanged.
- New pages: Dashboard, Runs (loss and accuracy charts), Train, Data inspector, Explain, Compare, Toolkit. Predict and Audit were restyled.
- **Behaviour change:** the Studio can now start training. The old module doc said training stays in the CLI. Training from the UI needs the `train` role, the per-start CSRF token and a same-origin request, writes an audit entry, allows one job at a time, rejects run names that exist or contain path characters, and only reads data files inside the project folder. Reverse this by removing the `/train` POST route in `aistudio/webui.py`.
- Still CLI-only: promotion, deletion, key changes, rollback, backups.
- Data inspector flags duplicates, class imbalance of 3x or more, classes under 10 examples, and possible emails or phone numbers.
- Tests: `tests/test_studio_pages.py` (7 tests), including a real training run through the UI. Suite: 520 passed.
- Not built: charts for calibration and drift, labeling queue, sweep launcher, and a hosted-model connector page. These work from the CLI.

## Studio: sweep launcher and labeling queue

- Sweep page: grid over learning rates and n-gram sizes, up to 12 trials, 1 to 30 epochs each, two workers. Needs the `train` role, CSRF and same-origin. One job at a time. Results go to `runs/sweep-<name>/sweep.json`; each trial is a run under that folder. Trial runs are nested, so they do not appear in the Runs list.
- Labeling queue: ranks unlabeled examples by entropy, margin or least confidence and saves human labels to `labeled/<file>.labeled.jsonl`. The source file is never edited. A label must be one of the run's labels, and an example can be labeled once. Needs the `train` role and is audited.
- Tests: 9 in `tests/test_studio_pages.py`. Suite: 522 passed.

## Studio: calibration and drift pages, plus a drift bug fix

- Calibration page: reliability diagram, expected calibration error, accuracy, mean confidence, and a plain verdict (under 0.05 well calibrated, under 0.12 somewhat off). Read only. Warns under 50 examples and counts skipped examples whose label the model does not know. Fixing a bad score (Platt or isotonic) stays in the CLI.
- Drift page: shows PSI and KS for confidence and input length, and PSI for label mix, with alerts shown on screen only. Saving a reference profile needs the `train` role, CSRF and same-origin, and is audited.
- **Bug fixed in `aistudio/monitor.py`:** the saved reference rounds values to 6 decimals but live values were not rounded. For a near-certain model, identical data scored KS 0.5 and raised a false confidence alert. Live values are now rounded the same way. Regression test added. Drift reports produced before this fix could contain that false alert.
- Tests: 3 new page tests, 1 regression test. Suite: 526 passed.

## Windows executable (ai-hub.exe)

- Entry: `scripts/ai_hub_exe.py`. Double-click or no arguments starts the hub; any other arguments go to the normal CLI (`ai-hub.exe presets list`).
- Build: `.github/workflows/build-exe.yml` builds on a Windows runner (manual trigger), smoke-tests `--check` and `presets list`, and uploads `ai-hub.exe` with a SHA-256 file. `scripts/build_exe.ps1` does the same on your own Windows machine.
- Verified here: the same PyInstaller recipe built a 49 MB Linux executable that passed `--check`, listed presets, and served the hub and Studio from an empty folder. The Windows `.exe` itself has not been built or run.
- Frozen-app behaviour: the setup check no longer looks for source files or the docs folder (they are inside the app or on GitHub).
- Known limits: the CLI background-job backend starts jobs with `python -m aistudio`, which does not work from a frozen exe. Training from the Studio (threads) works. Unsigned: Windows SmartScreen will warn on first run. No code-signing certificate is configured.
- Tests: 3 new in `tests/test_ws10_release.py`. Suite: 529 passed.

## Missing dependencies fix (found by the first Windows build)

- The first Windows build's smoke test crashed with `No module named 'cryptography'`. Cause: `cryptography` is imported at start-up but was not in `pyproject.toml`, so a fresh `pip install` produced a CLI that could not start. `pillow` (image data) was also undeclared. Both are now in `dependencies`.
- The installers (`install.sh`, `install.ps1`) and the hub setup check only looked for numpy. They now check numpy, pyyaml, cryptography and pillow and offer to install whatever is missing.
- The Windows workflow and `build_exe.ps1` now install from `requirements.lock`.
- Guards: a test fails if any third-party import in `aistudio/` is not declared in `pyproject.toml`, and another checks both installers cover every required package. Suite: 531 passed.

- Second Windows build failure: `requirements.lock` pins numpy 2.5.3, which needs Python 3.12 or newer, but the workflows used 3.11, so pip could not install the lock and PyInstaller was never installed. Both `build-exe.yml` and `ci.yml` now use Python 3.12 (and 3.13 for the CI matrix). The app itself still declares support for Python 3.10+; only the pinned lockfile needs 3.12.
- Third Windows build failure: `requirements.lock` was generated on Linux and pins `pillow==13.0.0.post1`, which does not exist for Windows. The workflows and `build_exe.ps1` now install from `pyproject.toml` (`pip install -e .`), which declares every dependency. The lockfile is kept only as a Linux reference and is not used for cross-platform builds. A test keeps it out of the workflows.
