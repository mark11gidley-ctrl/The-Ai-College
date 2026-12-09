# Project status: done and to do

Last updated: 2026-12-07 (build-all-stages round). Branch `main`. Tests: 126 passing (`python3 -m pytest -q`). Nothing is pushed to GitHub.

## Done

### Browser app (`/home/claude/ai-studio/index.html`, separate from the Python repo)
- Naive Bayes and logistic regression classifiers, TF-IDF retrieval answers, k-fold cross-validation with fold-safe augmentation, EDA, active learning, pseudo-labelling.
- Training Lab: automatic method selection, and CTSR, a combined curriculum loop. CTSR is my own design and has not been validated.
- Routing fix: a weak intent guess no longer beats a relevant knowledge passage.
- Republished as artifact `b706eda8-…` (version `1796686557-faa6`).

### Python engine (`/home/claude/ai-studio-platform`)
- Data pipeline (commit `cf32015`): JSONL, CSV, HF JSON, and Parquet I/O; schema errors name file, line, and field; content-addressed dataset versions with lineage; exact and MinHash near-dedupe; PII redaction for email, API key, phone, and address; language and toxicity filters; stratified seeded splits; leakage checks; augmentation with provenance. 17 tests.
- Training engine (commit `63999f9`): numpy logistic regression with AdamW, gradient accumulation and clipping, warmup with cosine, linear, or constant schedules, LR finder, spike detection, early stopping, budget stop, atomic checksummed top-K checkpoints, exact resume that refuses changed config, dataset, or checksum. 14 tests, including bit-identical crash-and-resume.
- Config (commit `9a29aff`): validated YAML/JSON with env references (`${env:NAME}`), secret-literal rejection, config hashing. 12 tests.
- Phase 0 scripts (commit `0e3fb18`): `scripts/smoke_phase0.py`, `scripts/kill_resume_test.py`.
- Phase 0 audit: `docs/phase0-audit.md`, with the pipeline map, hardware, smoke results, ranked top-15 problems, and 10 questions.
- Phase 0 fixes (you said "keep going"; I carried out my proposed defaults for problems 4, 5, and 3):
  - Stale `*.tmp` checkpoint files are removed when a store opens (problem 5). Tests: `tests/test_kill_resume.py`.
  - Real SIGKILL tests: the child process kills itself with SIGKILL, and the resumed weights must match an uninterrupted run exactly.
  - CLI defaults `train.checkpoint_every_steps` to 200 when a config omits it (problem 4). The config dataclass default stays 0, so existing saved configs keep their hashes and resumes still work. A new default in the dataclass would be a breaking change and needs your approval.
  - Language filter bug found by the CLI run: short English with no stopwords was classed as foreign and dropped, silently removing whole classes. Texts with no evidence are now `unknown` and kept by default. Cleaning also warns when a label disappears. Tests: `tests/test_regressions.py`.
  - CLI (`python3 -m aistudio`): `data validate|clean|stats`, `train`, `runs list`, `spend status|estimate|record`, `doctor`. Tests: `tests/test_cli.py`.
  - Spend ledger and estimator with the default caps ($25 compute, $15 API, $10 storage; $50 total) and 50/80/100% alerts. Tests: `tests/test_spend.py`.
  - Recommendations round (you said "do all recommendations"), what was done and what could not be:
    - Encryption at rest: AES-256-GCM for data files, key from `AISTUDIO_KEY` only (problem 6). Keychain integration is not possible here: no keychain library, no Secret Service.
    - Data classification with per-dataset policy; unclassified and sensitive data are refused for training (Q5). Tests: `tests/test_security_data.py`.
    - Right to delete: removes records from the plaintext and encrypted copies, taints runs that used them, and logs hashes only (Q6). A model that trained on deleted data stays tainted; the choice to retrain or document an exception is yours.
    - Hash-chained audit log, access logging for sensitive data, and `audit verify` (problem 9). Tests: `tests/test_security_crypto.py`.
    - Retention: 90 days for sensitive data; purge lists until confirmed with `--yes`.
    - PII: SSNs and Luhn-valid card numbers added; reports counts and ids only (problem 8). Names and faces are still not detected.
    - Evaluation: accuracy, macro-F1, NLL and perplexity (defined for the classifier, not a language model), cached by model hash and suite hash (Q8). Tests: `tests/test_eval.py`. Commands: `eval`.
    - Each run writes `config.json`: config, config and data hashes, library versions, and the code commit (Phase 5).
    - Not done, and why: torch and any LLM or vision model (no package installs, no network; Q2 cannot be built here). Tauri or Electron GUI (no crate cache, so the Rust build cannot fetch dependencies; Q7 cannot be built here). Scraper (no sites approved, Q4; the policy is written in `docs/scraping-policy.md`).

## To do

Ordered by the spec's phases. Items marked **blocked** need your answers first (see `docs/phase0-audit.md` section 5).

### Phase 0 follow-ups
- [ ] **Blocked:** fix priority list (Q1) before work starts
- [x] Default checkpoint every N steps (problem 4): CLI default 200; config dataclass default unchanged (needs approval to change)
- [x] Clean up orphaned `*.tmp` files on checkpoint start (problem 5)
- [x] Test: resumed run's final weights equal an uninterrupted run's, across a real SIGKILL

### Phase 1: data layer
- [ ] Image folders with manifests, perceptual hashes, corrupt-image detection (problem 14)
- [ ] Data statistics and preview pages (token counts, histograms, class balance)
- [ ] Streaming or memory-mapped loading for large datasets (problem 13)
- [ ] Dataset-specific transforms: blocked until you describe fields and labels

### Phase 2: privacy and safety
- [x] Encryption at rest for data files, AES-256-GCM, key from `AISTUDIO_KEY` (problem 6). Keychain not possible here.
- [ ] Encrypt checkpoints, logs, and the spend ledger too
- [x] Data classification and per-dataset egress rules (problem 7)
- [x] PII: SSN and card detection added, scan report (problem 8). Names and faces still missing.
- [x] Retention with purge, deletion records, access logging (problem 9)
- [x] Right-to-delete across plaintext and encrypted copies, logs; run tainting. Caches and exports: none exist yet.
- [ ] Scraper: blocked until you name sites, frequency, and size. Policy written in docs/scraping-policy.md.

### Phase 3: model paths
- [ ] Blocked: torch cannot be installed here (no network). Needs an environment with package access.
- [ ] LLM fine-tuning: full, LoRA, QLoRA (problem 1)
- [ ] Pretrained vision fine-tuning (problem 1)
- [ ] Model-hub download with checksum and license display
- [ ] Hosted API adapters with token budgets and response cache
- [ ] Tokenizer and preprocessing cache keyed by tokenizer version and dataset hash

### Phase 4: compute backends
- [ ] Job interface with local, SSH server, and cloud backends (local only so far, no interface layer)
- [ ] Hardware-aware precision and batch size; OOM recovery (problem 12)
- [ ] Cloud backends: blocked until provider and per-job limit are chosen

### Phase 5: training robustness
- [x] Atomic checksummed top-K checkpoints with exact resume
- [x] NaN and spike detection, pause with step report
- [x] Early stopping, LR schedules, LR finder, gradient accumulation and clipping
- [ ] Gradient checkpointing (needs torch)
- [ ] Preemption signal handling (SIGTERM save)
- [x] Run config saved beside outputs (config, hashes, library versions, code commit). Estimated and actual cost not yet in config.json.

### Phase 6: evaluation
- [x] Accuracy, macro-F1, NLL, perplexity for the classifier (problem 11). mAP, ROUGE, exact match, calibration still missing.
- [ ] LLM-as-judge with rubric and recorded judge version
- [ ] Regression set with output diffs
- [ ] Side-by-side checkpoint comparison with win rate
- [ ] Safety probes: refusal, jailbreak, bias, PII regurgitation
- [x] Evaluation cache keyed by model hash, suite hash, and metrics version

### Phase 7: GUI
- [ ] Blocked: no Tauri crate cache and no network to fetch Rust dependencies. Layout still needs your answer.
- [ ] Connect GUI to Python engine (problem 2)
- [ ] Pages: projects, datasets, runs, comparison, evals, registry, spend
- [ ] Notifications (desktop; email and Slack optional)
- [ ] Shortcuts, dark mode, accessibility basics

### Phase 8: registry, export, serving
- [ ] Registry with parent, dataset version, config, evals, license, author; rollback (problem 15)
- [ ] Export: safetensors (numpy writer with read-back check); ONNX and GGUF need their libraries
- [ ] Local serving: batching, streaming with cancel, traffic split
- [ ] Blocked: whether to serve anyone besides you

### Phase 9: API and developer tools
- [x] CLI partial: `data validate`, `data clean`, `data stats`, `train`, `runs list`, `spend`, `doctor` (problem 3)
- [ ] CLI still missing: `eval`, `compare`, `export`, `sweep`, `runs compare`, `promote`, `rollback`
- [ ] Backend API with OpenAPI schema
- [ ] Generated config reference
- [ ] Environment check script
- [ ] Dependency lockfile

### Phase 10: security, quality, docs
- [x] Secrets scan run before each commit batch (manual grep; no hook installed)
- [~] Audit log of deletions, classifications, purges, and sensitive reads: done. RBAC and promotion/config-edit logging: not done
- [ ] Unit tests for each adapter, metric, privacy rule, and cost estimate
- [ ] Integration tests per model path (train, kill, resume, evaluate, export, privacy)
- [ ] Golden-file tests for regression prompts and redaction
- [~] Docs: quickstart, privacy and retention, scraping policy, cost guide written. Data prep, backend setup, config reference still to do.

### Spend tracker
- [x] Ledger, estimator, alerts at 50/80/100%, paid actions blocked at cap; enforced by `train` (default caps; Q9 still to confirm)
- [ ] API-token and storage recording is not wired to any caller yet
- [ ] Idle auto-shutdown and instance check (only once cloud exists)
- [ ] Cost estimator before each run

## Skipped, and why
- **torch-based features** (LoRA, QLoRA, DDP, bf16, gradient checkpointing): torch is missing and package installs are disabled in this sandbox.
- **ONNX and GGUF export**: their libraries are missing; safetensors can be done in numpy.
- **Cloud backends and hosted APIs**: none approved; no spend.
- **Scraping**: no sites approved.


## Build-all-stages round (latest)

Done and tested:
- CLI wiring: `registry` (list, register, promote, rollback, verify), `serve`, `sweep`, `track` (ingest, search, tag, note, compare), `jobs` (submit, status, logs, cancel, fetch), `access` (whoami, set), `images`, `preview`, `lock`.
- Preemption: SIGTERM checkpoints at the next step and stops (tested with a real signal). The `train` command installs the handler.
- Job interface with local backend; SSH and cloud raise NotImplementedError with the reason.
- Model registry with safetensors export, read-back verification, checksums, promote, rollback, licence gate, audit.
- Local serving: micro-batching, traffic split, rate limits, `/metrics`, loopback-only bind.
- Tracking (SQLite), webhook notifications, grid, random and successive-halving sweeps.
- Win-rate comparison, golden-file diffs, safety probes, verbatim-leak check, judge interface, RBAC.
- Image folders: corrupt-file detection, exact and average-hash near duplicates, manifest. Dataset preview page (escaped).
- Featurizer cache keyed by dataset hash and split; concurrent-write race found by the sweep test and fixed.
- Secret scan before commit (hook installed in this clone) and a golden-file redaction test.
- Generated config reference, `requirements.lock`, docs: serving, data prep, backend setup, limitations, cost, privacy, scraping policy.

Measured:
- 40,000 records, 3 epochs, 2 CPUs: about 8.2 s; AdamW update 2.4 s of that; feature hashing about 0.85 s.

Still not done (see docs/limitations.md): torch and LLM or vision models; GUI wrapper; SSH and cloud backends; keychain; encryption of checkpoints, logs, and ledger; scraper; Bayesian search; a real LLM judge; name and face PII detection; the optimization of the AdamW update.
