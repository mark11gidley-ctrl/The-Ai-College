# Phase 0: Audit and smoke test

Date: 2026-12-07. Repo: `/home/claude/ai-studio-platform` (commit `0e3fb18`).

## 1. Pipeline map

| Stage | What exists | Connected to GUI? |
|---|---|---|
| Ingestion | `aistudio/data/io.py`: JSONL, CSV, HF JSON, Parquet (needs pyarrow, not installed) | No |
| Cleaning | `aistudio/data/clean.py`: empty/length/language filters, exact + MinHash near-dedupe, PII redaction (email, API key, phone, address), toxicity filter | No |
| Versioning | `aistudio/data/versioning.py`: SHA-256 content hash, lineage with parents, tamper check | No |
| Splits and leakage | `aistudio/data/split.py`: stratified seeded splits, normalized-text and id leakage checks | No |
| Preprocessing | `aistudio/text.py` and `train/model.py`: blake2b hashed n-gram features; no tokenizer, no cache | No |
| Training | `aistudio/train/loop.py`: numpy logistic regression, AdamW, schedules, clipping, accumulation, spike detection, early stop, budget stop | No |
| Checkpointing | `aistudio/train/checkpoint.py`: atomic, checksummed, top-K, exact resume | No |
| Evaluation | Validation loss and accuracy only, inside the loop | No |
| Export | None | No |
| Serving | None | No |
| GUI | `/home/claude/ai-studio/index.html`: a separate vanilla-JS browser app (Naive Bayes, LR, TF-IDF retrieval, CV, active learning, Training Lab). It shares no code or data format with the Python engine. | Not connected |
| CLI / API | None (`aistudio/cli.py` does not exist) | n/a |

## 2. Hardware

- CPU: 2 vCPU (x86_64, Linux 6.18)
- RAM: 8 GB total, about 7.7 GB free
- GPU: none (`nvidia-smi` not found). No Apple Silicon.
- Disk: 60 GB free on `/home/claude`
- Libraries: Python 3.13.18, numpy 2.5.3, PyYAML 6.0.3, Pillow 13.0.0 present.
  Missing: torch, pyarrow, datasets, safetensors, onnx.
- Fit: a numpy model with 2^16 features fits easily. A transformer or vision model does not run here. The largest model that is practical on CPU is roughly a few million parameters, and only with a small batch.

## 3. Smoke tests

Run with `scripts/smoke_phase0.py`:

| Metric | Value |
|---|---|
| Records | 900 (3 classes) |
| Clean | 0.31 s |
| Split | 0.003 s |
| Train, 3 epochs, 48 steps | 0.13 s |
| Throughput | 95,554 tokens/s (token = word-level feature unit) |
| Validation accuracy | 1.00 |
| Peak RSS | 57 MB |

Scaling probe (clean only, random text):

| Records | Clean time |
|---|---|
| 2,000 | 0.03 s |
| 10,000 | 0.12 s |

Training on 40,000 records (8 epochs) ran for about 6 seconds before the kill test, with no memory issue observed. Peak RSS was not measured at that size.

Model paths the app claims: only path (d)-style hashed logistic regression is implemented. Paths (a) LLM fine-tuning, LoRA, QLoRA, and (b) pretrained vision fine-tuning are not implemented, because torch is missing. Path (c), small custom model from scratch, is the logistic regression. The browser app's Naive Bayes and LR are a separate implementation.

### Kill test (SIGKILL after 6 s, then resume)

Run with `scripts/kill_resume_test.py`, 40,000 records, 8 epochs.

| `checkpoint_every_steps` | Checkpoints on disk when killed | Resume point | Notes |
|---|---|---|---|
| 0 (default) | epoch_0001, epoch_0002, last, manifest | step 1689 | Resumed from the last epoch boundary. Work since then was lost. |
| 50 | epoch_0001, epoch_0002, last, manifest, **last.npz.tmp** | step 1600 | Resumed from the last 50-step checkpoint. A temp file from the interrupted write was left behind. |

Both runs finished with `early_stopped` after the resume.

The exact-resume property (bit-identical weights) is verified in-process by `tests/test_train.py`. The SIGKILL test shows resume works across a real process kill, but it does not compare the final weights to an uninterrupted run. That comparison still needs a test.

## 4. Ranked problems (top 15)

Ranked by impact on reliability, speed, cost, privacy, and output quality.

1. **No LLM or vision model path.** Only hashed logistic regression exists; torch is missing. Phase 3 paths (a) and (b) are absent. *Repro:* `python3 -c "import torch"` fails; no adapter modules exist.
2. **GUI and engine are disconnected.** The browser app and the Python engine have separate implementations and data formats, so a GUI run never reaches the engine. *Repro:* open `index.html`; it stores data in localStorage and calls no backend.
3. **No CLI or backend API.** Training can only be started by importing Python. *Repro:* `ls aistudio/cli.py` fails.
4. **Default checkpointing is per epoch only** (`checkpoint_every_steps=0`). A kill loses up to a full epoch. *Repro:* `scripts/kill_resume_test.py <dir> 0`, kill after 6 s, resume: resumed at step 1689 when the last epoch boundary was earlier than the kill point.
5. **Orphaned temp file after a kill mid-write.** `last.npz.tmp` remains and is never cleaned up. *Repro:* `scripts/kill_resume_test.py <dir> 50`, kill during a checkpoint write, then `ls <dir>/checkpoints`.
6. **No encryption at rest.** Datasets, checkpoints, logs, and the manifest are plaintext. No keychain integration. *Repro:* `grep -rn "encrypt\|keychain" aistudio` finds nothing.
7. **No sensitive-data classification or per-dataset egress block.** Public, original, sensitive, and scraped tags do not exist. *Repro:* `grep -rn "classif\|sensitive" aistudio/data` finds nothing.
8. **Redaction covers text only, and only four kinds.** Email, API key, phone, and address are handled. Names, government IDs, card numbers, and image faces are not. There is no redaction report for review. *Repro:* `aistudio/data/clean.py` `redact()`.
9. **No access logging and no retention or deletion record.** Reads and writes of data are not logged, and no deletion path purges caches or exports. *Repro:* `grep -rn "access" aistudio/data` finds no logging.
10. **No cost tracking or pre-run estimate.** The only cost control is a per-run budget pause using elapsed time × rate. There is no monthly tracker, no alerts at 50/80/100%, and no token cost. *Repro:* `grep -rn "monthly\|estimate" aistudio` finds nothing.
11. **Evaluation is limited to loss and accuracy.** No perplexity, F1, mAP, ROUGE, calibration, LLM judge, regression set, safety probes, or A/B comparison. *Repro:* the only metrics written are in `history.json`.
12. **fp16 "emulation" gives no speedup** and is not hardware-aware. There is no OOM recovery and no hardware-based batch-size choice. *Repro:* `train(cfg(precision="fp16_emulated"))` takes the same time as fp32.
13. **Datasets load fully into memory, and scale is unmeasured above 40k records.** No memory mapping and no streaming. *Repro:* `read_records` on a large JSONL.
14. **No image pipeline.** No image folders, perceptual hashes, or corrupt-image detection, though Pillow is installed. *Repro:* `grep -rn "image\|phash" aistudio` finds nothing.
15. **No registry, export, scraper, or serving.** No safetensors, ONNX, or GGUF export, no checksum-tracked model registry or rollback, no batched inference, no robots.txt-aware scraper. *Repro:* `ls aistudio` shows no `registry`, `serve`, or `scrape` modules.

## 4a. Status of the fixes after this audit

- Problem 4: CLI default is now every 200 steps. Config default unchanged (see STATUS.md).
- Problem 5: stale `.tmp` files are removed on store open. Tested with real SIGKILL.
- Problem 3: CLI added (partial).
- Defect found during the CLI run, not on the original list: the language filter dropped stopword-free English and whole classes disappeared. Fixed; cleaning now warns on lost labels.

## 5. Questions for you

Batched, with my recommended default for each. Items 1 and 2 block the next phase.

1. **Which Phase 0 problems first?** Default: 4 and 5 (checkpoint granularity and temp-file cleanup, both small and reliability-critical), then 3 (CLI), then 6 (encryption at rest).
2. **Which open-source models and hosted providers first?** Default: local-only for now. I need your approval before installing torch, which is a new dependency. Models: a small open model such as a 0.5B-class instruction model for LLM fine-tuning, and a small pretrained vision model. Hosted providers: none until you pick one and set a token budget.
3. **Hardware and default location for training?** Recorded: 2 vCPU, 8 GB RAM, no GPU. Default: local CPU training for small models; cloud is opt-in per run with a shown estimate.
4. **Which sites for scraping, and how often?** Default: no scraper until you name sites, frequency, and a size cap.
5. **Should trained models memorize sensitive data?** Default: no. Sensitive data is excluded from training unless you allow it per dataset.
6. **How should deletion interact with trained models?** Default: deletion removes data from datasets, caches, exports, and logs. A model that trained on deleted data is flagged, and you choose between retraining and a documented exception.
7. **GUI wrapper and layout?** Default: keep the browser app as the GUI and wrap it in Tauri later. Layout: projects list, then runs. Needs your confirmation before building.
8. **Which metrics matter per project?** Default: accuracy and macro-F1 for classification; held-out loss and perplexity for generative models.
9. **Monthly cap of $50: split by category?** Default: compute $25, hosted API tokens $15, storage $10. Alerts at 50%, 80%, and 100%.
10. **Will the app serve models to anyone besides you?** Default: only you. This keeps security requirements local, and changing it adds auth and audit work.

## 6. Dependency and approval notes

- Not yet installed and not approved: torch, pyarrow, datasets, safetensors, onnx. Package installs are off in this sandbox, so none can be added here regardless.
- No changes were made to existing configs, datasets, or checkpoints. The Phase 0 scripts only read and write temporary directories.
