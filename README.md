# The Ai College

A local, privacy-first studio for building and training small specialist text classifiers.
Everything runs on your machine. No data leaves it unless you add a provider yourself.

## Specialist presets

Each preset is a named label set, a tuned training configuration, and a generated demo dataset.
Replace the demo data with real labelled examples before relying on a model.

    python3 -m aistudio presets list
    python3 -m aistudio presets show sentiment
    python3 -m aistudio presets new support-triage ./my-support-bot
    python3 -m aistudio presets train support-triage ./my-support-bot/data.jsonl ./my-support-bot/run

Built-in presets: `support-triage`, `sentiment`, `intake-router`, `tutor-topic`, `code-router`,
`recipe-tagger`. Training refuses labels that are not in the preset, rather than guessing.

## Engine

- Hashed 1–3-gram features, numpy logistic regression with AdamW, cosine or linear warmup schedules.
- Checkpointing with exact resume, and SIGTERM preemption.
- Optional AES-256-GCM encryption at rest (set `AISTUDIO_KEY`), covering checkpoints, model weights and the spend ledger.
- Data validation, PII scanning and redaction, dataset classification, retention and deletion.
- Evaluation (accuracy, macro-F1, NLL), sweeps (grid, random, successive halving, TPE-style), model registry, loopback-only serving, experiment tracking, and a hash-chained audit log.
- A hosted-provider adapter with a monthly token budget, retries and usage recording (no provider is wired in by default).

## Development

    python3 -m pytest -q

See `docs/` for the quickstart, data-prep guide, privacy and retention notes, and the config reference.
