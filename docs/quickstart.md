# Quickstart (CLI)

Run from the repo root. Requirements: Python 3.10+, numpy, PyYAML.

```bash
python3 -m aistudio doctor                                   # check libraries, disk, RAM, GPU
python3 -m aistudio data validate examples.jsonl             # errors name file, line, field
python3 -m aistudio data clean examples.jsonl -o clean.jsonl # dedupe, language, PII redaction
python3 -m aistudio data stats clean.jsonl                   # counts, labels, length histogram
python3 -m aistudio train configs/example.yaml clean.jsonl runs/first
python3 -m aistudio runs list runs
python3 -m aistudio spend status
python3 -m aistudio spend estimate --hours 2 --rate 0.5
```

## Data format

JSONL, one object per line: `{"text": "...", "label": "...", "id": "optional", "meta": {}}`. CSV, Parquet, and Hugging Face JSON are also accepted.

## Checkpoints and resume

- `train.checkpoint_every_steps`: the CLI defaults to 200 if a config omits it. The library default is 0 (epoch-end checkpoints only), kept for hash compatibility with existing configs.
- If a run dies, re-run the same command with the same run directory. It resumes from the last checkpoint. It refuses to resume if the config, the dataset, or a checkpoint's checksum has changed.

## Spend

Local runs cost nothing and are always allowed. A paid estimate is checked against the caps before the run starts. Default caps: $25 compute, $15 API tokens, $10 storage, $50 total. Alerts fire at 50%, 80%, and 100%. The ledger is `.aistudio/spend.json` and is git-ignored.
