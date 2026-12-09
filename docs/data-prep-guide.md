# Data preparation

1. Validate: `python3 -m aistudio data validate FILE`. Errors name file, line, and field.
2. Classify before anything else: `python3 -m aistudio data classify FILE --as original|public|sensitive|scraped`. Unclassified data is refused for training.
3. Clean: `python3 -m aistudio data clean FILE -o clean.jsonl`. Steps: empty, length, language (texts with no evidence are kept), exact and near-duplicate removal, PII redaction (email, API keys, SSNs, Luhn-valid cards, phones, street addresses), toxicity (only with a wordlist), conflict detection. A warning is printed if a whole label disappears.
4. Scan PII before training scraped or sensitive data: `python3 -m aistudio data scan-pii FILE`. It prints counts and record ids, never text.
5. Preview: `python3 -m aistudio preview FILE -o preview.html`. Labels, class balance, and samples; all escaped.
6. Images: `python3 -m aistudio images FOLDER --manifest manifest.jsonl` lists labels from folder names, corrupt files, and exact and near-duplicate groups (average hash, Hamming distance ≤ 5).

Dataset-specific transforms are not added: they need you to say what each field and label means (see the Phase 1 question).
