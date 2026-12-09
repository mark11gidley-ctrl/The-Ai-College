# Privacy and retention

## Keys
- The key is `AISTUDIO_KEY`: base64 of 32 random bytes, AES-256-GCM. Generate one with `python3 -m aistudio keygen`. Keep it in your environment or your keychain. The app never writes it to a file.
- **Not implemented here:** reading the key from the OS keychain (Keychain, Credential Manager, Secret Service). Those libraries are not installed in this environment, so the environment variable is the only source. Losing the key means losing the encrypted files.
- Encrypted files are named `<file>.enc`. The file name is bound into the encryption, so renaming an encrypted file makes it fail to decrypt.
- Encryption is not yet applied to checkpoints, logs, or the spend ledger. Only data files (`.enc`) are encrypted. Checkpoints and `runs/` are plaintext.
- When the CLI reads an `.enc` file it decrypts to a temporary directory and deletes it after use. Plaintext exists on disk for that short time.

## Classification
Every dataset has a sidecar `<file>.meta.json`, written by `aistudio data classify FILE --as CLASS`.

| Class | Training | Hosted APIs / cloud | Retention |
|---|---|---|---|
| public | allowed | allowed | none |
| original | allowed | blocked | none |
| sensitive | blocked unless `--allow-training` was set at classification, plus `--allow-sensitive` per run | blocked | 90 days |
| scraped | allowed (run `scan-pii` first) | blocked | none |

An unclassified dataset is refused for training. This is deliberate.

## Access logging
Reads and writes of sensitive data are appended to `.aistudio/audit.log`. Each entry records who, what, which file, and a record count. Entries never contain record text. The log is hash-chained: `python3 -m aistudio audit verify` detects any edit, deletion, or reordering.

## PII
`aistudio data scan-pii FILE` reports counts and the ids of flagged records. It never prints text. Detected kinds: email, API keys, US SSNs, payment card numbers (only when they pass the Luhn check), phone numbers, and street addresses. **Not detected:** personal names, non-US ID formats, and faces in images. Review the report before training.

## Right to delete
`aistudio data delete FILE --ids a,b --yes`:
1. Removes the records from the plaintext file and from any `.enc` copy. If an encrypted copy exists and `AISTUDIO_KEY` is not set, the delete is refused before anything changes.
2. Records every completed run that used the old data as tainted in `.aistudio/tainted_runs.json`.
3. Logs the deletion with hashes of the record ids, not the ids or text.

**A trained model can memorize training data.** Deleting records does not remove them from a model. For a tainted run you must either retrain without the records or record a documented exception. Choose per case; the app does not decide for you.

## Retention
`aistudio data purge DIR` lists sensitive datasets past their retention period. Deletion requires `--yes`. A purge removes the plaintext, the `.enc` copy, and the sidecar, and logs the content hash.
