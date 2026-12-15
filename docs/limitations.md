# Limitations

## Not implemented, and why

- **Pretrained vision models:** need weights downloaded from a model hub, which this build does not do. Small PyTorch text models trained from scratch are built (`docs/pytorch-models.md`), and LoRA fine-tuning of a chat model you have downloaded yourself is built (`docs/chat-specialists.md`); 4-bit QLoRA is not.
- **LLM-as-judge:** the judge is an interface only. A real judge needs a model.
- **GUI wrapper (Tauri or Electron):** no crate cache, so the Rust build cannot fetch dependencies here.
- **SSH and cloud backends:** no host or account is available. The job interface runs locally only.
- **Keychain key storage:** no keychain library. The key comes from `AISTUDIO_KEY` only.
- **Hosted provider:** not wired. It needs a named provider and a monthly budget, and both have to be chosen by you.
- **Scraper:** no sites approved (policy in `docs/scraping-policy.md`).
- **Bayesian search:** a simplified discrete TPE (`tpe_search` in `aistudio/sweep.py`, tested in `tests/test_tpe.py`) is included. Gaussian-process search and an Optuna backend are not built.
- **Gradient checkpointing, bf16:** not built. ONNX export is built for the PyTorch families and needs the `onnx` extra.
- **Streaming responses with cancellation:** no generative model to stream from.
- **Name and face PII detection:** not implemented. Only the patterns in the data-prep guide are detected (emails, phones, addresses, API keys, SSNs, Luhn-valid card numbers).
- **Progress bars with a plain-text fallback:** not built. Long commands print text only.
- **Perceptual near-duplicate detection:** O(n²) comparison, suitable for a few thousand images.
- **Language detection:** a stopword heuristic for English against other Latin text. Texts without stopwords are kept as unknown.

## Limits of what is built

- **Installer and launcher:** tested on Linux only. The Windows scripts (`install.ps1`, `ai-hub.cmd`) and the macOS installer were written without a machine to run them on, and have not been run. The installer does not start the hub at login. The hub is a localhost web page, not a native desktop app. It runs only while its terminal is open.
- **Browser app link:** the hub links to the browser app artifact, which only its owner can open.

- **Lazy AdamW** (`optimizer = "lazy_adamw"`, opt-in) updates only the features present in each batch. It is not the same optimizer as dense AdamW: it matches it only when every feature appears in every step. Measured on the benchmark data it was faster but less accurate, so it is off by default.
- **Trigram features** (`ngram_max = 3`) are opt-in. On the benchmark data they were not clearly better than bigrams.
- **Label smoothing** is available but was measured worse on the benchmark data (0.773 against 0.811 validation). It is off by default.
- **`balanced-v2`** is proposed, not the default. Its test accuracy has not been reported, and it will not become the default without more evidence on other data.
- **Exit codes** come from the shared table, and `main` maps unexpected exceptions to them. Individual command handlers still return their own codes in some places, so a few commands may return 1 where 2 would be more precise.
- **Access control:** the roles file is trusted, not authenticated. Anyone who can edit `.aistudio/roles.json` can grant themselves admin. The solo default is admin.
- **API keys** are stored in a local file as SHA-256 hashes. There is no key-management service. Serving is loopback only unless you give it HTTPS and API keys (see `docs/serving.md`); serving on the public internet would still need a reverse proxy you configure yourself.
- **Audit log** is plain text inside a hash chain. Anyone with file access can read it. It records hashes for deletions, not record text.
- **Deletion** removes records from the plaintext and encrypted copies and taints the runs that trained on them. A model that memorized deleted data stays tainted until you retrain it or record a documented exception.
- **Performance:** on 40,000 records, one run takes about 8 s on 2 CPUs. AdamW updates take about 29% of that and feature hashing about 10%. Feature results are cached per dataset and settings.

## Benchmark caveat

Every measured number in this project comes from one synthetic dataset (`hard.jsonl`, 18,000 records, 12 classes, 12% label noise), plus the built-in demo data. They show relative behaviour on that data, not real-world accuracy. Profile defaults may not transfer to other data. Test accuracy is reported only when asked, and no demo-data result is presented as real.
