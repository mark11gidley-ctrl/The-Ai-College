# Limitations

Not implemented, with the reason:
- **LLM and vision models (LoRA, QLoRA, full fine-tuning, pretrained vision):** torch is not installed and cannot be installed in this environment.
- **LLM-as-judge:** the judge is an interface. A real judge needs a model; the one here cannot run it.
- **GUI wrapper (Tauri or Electron):** no crate cache, so the Rust build cannot fetch dependencies here.
- **SSH and cloud backends:** no host or account is available.
- **Keychain key storage:** no keychain library; the key comes from `AISTUDIO_KEY` only.
- **Encryption of checkpoints, logs, and the spend ledger:** only data files are encrypted.
- **Scraper:** no sites approved (policy in `docs/scraping-policy.md`).
- **Bayesian search (TPE, GP):** random, grid, and successive halving only.
- **Gradient checkpointing, bf16, ONNX, GGUF:** need torch or the ONNX/GGUF libraries.
- **Streaming responses with cancellation:** no generative model to stream.
- **Name and face PII detection:** not implemented; only the patterns listed in the data-prep guide.
- **Perceptual near-duplicate detection:** O(n²) comparison; suitable to a few thousand images.
- **Language detection:** a stopword heuristic for English versus other Latin text. Texts without stopwords are kept as unknown.
- **Performance:** on 40,000 records one run takes about 8 s on 2 CPUs. AdamW updates take about 29% of that and feature hashing about 10%. Feature results are cached per dataset and settings.
- **Access control:** solo default is admin; the role file is trusted, not authenticated.
