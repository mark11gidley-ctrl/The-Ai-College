# Changelog

## Unreleased (roadmap)

- Phase 0: `aistudio hardware` command; lint job clean; secret scan now covers every tracked file; status doc updated; first full CI run's failures fixed (SSH status race, Windows paths and line endings).
- Phase 1: `aistudio project` for real-data projects (import from mbox, folders, CSV; terminal labelling; locked test set; experiment over seeds against naive Bayes and majority baselines with a paired bootstrap); `docs/real-data-guide.md`.
- Phase 2: Start here guided flow in the Studio (upload, check, label, train and test, try, download, make live, local API, API key); `aistudio desktop` window via pywebview; release workflow that makes a draft release; getting-started and friend-test docs.
- Phase 3: PyTorch model types `tinyformer` (small transformer) and `embedhead` (sentence embedding with a small head): `aistudio family train-torch`, `family device` (CUDA, Apple MPS or CPU, with a batch size from the card's memory, halved on out-of-memory), `family bench --torch`, `family export-onnx`; `predict` works with every model type; a CI job with PyTorch; `docs/pytorch-models.md`.
- Phase 4, part 1: `aistudio chat` (build-data, check-data, plan, models, ask, test, modelfile, ollama-create); chat eval harness with checkable answers and a fixed-rubric judge; local-only Ollama client; Chat page in the Studio; `docs/chat-specialists.md`.
- Phase 4, part 2: `aistudio chat lora-train` (LoRA fine-tuning with PyTorch and transformers, loss on the answers only, plan settings, out-of-memory halving, adapter saved in the PEFT safetensors layout) and `chat lora-gguf` (GGUF adapter for Ollama and llama.cpp, written without extra packages); `lora` extra.
- Phase 5, part 1: `aistudio serve` can serve a team on the same network, only with HTTPS (`--tls-cert`, `--tls-key`) and API keys; any other non-loopback bind is refused.
- Phase 5, part 2: Studio team mode (`aistudio ui --accounts`): sign-in with local accounts, account roles, per-session form tokens; network listening only with team mode and HTTPS.
- Phase 5, part 3: shareable presets (`presets export`, `presets install`); plugins that run once trusted (`plugin new`, `trust`, `untrust`, `run`), in their own process with no secrets and a time limit.
- Phase 6: the College in the app: `aistudio learn` (lessons that look at your own run or data, challenges scored on a hidden test set, progress, a local completion page, a class view for admins); Learn page in the Studio; `docs/college.md`.
- Phase 7: the specialist library: `aistudio library` (pack `.aicspec` files with a test set, verify by scoring it here, licence and privacy checks, publish, install, rate, report, takedown with a block list, remix with lineage, export a listing for a website); Library page in the Studio; `docs/library.md`.
- Phase 8, part 1: teacher-student training: `aistudio distill label` and `check-teacher`, with the Ollama app or a budget-capped hosted provider as teacher; votes and agreement; teacher labels marked as such; `docs/teacher-student.md`.
- Phase 8, part 2: picture and sound specialists: `aistudio image train|predict` and `aistudio sound train|predict` on a folder per label, with fixed numpy features, a held-back score against a baseline, and the usual classification and role checks; `docs/media.md`.
- Phase 8, part 3: agent specialists: `aistudio agent check|ask|safety`, a toolbox file of built-in tools with typed arguments, writes only after a yes each time, tool results fenced as data, and a safety suite (planted instructions, out-of-scope requests, made-up tools, refused writes, your own cases); `docs/agents.md`.
- Phase 8, part 4: run anywhere: `aistudio portable --to python|js|html` writes one file that runs a text specialist with nothing installed (Raspberry Pi, Node, a browser or phone), giving the same answers as the College; `docs/run-anywhere.md`.
- Phase 9, part 1: teams: `aistudio team project create|list|members|add|remove` (shared projects with their own roles, audit log, library and registry, private to members); `aistudio admin policy|check|audit-export` (who can publish, spending and token caps, hosted models on or off, retention limits, required accounts); `"*"` in roles.json sets the role of unlisted users; `docs/teams.md`.
- Phase 9, part 2: on-site server edition: `aistudio server init|doctor|backup|start` (server settings, systemd service and backup timer, Docker Compose file, a check that blocks start until HTTPS, key permissions, an admin account and required sign-in are in place, nightly encrypted backups that keep the newest few); read-only `/admin` page in the Studio; `docs/onsite.md`.
- Phase 10 (code-only parts): public API version 1 (`/v1/health`, `/v1/models`, `/v1/predict` with batches of up to 32, `/v1/metrics`, structured errors, `X-API-Version`) and dependency-free Python and JavaScript clients in `clients/`; the Studio can be installed as an app on a phone or computer (web app manifest and icon, no offline storage); `aistudio library site` writes the library as static community pages; `docs/public-api.md`.
- Router: `aistudio router` (add, remove, gate, train-gate, fallback, show, ask, eval) sends each question to the specialist that fits it, picked by confidence or by a trained gate, and hands questions no specialist is sure about to a bigger Ollama model; `router eval --sweep` scores the team, the big model alone and the specialists alone, with the share sent to the big model at each threshold; Router page in the Studio; `docs/router.md`.

## 0.1.0 (unreleased)

- Model families: numpy logistic regression (default), hashed-embedding bag family, multi-label with per-label thresholds, Platt and isotonic calibration.
- Explainability and monitoring: per-prediction contributions, global importance, error export, PSI/KS drift, opt-in prediction log.
- Data platform: TSV, XLSX (optional extra), manifest importers; agreement statistics; adjudication; Label Studio export; uncertainty ranking; dataset cards; streaming MinHash dedupe; templated synthetic data with holdout guard; record diff.
- Evaluation and safety: regression snapshots, safety probes, fairness disparity checks, judge with rubric hash, model cards (Markdown and HTML).
- Experiments: holdout-verified leaderboard, notebook export, retrain check with exit codes.
- Security: local accounts with scrypt, key rotation with rollback, encrypted backup, detector interface, data-subject export.
- Compute and cost: SSH backend with detached jobs, cloud backend behind an optional client, cost preflight, fixture transport for replay.
- Data sourcing: approved-domain only, robots.txt, rate limits, provenance, takedown.
- Packaging: Dockerfile (non-root), CI workflow (manual trigger), release checklist.
