# Project status

Last updated: 2026-12-14. The only source of truth is the GitHub repository
`github.com/mark11gidley-ctrl/The-Ai-College`. Older copies in earlier sandboxes are out of date.

Work now follows the roadmap (the Claude Doc "The Ai College roadmap", Phases 0 to 10). Each phase
lands as its own pull request, stacked in phase order, so they merge one at a time.

## Where it stands

- About 14,000 lines of Python and roughly 535 tests. The full suite passes on Linux with Python 3.13.
- A local, privacy-first studio for small specialist **text classifiers**: numpy logistic regression
  and an embedding-bag model, plus two PyTorch models (a small transformer and a sentence-embedding
  model) when PyTorch is installed, with crash-and-resume training, encrypted checkpoints, sweeps, data
  quality tools, evaluation, a Studio web UI, a local serving API with hashed keys, roles and an audit log.
- `ai-hub.exe` builds on GitHub's Windows runners (`build-exe` workflow, manual trigger) and passes
  its smoke test there. It has not yet been opened on a real Windows desktop.
- The Windows installer (`TheAiCollege-Setup-<version>.exe`) is built and tested on GitHub's Windows
  runners by the same workflow: install with PyTorch (CPU build), checks, upgrade, uninstall. The CUDA
  PyTorch build, the Ollama option and the installer's own windows have not yet been tried on a real PC.
- Every accuracy number so far comes from synthetic or demo data. None of them says how good a model
  is on a real job yet (see `docs/limitations.md`). Phase 1 adds the tools to get that number from
  your own labelled examples.

## Phase 0: lock in what exists

Done in code:
- `aistudio hardware`: reports CPU, RAM, free disk, any graphics card (through `nvidia-smi`, or torch
  if installed) and which roadmap tiers this machine can train, with safe starting batch sizes.
  `--save FILE` writes the report as JSON so it can be attached to an issue or shared.
- CI lint job: every `pyflakes` warning fixed (unused imports, one undefined type name, two dead
  variables), so the `types-and-lint` job can pass.
- Secret scan: run with no arguments it used to scan zero files, so CI's scan checked nothing. It now
  scans every tracked file. One fake key in a test is marked as a fixture.
- First full CI run fixed: a race in the SSH job status check (a finished job could read as failed),
  image-folder and backup paths that broke on Windows (backslashes in names), and Unix line endings
  for shell scripts on Windows checkouts. Tests that rely on POSIX signals or a POSIX fake SSH host are
  skipped on Windows, with the reason in the test.
- Known limit on Windows: cancelling a local training job stops it without a final checkpoint, because
  Windows cannot deliver a catchable SIGTERM. Work since the last periodic checkpoint is lost.
- This status file brought up to date.

Needs the owner's PC (cannot be done from a cloud sandbox):
1. Download `ai-hub.exe` from the latest successful `build-exe` run, open it, click through every Studio
   page and note anything broken.
2. Run `python -m aistudio hardware` (or `nvidia-smi`) and keep the result. It decides how far
   Phases 3 and 4 can go locally.

Decisions still open (owner's call):
- Retire, merge or keep the older separate browser app.
- Keep the repository public or make it private.

## Phase 1: one specialist on real data

Done in code:
- `aistudio project`: a project folder for one real task. `init`, `import` (Gmail or Thunderbird
  `.mbox` exports, a folder of text files with label subfolders, CSV/TSV, or plain lines), `label`
  (one example at a time in the terminal, least-sure first once a model exists), `status`, `export`
  and `experiment`.
- Personal details are replaced on import by default, and duplicates are dropped.
- A locked test set chosen by a stable hash, so adding examples never moves it.
- `experiment` trains each profile over three seeds, picks by validation score only, then scores the
  chosen model once on the test set against naive Bayes and a most-common-label baseline, with a paired
  bootstrap. It writes `report.md` and keeps the best run.
- Guide: `docs/real-data-guide.md`.

Needs the owner:
1. Choose the real task (for example sorting your own mail into a few folders).
2. Import the examples and label 300 to 1,000 of them. Only you can judge the right label.
3. Run `aistudio project experiment` and read the report. If the model does not beat the baselines,
   that is the answer for now: label more, or choose a clearer task.

## Phase 2: first working version

Done in code:
- **Start here** in the Studio (`/start`): one path from a new project to a model in use. Upload an
  `.mbox`, CSV/TSV, text file or a zip of labelled folders (25 MB limit, zip contents checked), or paste
  examples; check counts and warnings; label one example at a time with buttons; train and test in the
  background; then try the model, download it as a bundle, make it live, start or stop the local API,
  and create an API key. Each action checks roles and is written to the audit log.
- A model is only made live if it does at least as well as naive Bayes and better than guessing the
  most common label on the locked test set.
- `aistudio desktop`: the Studio in its own window through pywebview (optional `desktop` extra), falling
  back to the browser. The packaged exe opens the window when pywebview is bundled.
- `release` workflow (manual): runs the tests, builds the exe with the window, smoke-tests it and puts
  it on a **draft** GitHub release with notes from the changelog. Nothing is public until the owner
  presses Publish.
- `docs/getting-started.md` for new users and `docs/friend-test.md` for watching someone use it.

Needs the owner:
1. Run the `release` workflow with version `1.0.0` when Phases 0 to 2 are merged, try the exe on your
   PC, then publish the draft release if it works. Publishing is public and is your call.
2. Run the friend test with one or two people and file what they trip on.
3. The native window has not been opened on a real Windows desktop yet; only its code and a fake
   window are tested here.

## Phase 3: PyTorch models

- `tinyformer` (small transformer trained from scratch) and `embedhead` (sentence embedding with a small head):
  `aistudio family train-torch`, `family device`, `family bench --torch`, and `predict` for every model type.
- Device pick (CUDA, Apple MPS, CPU) and a batch size from the card's memory, halved on out-of-memory.
- Hashing tokenizer with no vocabulary file; weights saved as arrays, never as pickles.
- `aistudio family export-onnx` with a tokenizer file beside it; a CI job with PyTorch, onnx and ONNX Runtime
  checks the export gives the same answers.
- Tested here with PyTorch 2.15 on CPU. A test shows the small transformer learns word order that the
  sentence-embedding model, which only sees which words appear, cannot.
- `docs/pytorch-models.md`.

Not done: serving these models through `aistudio serve` and the registry (they use predict, batch or ONNX for
now); testing on a real graphics card. Fine-tuning a downloaded chat model is Phase 4 part 2.
Needs the owner: a run on your own PC's graphics card (`aistudio family device`, then `train-torch`).

## Phase 4, part 1: chat tools (no PyTorch needed)

Done in code:
- `aistudio chat build-data`: Q&A files and Markdown documents become chat training examples, with
  PII redaction, dedupe and a hash-based test split. Plain text becomes examples only with a teacher
  model, which writes the question while the passage stays the answer.
- `aistudio chat check-data`: format checks and test-into-train leak check.
- Eval harness: checkable answers (exact, contains, regex, number, choice) and an LLM judge with a
  fixed rubric whose hash is saved; paired comparison of a model with its base and a bootstrap interval.
- Ollama client (this computer only), Modelfile writer and `ollama create` wrapper.
- `aistudio chat plan`: base model and LoRA or QLoRA settings from the graphics card's memory.
- **Chat** page in the Studio: two models side by side, and a test set run on both in the background.
- `docs/chat-specialists.md`.

Needs the owner: Ollama on your PC with a small model pulled, and a test set written for your subject.

## Phase 4, part 2: LoRA fine-tuning and GGUF export

Done in code:
- `aistudio chat lora-train`: LoRA layers on a frozen base model, loss on the assistant's replies only
  (through the base model's chat template), AdamW with warm-up and linear decay, gradient accumulation
  and clipping, a test-set loss each epoch, the batch halved on out-of-memory, settings from `chat plan`.
- Adapters saved in the Hugging Face PEFT layout (safetensors, no pickle), reloadable and mergeable.
- `aistudio chat lora-gguf`: a GGUF adapter file in llama.cpp's own layout, for Ollama's `ADAPTER` line,
  written with numpy alone.
- Base models load from a folder on this computer; a download needs `--download` and
  `privacy.network_allowed`.
- Tested here with PyTorch 2.15 on CPU on a tiny Llama-shaped model, which learns its six answers while
  its base weights stay unchanged. The CI PyTorch job also trains on a real (random, local) transformers
  Llama through the command and reads the GGUF file back with llama.cpp's `gguf` package.

Not done yet: 4-bit QLoRA (bitsandbytes), merged full-model GGUF export, and the Studio page for training.
Needs the owner: a real base model downloaded to your PC, a run on its graphics card, and a check in
Ollama that the adapter loads and answers better than the base (`chat test`).

## Phase 5, part 1: serving a team on the same network

- `aistudio serve --host ADDRESS --tls-cert --tls-key`: any address other than loopback needs HTTPS and an
  API key file with a live key; otherwise it is refused with a message that says what's missing.
- TLS 1.2 or newer, handshake per request thread, early error answers drain the request body so clients
  see the answer rather than a reset.
- `docs/serving.md` explains the setup, including a self-signed certificate for a test.

Needs the owner: a certificate your teammates trust, and a firewall rule for the port.

## Phase 5, part 2: Studio team mode

- `aistudio ui --accounts`: everyone signs in with a local account and acts with its role. Listening on
  the network needs team mode and HTTPS.
- Roles come from the account unless `.aistudio/roles.json` names the person; a disabled account has none.
- Per-session form tokens, HttpOnly SameSite=Strict cookie (Secure over HTTPS), sign-in lockout, one
  failure message, sign-in events in the audit log.
- `docs/team-mode.md`.

Needs the owner: accounts for your teammates, a certificate they trust, and a firewall rule for the port.

## Phase 5, part 3: sharing

- `aistudio presets export` and `presets install`: one file per preset with a checksum, fully validated,
  no clash with built-in or existing presets.
- Plugins that run: `aistudio plugin new`, `trust`, `untrust`, `run`. Only trusted, unchanged plugins of
  kind `transform` run, in their own process with no secrets, an empty folder and a time limit.
- `docs/sharing.md`.

Not done: a place to publish and browse shared files (that's the Phase 7 library, which needs hosting).

## Phase 6: the College in the app

- `aistudio learn`: four Foundations lessons that look at your own run or data, three challenges scored
  on a hidden test set against the commonest-answer baseline, progress per person, a local completion
  page that says it isn't an accredited qualification, and a class view for admins.
- Learn page in the Studio, with the same form token and same-origin checks as every other form.
- `docs/college.md`.

Not done: video, a public course site or real certificates; those need hosting and an accrediting body.

## Phase 7: the specialist library

- `aistudio library`: `.aicspec` files with the model, its model card and a test set; every listed
  score is measured on this computer; unknown licences and personal details are refused.
- A library folder with publish, install, rate, report, admin takedown with a block list, and remix
  that records where a specialist came from.
- Library page in the Studio; `docs/library.md`.

Not done: a hosted marketplace (a website, accounts for publishers, moderators, payments). That needs a
server, a budget and people to run it. `library export-index` writes the listing such a site would show.

## Phase 8, part 1: teacher-student training

- `aistudio distill label`: a teacher (the Ollama app, or a hosted provider with a monthly token budget)
  labels text; votes keep only answers that agree; every label is marked as the teacher's.
- `aistudio distill check-teacher`: the teacher's accuracy against your own labels before you use it.
- `docs/teacher-student.md`.

Needs the owner for a hosted teacher: a provider, an API key and a monthly budget.

## Phase 8, part 2: picture and sound specialists

- `aistudio image` and `aistudio sound`: train on a folder with one subfolder per label, predict on files.
- Features are fixed and numpy-only (thumbnail, colour, edge directions; pitch bands, loudness, hiss).
- `docs/media.md`.

Not done here: neural picture and speech models. Those are Phase 3 and wait on PyTorch.

## Phase 8, part 3: agent specialists

- `aistudio agent check|ask|safety` with a toolbox of built-in tools (lookup, search, calculate, note).
- The loop refuses unknown tools and bad arguments, asks a person before every write, fences tool results
  as data and stops after 6 calls.
- The safety suite: planted instructions, out-of-scope requests, made-up tools, refused writes, own cases.
- `docs/agents.md`.

Not done here: training a model on tool-use examples. `chat lora-train` (Phase 4 part 2) can fine-tune on them once they are written as chat examples.

## Phase 8, part 4: run anywhere

- `aistudio portable --to python|js|html`: one file, no install, no network; tested against the College's
  own answers (and the BLAKE2b hash in JavaScript against Python's).
- `docs/run-anywhere.md`.

Not done here: app-store apps (need the owner's developer accounts and signing) and exports for
embedding-bag, picture and sound specialists.

## Phase 9, part 1: teams

- `aistudio team project ...`: shared projects, each a folder with its own roles (unlisted users have no
  access), audit log, library and registry.
- `aistudio admin policy ...`: publish roles, spend and token caps, hosted models on or off, retention
  limit, required accounts. Enforced by library publish, training's cost check and the hosted teacher.
- `aistudio admin check` and `admin audit-export`.
- `docs/teams.md`.

## Phase 9, part 2: on-site server edition

- `aistudio server init|doctor|backup|start`: server settings, a systemd service, a nightly backup
  timer and a Docker Compose file; start is refused until HTTPS, key permissions, an admin account and
  required sign-in are in place.
- Read-only `/admin` page in the Studio.
- `docs/onsite.md`.

Not done here: installing the service on a real machine (needs root there) and single sign-on with an
outside identity provider.

## Phase 10: the code-only parts

- Public API version 1 under `/v1`, with batches, structured errors and a version header; Python and
  JavaScript clients in `clients/`; `docs/public-api.md`.
- The Studio can be installed as an app (web app manifest and icon; no offline storage).
- `aistudio library site`: static community pages from the library.

Not done here, because each needs an account, money or other people: cloud training on demand (the
cloud backend waits for a provider and budget), app-store apps, a hosted public endpoint with developer
sign-up, and a hosted community site with accounts and moderation.

## The router (after the roadmap)

- `aistudio router`: a team of specialists behind one entry point. A specialist is picked by confidence or
  by a trained gate; unsure questions go to a bigger Ollama model; chat specialists are routed by the gate.
- `router eval --sweep`: the team's score and fallback share at each threshold, plus the big model alone
  and the specialists alone (step 7 of the small-versus-big experiment).
- Router page in the Studio; `docs/router.md`.

Not done here: a hosted fallback model (it would need the hosted teacher's budget and data checks) and a
router endpoint in `aistudio serve`.

## The scorecard (after the roadmap)

- `aistudio scorecard`: the results sheet for the small-versus-big experiment. One locked test set; small
  runs, a big Ollama model (with a fair prompt of examples per label) and the router's team scored on it,
  resumable; side-by-side report with paired 95% ranges, each label's F1, speed, size and memory, and a
  verdict. Scorecard page in the Studio; `docs/scorecard.md`.

Not done here: teacher-written practice questions (step 5 of the experiment) and scoring a LoRA chat model
directly; a LoRA model is scored through Ollama with `--ollama` after `chat ollama-create`.

## Later phases

Tracked in the roadmap document and in each phase's pull request. This file is updated as each lands.

## Blocked or needs the owner

- torch is an optional extra in `pyproject.toml`; the basic app and its tests run without it. A real
  graphics-card run needs your PC.
- Hosted provider: needs a named provider and a monthly budget.
- Code signing: needs a paid certificate.
- SSH and cloud backends: need a host or an account.

## Reference

- Phase 0 audit from the first build: `docs/phase0-audit.md`.
- Design decisions: `docs/DECISIONS.md`.
- What is not built and why: `docs/limitations.md`.
