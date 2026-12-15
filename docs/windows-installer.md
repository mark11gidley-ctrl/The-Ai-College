# Windows installer

`TheAiCollege-Setup-<version>.exe` installs The Ai College on Windows 10 or 11 (64-bit) with nothing
else needed first: no Python, no Git, no command line.

## Installing

1. Download the installer, either from a release on the project's GitHub Releases page, or from the
   newest successful **build-exe** run on the Actions tab (the `the-ai-college-installer` artifact,
   a zip that holds the `.exe`).
2. Double-click it. The installer is not code-signed yet, so Windows SmartScreen may say "Windows
   protected your PC". Choose **More info**, then **Run anyway**.
3. Pick the options (all can be changed later, see below):
   - **Desktop shortcut** and **PATH** (lets any command prompt run `aistudio` and `ai-hub`).
   - **PyTorch**, for the bigger model types and training on a graphics card. It starts ticked when the
     computer has an NVIDIA card. The installer downloads the build that fits: a CUDA build for the
     newest CUDA version the card's driver supports (about 2.5 GB), or the CPU build (about 200 MB).
     A window shows pip's progress; it stays open if something goes wrong.
   - **Ollama**, for chat specialists, the router's big model and the scorecard. Shown only when Ollama
     is not installed yet. The installer downloads Ollama's own installer from ollama.com and opens it;
     you finish that one yourself.
4. Click **Install**. No administrator password is needed: it installs for your Windows account only.

The app then opens on the **Start here** page.

## What goes where

| What | Where |
| --- | --- |
| The app and its own private Python | `%LOCALAPPDATA%\Programs\The Ai College` |
| Your projects, runs, keys and audit log | `Documents\The Ai College` |
| Start menu | The Ai College, The Ai College command prompt, Add PyTorch, Guides, Uninstall |
| Log when the app has no window to print to | `Documents\The Ai College\.aistudio\app.log` |

The private Python is Python's official "embeddable" package from python.org. It ignores any other
Python on the computer and the `PYTHONPATH` setting, so it neither breaks nor is broken by them.

## Adding things later

- **PyTorch:** Start menu > The Ai College > **Add PyTorch** (asks before it downloads). In a command
  prompt the same is `aistudio setup torch`; add `--cpu` for the CPU build on a computer with a
  graphics card.
- **Ollama:** download it from ollama.com.
- **What is installed:** `aistudio setup status` lists the app's Python, PyTorch, the desktop window and
  Ollama.

## Updating and removing

Run a newer installer over the top. It replaces the app's code and keeps PyTorch and your projects.

Uninstall from Windows Settings > Apps, or Start menu > Uninstall The Ai College. It removes the app,
PyTorch and the PATH entry, and keeps `Documents\The Ai College`, so your projects survive. Delete that
folder yourself if you want them gone. Ollama has its own uninstaller.

## Why PyTorch and Ollama are not inside the installer

- **PyTorch** comes in different builds for different graphics cards and drivers, and the CUDA build is
  about 2.5 GB. Bundling one would make the installer huge for everyone and still be the wrong build
  for some computers. Downloading at install time picks the right one, and the core app (the numpy
  models, the Studio, the Start here flow) works without it.
- **Ollama** is a separate program with its own installer, background service and updates. Opening its
  own installer keeps it updatable by Ollama and lets you see its terms.

## Building the installer

GitHub builds and tests it: Actions tab > **build-exe** > Run workflow. The `windows-installer` job
builds it, installs it on the runner with the PATH and PyTorch options (the CPU build, as the runner
has no graphics card), checks the setup, the desktop window, PyTorch, the windowed launcher and the
Studio page, installs it again over the top, uninstalls it, and uploads the installer and its SHA-256.

The **release** workflow also builds it and attaches it to the draft release.

On your own Windows computer (needs Python, with the same minor version you want to bundle, and Inno
Setup 6 from jrsoftware.org):

```
python -m pip install pillow
python scripts\build_installer.py
```

The installer lands in `dist\`. The files that make it are `scripts/build_installer.py` and
`installer/the-ai-college.iss`.

## Not done yet

- **Code signing.** SmartScreen warns until the installer is signed with a code-signing certificate,
  which has to be bought in the project owner's name.
- **Checked against a fixed hash.** The embeddable Python is downloaded over HTTPS from python.org at
  build time; its SHA-256 is written to `BUILDINFO.txt` in the install folder rather than checked
  against a pinned value.
- **Ollama and the CUDA PyTorch build** are not tested on GitHub's runners (no graphics card, and
  Ollama's installer is interactive). They are first tested on a real PC.
