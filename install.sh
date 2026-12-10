#!/usr/bin/env bash
# Installer for The Ai College (Linux and macOS). Run from the repository folder: ./install.sh
# It checks Python and numpy, creates the local state folder, makes ./ai-hub runnable, and can add
# ai-hub to ~/.local/bin. It never sends data anywhere. Packages are installed only after you say yes.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"

say() { printf '%s\n' "$*"; }
ask() { local reply; read -r -p "$1 [y/N] " reply </dev/tty 2>/dev/null || reply="n"; [[ "$reply" =~ ^[Yy]$ ]]; }

if ! command -v "$PY" >/dev/null 2>&1; then
  say "Python 3.10 or newer is required, but '$PY' was not found."
  say "Install it from https://www.python.org/downloads/ and run this script again."
  exit 1
fi

if ! "$PY" -c 'import sys; sys.exit(0 if sys.version_info[:2] >= (3, 10) else 1)'; then
  say "Python 3.10 or newer is required. Found: $("$PY" --version 2>&1)."
  exit 1
fi
say "Python OK: $("$PY" --version 2>&1)"

if "$PY" -c 'import numpy' >/dev/null 2>&1; then
  say "numpy OK: $("$PY" -c 'import numpy; print(numpy.__version__)')"
else
  say "numpy is not installed. The Ai College needs it."
  if ask "Install numpy now with '$PY -m pip install numpy'?"; then
    "$PY" -m pip install --user numpy
  else
    say "Skipped. Install it later with: $PY -m pip install numpy"
  fi
fi

mkdir -p .aistudio
chmod +x ai-hub
say "State folder ready: $(pwd)/.aistudio (keys, audit log and runs stay here)"

if ask "Add ai-hub to ~/.local/bin so you can run it from anywhere?"; then
  mkdir -p "$HOME/.local/bin"
  ln -sf "$(pwd)/ai-hub" "$HOME/.local/bin/ai-hub"
  say "Linked: $HOME/.local/bin/ai-hub"
  case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) say "Add ~/.local/bin to your PATH to use it from anywhere." ;; esac
fi

say ""
say "Checking the setup:"
if ./ai-hub --check; then
  say ""
  say "Ready. Start the hub with:  ./ai-hub"
else
  say ""
  say "Some checks failed (marked FIX above). Fix them, then run ./ai-hub --check again."
  exit 2
fi
