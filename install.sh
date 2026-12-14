#!/usr/bin/env bash
# Installer for The Ai College (Linux and macOS). Run from the repository folder: ./install.sh
# It checks Python and the required packages (numpy, pyyaml, cryptography, pillow), creates the local state folder, makes ./ai-hub runnable, and can add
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

MISSING=()
for pair in "numpy:numpy" "yaml:pyyaml" "cryptography:cryptography" "PIL:pillow"; do
  mod="${pair%%:*}"; pipname="${pair##*:}"
  if "$PY" -c "import $mod" >/dev/null 2>&1; then
    say "$pipname OK"
  else
    MISSING+=("$pipname")
  fi
done
if [ "${#MISSING[@]}" -gt 0 ]; then
  say "Missing packages The Ai College needs: ${MISSING[*]}"
  if ask "Install them now with '$PY -m pip install --user ${MISSING[*]}'?"; then
    "$PY" -m pip install --user "${MISSING[@]}"
  else
    say "Skipped. Install them later with: $PY -m pip install --user ${MISSING[*]}"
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
