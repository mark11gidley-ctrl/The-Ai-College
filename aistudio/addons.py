"""Optional add-ons for an installed copy: `aistudio setup torch` and `aistudio setup status`.

`setup torch` installs PyTorch into the Python that runs the app, choosing the build that fits this
computer: a CUDA build when an NVIDIA driver is found (the newest build the driver supports), the CPU
build otherwise, and the normal PyPI build on macOS. It runs pip against PyTorch's own package index
(download.pytorch.org), shows the exact command first and asks before it downloads anything, unless
--yes is given. The Windows installer runs it with --yes when you tick its PyTorch box, and its Start
menu has an "Add PyTorch" entry that runs it again later.

`setup status` only reads: where the app's Python is, whether PyTorch, the desktop window and Ollama
are available.
"""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable

from aistudio import exitcodes as E

TORCH_INDEX = "https://download.pytorch.org/whl/"
# (CUDA major, minor, index name), newest first. A build needs a driver that supports its CUDA version.
CUDA_BUILDS = [(13, 2, "cu132"), (13, 0, "cu130"), (12, 8, "cu128"), (12, 6, "cu126")]
_CUDA_RE = re.compile(r"CUDA Version:\s*(\d+)\.(\d+)")
_PROBE = ("import json, torch; print(json.dumps({'version': torch.__version__, "
          "'cuda': bool(torch.cuda.is_available()), 'cuda_build': torch.version.cuda}))")


def _run_text(cmd: list[str]) -> str | None:
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return res.stdout if res.returncode == 0 else None


def driver_cuda_version(run: Callable[[list[str]], str | None] = _run_text,
                        which: Callable[[str], str | None] = shutil.which) -> tuple[int, int] | None:
    """The highest CUDA version the NVIDIA driver supports, from the header of `nvidia-smi`, or None."""
    if which("nvidia-smi") is None:
        return None
    m = _CUDA_RE.search(run(["nvidia-smi"]) or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


def torch_plan(cuda: tuple[int, int] | None, system: str | None = None,
               cpu_only: bool = False) -> list[tuple[str, list[str]]]:
    """The builds to try, best first, as (label, extra pip arguments)."""
    system = system or platform.system()
    if system == "Darwin":
        return [("macOS (PyPI)", [])]
    cpu = ("CPU", ["--index-url", TORCH_INDEX + "cpu"])
    if cpu_only or cuda is None:
        return [cpu]
    plan = [(f"CUDA {major}.{minor} ({name})", ["--index-url", TORCH_INDEX + name])
            for major, minor, name in CUDA_BUILDS if (major, minor) <= cuda]
    return plan + [cpu]


def torch_status(run: Callable[[list[str]], str | None] = _run_text) -> dict | None:
    """PyTorch in the app's own Python, checked in a separate process so a broken install cannot crash us."""
    out = run([sys.executable, "-c", _PROBE])
    if not out:
        return None
    try:
        return json.loads(out.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return None


def _pip(args: list[str]) -> int:
    return subprocess.run([sys.executable, "-m", "pip", *args]).returncode


def install_torch(*, yes: bool = False, cpu_only: bool = False, force: bool = False,
                  say: Callable[[str], None] = print, ask: Callable[[str], str] = input,
                  pip: Callable[[list[str]], int] = _pip,
                  status: Callable[[], dict | None] = torch_status,
                  cuda: Callable[[], tuple[int, int] | None] = driver_cuda_version,
                  system: str | None = None) -> int:
    current = status()
    if current and not force:
        gpu = "uses the graphics card" if current.get("cuda") else "runs on the CPU"
        say(f"PyTorch {current.get('version')} is already installed and {gpu}. "
            "Use --force to install it again.")
        return E.OK
    driver = None if cpu_only else cuda()
    plan = torch_plan(driver, system, cpu_only)
    if driver:
        say(f"Found an NVIDIA driver that supports CUDA {driver[0]}.{driver[1]}.")
    elif not cpu_only and (system or platform.system()) != "Darwin":
        say("No NVIDIA graphics card was found, so the CPU build of PyTorch will be installed.")
    first_label, first_args = plan[0]
    command = [sys.executable, "-m", "pip", "install", "--upgrade", "torch", *first_args]
    say(f"This downloads PyTorch ({first_label} build) from PyTorch's package site with pip:")
    say("  " + " ".join(command))
    if first_label.startswith("CUDA"):
        say("The graphics card build is large (about 2.5 GB to download).")
    if not yes:
        try:
            reply = ask("Install it now? [y/N] ")
        except EOFError:
            reply = ""
        if reply.strip().lower() not in {"y", "yes"}:
            say("Nothing was installed.")
            return E.USER_ERROR
    for label, extra in plan:
        say(f"Installing PyTorch, {label} build ...")
        if pip(["install", "--upgrade", "torch", *extra]) == 0:
            after = status()
            if after:
                gpu = "and can use the graphics card" if after.get("cuda") else "and runs on the CPU"
                say(f"PyTorch {after.get('version')} is installed {gpu}.")
                return E.OK
            say("pip finished, but PyTorch does not import. Trying the next build.")
        elif label != plan[-1][0]:
            say(f"The {label} build did not install. Trying the next one.")
    say("PyTorch could not be installed. Check the internet connection and free disk space, then run "
        "`aistudio setup torch` again (the Start menu entry \"Add PyTorch\" does the same).")
    return E.INTERNAL


def ollama_path(which: Callable[[str], str | None] = shutil.which) -> str | None:
    found = which("ollama")
    if found:
        return found
    if sys.platform == "win32":
        for base in (os.environ.get("LOCALAPPDATA"), os.environ.get("ProgramFiles")):
            if base:
                for sub in (("Programs", "Ollama"), ("Ollama",)):
                    candidate = Path(base, *sub, "ollama.exe")
                    if candidate.exists():
                        return str(candidate)
    return None


def status_lines(torch_info: dict | None, webview_ok: bool, ollama: str | None) -> list[str]:
    lines = [f"Python: {sys.executable} ({platform.python_version()})"]
    if torch_info:
        gpu = "uses the graphics card" if torch_info.get("cuda") else "CPU only"
        lines.append(f"PyTorch: {torch_info.get('version')} ({gpu})")
    else:
        lines.append("PyTorch: not installed (add it with `aistudio setup torch`)")
    lines.append("Desktop window: " + ("available" if webview_ok else "not available, the browser is used"))
    lines.append("Ollama: " + (ollama if ollama else "not found (needed for chat specialists, see ollama.com)"))
    return lines


def add_setup_commands(sub) -> None:
    s = sub.add_parser("setup", help="optional add-ons: install PyTorch, or show what is installed")
    ss = s.add_subparsers(dest="action", required=True)
    t = ss.add_parser("torch", help="install PyTorch into the app's own Python (asks first)")
    t.add_argument("--yes", action="store_true", help="do not ask before downloading")
    t.add_argument("--cpu", action="store_true", help="install the CPU build even when a graphics card is found")
    t.add_argument("--force", action="store_true", help="install again even when PyTorch is already there")
    t.add_argument("--pause-on-error", action="store_true",
                   help="wait for Enter after a failure, so a window opened by the installer stays readable")
    t.set_defaults(fn=_cmd_torch)
    st = ss.add_parser("status", help="show the app's Python, PyTorch, desktop window and Ollama")
    st.set_defaults(fn=_cmd_status)


def _cmd_torch(a) -> int:
    rc = install_torch(yes=a.yes, cpu_only=a.cpu, force=a.force)
    if rc != E.OK and a.pause_on_error:
        try:
            input("Press Enter to close this window.")
        except EOFError:
            pass
    return rc


def _cmd_status(a) -> int:
    from aistudio.desktop import load_webview
    for line in status_lines(torch_status(), load_webview() is not None, ollama_path()):
        print(line)
    return E.OK
