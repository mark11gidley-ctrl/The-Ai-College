"""Capture the environment a run executed in, so results can be reproduced."""
from __future__ import annotations

import importlib
import platform
import sys
from typing import Any


def _version(name: str) -> str | None:
    try:
        mod = importlib.import_module(name)
    except ImportError:
        return None
    return getattr(mod, "__version__", "unknown")


def capture() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "numpy": _version("numpy"),
        "pyyaml": _version("yaml"),
        "torch": _version("torch"),
        "cuda": None,
        "gpu": None,
    }
    try:
        import torch  # type: ignore

        info["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # torch is optional
        pass
    try:
        import aistudio

        info["aistudio"] = getattr(aistudio, "__version__", "0.1.0")
    except Exception:
        pass
    return info


def git_commit(cwd: str | None = None) -> str | None:
    """Commit of the code that is running, or None when this is not a git checkout."""
    import subprocess
    from pathlib import Path

    here = Path(cwd or Path(__file__).resolve().parents[1])
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True,
                             text=True, timeout=10, check=True)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None
