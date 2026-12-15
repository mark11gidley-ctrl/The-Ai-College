"""Start-up for the installed app: what the Start menu and desktop shortcuts run.

The Windows installer's shortcut runs `pythonw.exe -m aistudio.winapp --data "<Documents>\\The Ai College"`.
It makes the data folder (projects, runs, keys and the audit log live there, never in the install
folder), moves into it, and opens the Studio in its own window, or the hub page in the browser when
the desktop window is not available. Any other arguments go to the normal command line.

pythonw has no console, so output goes to .aistudio/app.log in the data folder, and a start-up failure
is shown in a message box that names that log.
"""
from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path
from typing import Any, Callable

from aistudio import exitcodes as E

APP_NAME = "The Ai College"
LOG_NAME = "app.log"


def default_data_dir() -> Path:
    env = os.environ.get("AISTUDIO_HOME")
    return Path(env) if env else Path.home() / "Documents" / APP_NAME


def default_args(args: list[str], load_webview: Callable[[], Any]) -> list[str]:
    """No arguments: the desktop window if available, else the hub. A leading option goes to the hub."""
    if not args:
        return ["desktop"] if load_webview() is not None else ["hub"]
    if args[0].startswith("-"):
        return ["hub", *args]
    return args


def split_data_arg(argv: list[str]) -> tuple[Path | None, list[str]]:
    if len(argv) >= 2 and argv[0] == "--data":
        return Path(argv[1]), argv[2:]
    if argv and argv[0].startswith("--data="):
        return Path(argv[0].split("=", 1)[1]), argv[1:]
    return None, argv


def _attach_log(data: Path):
    """Give pythonw somewhere to print. Returns the open log file, or None when a console exists."""
    if sys.stdout is not None and sys.stderr is not None:
        return None
    state = data / ".aistudio"
    state.mkdir(parents=True, exist_ok=True)
    log = open(state / LOG_NAME, "a", encoding="utf-8", buffering=1)
    sys.stdout = log
    sys.stderr = log
    return log


def _message_box(text: str) -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, text, APP_NAME, 0x10)
    except Exception:  # noqa: BLE001 - nothing more we can show without a console
        pass


def main(argv: list[str] | None = None, *, cli: Callable[[list[str]], int] | None = None,
         load_webview: Callable[[], Any] | None = None,
         alert: Callable[[str], None] = _message_box) -> int:
    data, rest = split_data_arg(list(sys.argv[1:] if argv is None else argv))
    data = (data or default_data_dir()).expanduser()
    try:
        data.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        alert(f"{APP_NAME} cannot create its data folder {data}: {exc}")
        return E.INTERNAL
    log = _attach_log(data)
    os.chdir(data)
    if cli is None:
        from aistudio.cli import main as cli
    if load_webview is None:
        from aistudio.desktop import load_webview
    try:
        return cli(default_args(rest, load_webview))
    except Exception:  # noqa: BLE001 - last resort: record it and tell the person where to look
        traceback.print_exc()
        where = data / ".aistudio" / LOG_NAME if log else "the console"
        alert(f"{APP_NAME} stopped because of an error. The details are in {where}.")
        return E.INTERNAL
    finally:
        if log is not None:
            log.flush()


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
