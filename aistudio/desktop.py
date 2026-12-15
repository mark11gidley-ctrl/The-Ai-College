"""The Studio in its own desktop window.

`aistudio desktop` starts the Studio on loopback and opens it in a native window through pywebview
(the optional `desktop` extra). Closing the window stops the Studio. Without pywebview it opens the
Studio in the default browser instead and keeps running until Ctrl+C, so the command always works.

On Windows pywebview uses the Edge WebView2 runtime that ships with Windows 10 and 11; on macOS it uses
the system WebKit; on Linux it needs GTK or Qt bindings.
"""
from __future__ import annotations

import importlib
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Any, Callable

from aistudio import exitcodes as E

TITLE = "The Ai College"
START_PAGE = "start"


def load_webview() -> Any | None:
    try:
        return importlib.import_module("webview")
    except Exception:  # noqa: BLE001 - missing extra, or a broken GUI toolkit: fall back to the browser
        return None


def run_desktop(root: str | Path = ".", port: int = 0, *, webview: Any | None = None,
                use_window: bool = True, open_browser: Callable[[str], Any] = webbrowser.open,
                wait: Callable[[], None] | None = None, say: Callable[[str], None] = print) -> int:
    """Start the Studio and show it. Returns when the window closes (or on Ctrl+C in browser mode)."""
    from aistudio.webui import UIError, serve

    try:
        httpd = serve(root, "127.0.0.1", port)
    except (OSError, UIError) as exc:
        say(f"desktop: cannot start the Studio: {exc}")
        return E.INTERNAL
    url = f"http://127.0.0.1:{httpd.server_address[1]}/{START_PAGE}"
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    wv = (webview if webview is not None else load_webview()) if use_window else None
    try:
        if wv is not None:
            say(f"{TITLE} is open in its own window. Closing the window stops it.")
            wv.create_window(TITLE, url, width=1280, height=860, min_size=(900, 600))
            wv.start()
        else:
            if use_window:
                say("pywebview is not installed, so the Studio opens in your browser instead. "
                    "Install it with: python -m pip install pywebview")
            say(f"{TITLE}: {url}  (this computer only). Ctrl+C stops it.")
            try:
                open_browser(url)
            except Exception:  # noqa: BLE001 - no browser available: the printed URL still works
                pass
            (wait or _wait_forever)()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.shutdown()
        httpd.server_close()
    return E.OK


def _wait_forever() -> None:
    threading.Event().wait()


def add_desktop_command(sub) -> None:
    d = sub.add_parser("desktop", help="open the Studio in its own window (falls back to the browser)")
    d.add_argument("--root", default=".")
    d.add_argument("--port", type=int, default=0, help="Studio port on localhost (default: any free port)")
    d.add_argument("--browser", action="store_true", help="use the default browser instead of a window")
    d.add_argument("--check", action="store_true", help="say whether a desktop window is available, then exit")
    d.set_defaults(fn=_desktop)


def _desktop(a) -> int:
    if a.check:
        wv = load_webview()
        if wv is None:
            print("desktop window: not available (pywebview is not installed); the browser is used instead")
        else:
            print(f"desktop window: available (pywebview {getattr(wv, '__version__', '')})".rstrip())
        return E.OK
    return run_desktop(a.root, a.port, use_window=not a.browser)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(run_desktop())
