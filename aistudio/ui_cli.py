"""CLI: ui. Starts the local web UI on loopback and prints the URL with its per-start token."""
from __future__ import annotations

import sys

from aistudio import exitcodes as E


def add_ui_command(sub) -> None:
    u = sub.add_parser("ui", help="start the local web UI (loopback only)")
    u.add_argument("--host", default="127.0.0.1"); u.add_argument("--port", type=int, default=8765)
    u.add_argument("--root", default=".")
    u.set_defaults(fn=_ui)


def _ui(a) -> int:
    from aistudio.webui import UIError, serve
    try:
        def ready(httpd):
            print(f"The Ai College UI on http://{a.host}:{httpd.server_address[1]}/  (localhost only)", flush=True)
            print("Keep this terminal open; Ctrl+C stops the UI.", flush=True)
        httpd = serve(a.root, a.host, a.port, ready=ready)
        httpd.serve_forever()
        return E.OK
    except UIError as exc:
        print(f"ui: {exc}", file=sys.stderr)
        return E.VALIDATION
    except KeyboardInterrupt:
        return E.OK
