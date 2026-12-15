"""CLI: ui. Starts the local web UI on loopback and prints the URL with its per-start token."""
from __future__ import annotations

import sys

from aistudio import exitcodes as E


def add_ui_command(sub) -> None:
    u = sub.add_parser("ui", help="start the web UI (loopback; team mode with sign-in and HTTPS for a network)")
    u.add_argument("--host", default="127.0.0.1"); u.add_argument("--port", type=int, default=8765)
    u.add_argument("--root", default=".")
    u.add_argument("--accounts", action="store_true",
                   help="team mode: everyone signs in with a local account (aistudio users add)")
    u.add_argument("--tls-cert", help="PEM certificate; serve over HTTPS")
    u.add_argument("--tls-key", help="PEM private key for --tls-cert")
    u.set_defaults(fn=_ui)


def _ui(a) -> int:
    from aistudio.webui import UIError, serve
    try:
        def ready(httpd):
            mode = "team mode, sign-in required" if a.accounts else "localhost only"
            print(f"The Ai College UI on {httpd.scheme}://{a.host}:{httpd.server_address[1]}/  ({mode})", flush=True)
            print("Keep this terminal open; Ctrl+C stops the UI.", flush=True)
        httpd = serve(a.root, a.host, a.port, ready=ready, accounts=a.accounts,
                      tls_cert=a.tls_cert, tls_key=a.tls_key)
        httpd.serve_forever()
        return E.OK
    except UIError as exc:
        print(f"ui: {exc}", file=sys.stderr)
        return E.VALIDATION
    except KeyboardInterrupt:
        return E.OK
