"""The AI Hub: one local page that checks the install, starts the Studio UI, and links to the browser app.

Everything binds to loopback (127.0.0.1). Nothing is sent off the machine. The hub only reads the
repository and its own status; it never changes data, keys or models.
"""
from __future__ import annotations

import html
import os
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from aistudio import exitcodes as E

BROWSER_APP_URL = "https://claude.ai/artifact/PbrdvcmkAwBQ335j1VRrUA"
HUB_PORT = 8770
STUDIO_PORT = 8765
MIN_PYTHON = (3, 10)
DOCS = [
    ("Quickstart", "docs/quickstart.md"),
    ("Specialist guide", "docs/how-to-build-a-good-specialist.md"),
    ("Manual test script", "docs/manual-test-script.md"),
    ("Status", "docs/STATUS.md"),
    ("Limitations", "docs/limitations.md"),
]


def preflight(root: str | Path = ".") -> list[dict]:
    """Return one dict per check: {name, ok, detail}. Reads only; creates nothing."""
    root = Path(root).resolve()
    checks = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    add("Python 3.10 or newer", sys.version_info[:2] >= MIN_PYTHON, f"found {sys.version.split()[0]}")
    try:
        import numpy

        add("numpy installed", True, f"version {numpy.__version__}")
    except ImportError:
        add("numpy installed", False, "missing: run `python3 -m pip install numpy`, or ./install.sh")
    add("repository files present", (root / "aistudio" / "cli.py").exists(), str(root))
    state = root / ".aistudio"
    writable = (state.exists() and os.access(state, os.W_OK)) or (not state.exists() and os.access(root, os.W_OK))
    add("state folder writable", writable, str(state))
    docs_ok = all((root / path).exists() for _, path in DOCS)
    add("docs present", docs_ok, "docs/ folder" if docs_ok else "some docs are missing")
    return checks


def _esc(value) -> str:
    return html.escape(str(value), quote=True)


def hub_page(checks: list[dict], studio_url: str, root: str | Path = ".") -> str:
    """Build the hub page. Every value from the machine or the repo is escaped."""
    root = Path(root)
    all_ok = all(c["ok"] for c in checks)
    rows = "".join(
        f"<tr><td>{'OK' if c['ok'] else 'FIX'}</td><td>{_esc(c['name'])}</td><td>{_esc(c['detail'])}</td></tr>"
        for c in checks
    )
    docs = "".join(
        f"<li>{_esc(label)}: <code>{_esc(str(root / path))}</code></li>" for label, path in DOCS
    )
    status = "Everything is ready." if all_ok else "Something needs fixing (see the table)."
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src 'none'; base-uri 'none'; form-action 'none'">
<title>The Ai College: Hub</title>
<style>
body{{font:15px/1.5 system-ui,sans-serif;max-width:860px;margin:32px auto;padding:0 16px;color:#171b26}}
h1{{margin:0 0 4px}} .card{{border:1px solid #dde2ee;border-radius:12px;padding:16px;margin:14px 0}}
a.btn{{display:inline-block;background:#3557e6;color:#fff;padding:9px 14px;border-radius:8px;text-decoration:none;margin:4px 6px 4px 0}}
table{{width:100%;border-collapse:collapse;font-size:14px}} td{{padding:6px;border-bottom:1px solid #eee;vertical-align:top}}
code{{font-size:13px;word-break:break-all}} .mut{{color:#5b6478;font-size:13px}}
</style></head>
<body>
<h1>The Ai College</h1>
<p class="mut">Local hub. Everything here runs on this computer and listens on localhost only.</p>

<div class="card">
  <h2 style="margin-top:0">Open</h2>
  <a class="btn" href="{_esc(studio_url)}">Studio (Python web UI)</a>
  <a class="btn" href="{_esc(BROWSER_APP_URL)}" target="_blank" rel="noopener noreferrer">Browser app (AI Studio)</a>
  <p class="mut">The browser app is a claude.ai artifact. Only you can open it.</p>
</div>

<div class="card">
  <h2 style="margin-top:0">Setup check</h2>
  <p>{_esc(status)}</p>
  <table>{rows}</table>
</div>

<div class="card">
  <h2 style="margin-top:0">Docs on this machine</h2>
  <ul>{docs}</ul>
</div>
</body></html>"""


def _handler(page: str):
    body = page.encode("utf-8")

    class Hub(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path not in ("/", "/index.html"):
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):  # noqa: N802
            self.send_response(405)
            self.end_headers()

        def log_message(self, *args):  # keep the terminal quiet
            return

    return Hub


def run_hub(root: str | Path = ".", port: int = HUB_PORT, studio_port: int = STUDIO_PORT,
            open_browser: bool = True) -> int:
    from aistudio.webui import serve as serve_studio

    root = Path(root).resolve()
    checks = preflight(root)
    studio_url = f"http://127.0.0.1:{studio_port}/"
    page = hub_page(checks, studio_url, root)
    try:
        studio = serve_studio(root, "127.0.0.1", studio_port)
    except OSError as exc:
        print(f"hub: cannot start the Studio on port {studio_port}: {exc}", file=sys.stderr)
        return E.INTERNAL
    threading.Thread(target=studio.serve_forever, daemon=True).start()
    try:
        hub = ThreadingHTTPServer(("127.0.0.1", port), _handler(page))
    except OSError as exc:
        studio.shutdown()
        print(f"hub: cannot start the hub on port {port}: {exc}", file=sys.stderr)
        return E.INTERNAL
    hub_url = f"http://127.0.0.1:{hub.server_address[1]}/"
    print(f"The Ai College hub: {hub_url}", flush=True)
    print(f"Studio UI: {studio_url}", flush=True)
    print("Keep this terminal open. Ctrl+C stops the hub and the Studio.", flush=True)
    if open_browser:
        try:
            webbrowser.open(hub_url)
        except Exception:  # no browser available: the URL above still works
            pass
    try:
        hub.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        hub.server_close()
        studio.shutdown()
        studio.server_close()
    return E.OK


def add_hub_command(sub) -> None:
    h = sub.add_parser("hub", help="start the AI Hub: setup check, Studio UI, and browser app links")
    h.add_argument("--port", type=int, default=HUB_PORT, help="hub port (localhost only)")
    h.add_argument("--studio-port", type=int, default=STUDIO_PORT, help="Studio UI port (localhost only)")
    h.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    h.add_argument("--check", action="store_true", help="print the setup check and exit (0 ready, 2 fix needed)")
    h.add_argument("--root", default=".")
    h.set_defaults(fn=_hub)


def _hub(a) -> int:
    if a.check:
        checks = preflight(a.root)
        for c in checks:
            print(f"{'OK ' if c['ok'] else 'FIX'} {c['name']}: {c['detail']}")
        return E.OK if all(c["ok"] for c in checks) else E.VALIDATION
    return run_hub(a.root, a.port, a.studio_port, open_browser=not a.no_browser)
