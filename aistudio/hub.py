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
# (import name, pip name): what the app needs at start-up
REQUIRED_PACKAGES = [("numpy", "numpy"), ("yaml", "pyyaml"), ("cryptography", "cryptography"), ("PIL", "pillow")]
DOCS = [
    ("Getting started", "docs/getting-started.md"),
    ("Windows installer", "docs/windows-installer.md"),
    ("PyTorch models", "docs/pytorch-models.md"),
    ("Quickstart", "docs/quickstart.md"),
    ("Specialist guide", "docs/how-to-build-a-good-specialist.md"),
    ("Chat specialists", "docs/chat-specialists.md"), ("Team mode", "docs/team-mode.md"), ("Sharing", "docs/sharing.md"), ("The College", "docs/college.md"), ("Library", "docs/library.md"), ("Teacher-student", "docs/teacher-student.md"), ("Pictures and sound", "docs/media.md"), ("Agents", "docs/agents.md"), ("Run anywhere", "docs/run-anywhere.md"), ("Teams", "docs/teams.md"), ("On-site server", "docs/onsite.md"), ("Public API", "docs/public-api.md"), ("Router", "docs/router.md"), ("Scorecard", "docs/scorecard.md"),
    ("Manual test script", "docs/manual-test-script.md"),
    ("Status", "docs/STATUS.md"),
    ("Limitations", "docs/limitations.md"),
]


def _installed_package() -> bool:
    """True when the aistudio code runs from site-packages rather than from a source checkout."""
    return "site-packages" in Path(__file__).resolve().parts


def preflight(root: str | Path = ".") -> list[dict]:
    """Return one dict per check: {name, ok, detail}. Reads only; creates nothing."""
    root = Path(root).resolve()
    checks = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    add("Python 3.10 or newer", sys.version_info[:2] >= MIN_PYTHON, f"found {sys.version.split()[0]}")
    import importlib
    for module, pip_name in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(module)
            add(f"{pip_name} installed", True, f"version {getattr(mod, '__version__', 'ok')}")
        except ImportError:
            add(f"{pip_name} installed", False, f"missing: run `python3 -m pip install {pip_name}`, or ./install.sh")
    frozen = bool(getattr(sys, "frozen", False))  # packaged app: the code is inside the executable
    installed = frozen or _installed_package()  # Windows installer, or a plain (non-editable) pip install
    add("repository files present", installed or (root / "aistudio" / "cli.py").exists(),
        "bundled in the app" if installed else str(root))
    state = root / ".aistudio"
    writable = (state.exists() and os.access(state, os.W_OK)) or (not state.exists() and os.access(root, os.W_OK))
    add("state folder writable", writable, str(state))
    docs_ok = installed or all((root / path).exists() for _, path in DOCS)
    add("docs present", docs_ok, "docs are on GitHub (not bundled)" if installed else
        ("docs/ folder" if docs_ok else "some docs are missing"))
    return checks


def _esc(value) -> str:
    return html.escape(str(value), quote=True)


_CSS = """<style>
:root{--bg:#0c0f17;--panel:#151a26;--panel2:#1c2333;--line:#2a3350;--tx:#e9edf7;--mut:#9aa4bd;--a:#7c9cff;--b:#a78bfa;--ok:#4ade80;--bad:#f87171}
@media(prefers-color-scheme:light){:root{--bg:#f4f6fb;--panel:#fff;--panel2:#eef1f8;--line:#dde2ee;--tx:#171b26;--mut:#5b6478;--a:#3557e6;--b:#7c3aed;--ok:#15803d;--bad:#c2410c}}
*{box-sizing:border-box}
body{margin:0;min-height:100vh;background:radial-gradient(1200px 600px at 10% -10%,rgba(124,156,255,.18),transparent),radial-gradient(900px 500px at 110% 0%,rgba(167,139,250,.16),transparent),var(--bg);color:var(--tx);font:15px/1.55 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:980px;margin:0 auto;padding:36px 18px 60px}
.hero{background:linear-gradient(135deg,var(--a),var(--b));color:#fff;border-radius:18px;padding:26px 26px 22px;box-shadow:0 18px 50px -20px rgba(124,156,255,.6)}
.hero h1{margin:0;font-size:30px;letter-spacing:-.02em}
.hero p{margin:6px 0 0;opacity:.92}
.pill{display:inline-block;padding:3px 11px;border-radius:99px;font-size:12px;font-weight:600;background:rgba(255,255,255,.18);margin-top:12px}
.ok-pill{background:rgba(74,222,128,.18);color:var(--ok)} .bad-pill{background:rgba(248,113,113,.18);color:var(--bad)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px;margin-top:18px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:18px}
.card h2{margin:0 0 8px;font-size:17px}
.card p{margin:6px 0}
.mut{color:var(--mut);font-size:13px}
.btn{display:inline-flex;align-items:center;gap:6px;background:linear-gradient(135deg,var(--a),var(--b));color:#fff;padding:10px 16px;border-radius:10px;text-decoration:none;font-weight:600;margin:6px 8px 6px 0;box-shadow:0 8px 20px -12px var(--a)}
.btn.ghost{background:var(--panel2);color:var(--tx);border:1px solid var(--line);box-shadow:none}
.btn:hover{filter:brightness(1.08)}
table{width:100%;border-collapse:collapse;font-size:14px}
td{padding:9px 6px;border-bottom:1px solid var(--line);vertical-align:top}
.tag{display:inline-block;min-width:38px;text-align:center;border-radius:6px;padding:2px 6px;font-size:12px;font-weight:700}
.tag.ok{background:rgba(74,222,128,.16);color:var(--ok)} .tag.fix{background:rgba(248,113,113,.16);color:var(--bad)}
code{font-size:12.5px;word-break:break-all;color:var(--mut)}
ul{padding-left:18px;margin:6px 0}
.feat{display:flex;gap:10px;align-items:flex-start}
.feat b{display:block}
.dot{width:10px;height:10px;border-radius:50%;background:var(--a);margin-top:6px;flex:0 0 10px}
.foot{margin-top:22px;text-align:center}
@media(prefers-reduced-motion:reduce){*{transition:none!important;animation:none!important}}
</style>"""


def hub_page(checks: list[dict], studio_url: str, root: str | Path = ".") -> str:
    """Build the hub page. Every value from the machine or the repo is escaped."""
    root = Path(root)
    all_ok = all(c["ok"] for c in checks)
    rows = "".join(
        f"<tr><td><span class='tag {'ok' if c['ok'] else 'fix'}'>{'OK' if c['ok'] else 'FIX'}</span></td><td>{_esc(c['name'])}</td><td class='mut'>{_esc(c['detail'])}</td></tr>"
        for c in checks
    )
    docs = "".join(
        f"<li>{_esc(label)}: <code>{_esc(str(root / path))}</code></li>" for label, path in DOCS
    )
    status = "Everything is ready." if all_ok else "Something needs fixing (see the table)."
    status_cls = "ok-pill" if all_ok else "bad-pill"
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src 'none'; base-uri 'none'; form-action 'none'">
<title>The Ai College: Hub</title>
{_CSS}</head>
<body><main>
<div class="hero">
  <h1>The Ai College</h1>
  <p>Your local AI studio: build specialists, train them, test them, and keep every run on this machine.</p>
  <span class="pill {status_cls}">{status}</span>
</div>

<div class="grid">
  <div class="card">
    <h2>Open</h2>
    <a class="btn" href="{_esc(studio_url)}">Studio (web UI)</a>
    <a class="btn ghost" href="{_esc(BROWSER_APP_URL)}" target="_blank" rel="noopener noreferrer">Browser app</a>
    <p class="mut">The Studio runs on localhost only. The browser app is a claude.ai artifact; only you can open it.</p>
  </div>
  <div class="card">
    <h2>What you can do</h2>
    <div class="feat"><span class="dot"></span><div><b>Train</b><span class="mut">Naive Bayes and logistic regression, compared by cross-validation</span></div></div>
    <div class="feat"><span class="dot"></span><div><b>Improve</b><span class="mut">Augmentation, active learning, self-training, curation</span></div></div>
    <div class="feat"><span class="dot"></span><div><b>Test</b><span class="mut">Regression suites, safety probes, fairness checks, model cards</span></div></div>
    <div class="feat"><span class="dot"></span><div><b>Protect</b><span class="mut">Local accounts, encrypted keys and backups, audit log</span></div></div>
  </div>
</div>

<div class="card" style="margin-top:14px">
  <h2>Setup check</h2>
  <table>{rows}</table>
</div>

<div class="card" style="margin-top:14px">
  <h2>Docs on this machine</h2>
  <ul>{docs}</ul>
</div>
<p class="mut foot">Everything here runs on this computer and listens on localhost only.</p>
</main></body></html>"""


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
