"""Local web UI on loopback, standard library only.

Pages: overview (runs, presets, skill packs, profiles), run card, audit (with chain verification),
and a prediction form. Safety: loopback binds only; every POST needs the per-start CSRF token and a
same-host Origin; every value is HTML-escaped; pages send a strict Content-Security-Policy; the
prediction action checks the `classify` permission through the same role file as the CLI.
Training, promotion and deletion are not in the UI: they stay in the CLI, where they are reviewed.
"""
from __future__ import annotations

import html
import ipaddress
import json
import re
import secrets
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from aistudio.security.audit import AuditLog
from aistudio.security.rbac import PermissionDenied, current_user, require

RUN_NAME = re.compile(r"^[A-Za-z0-9._-]{1,80}$")
CSP = ("default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; frame-ancestors 'none'; "
       "base-uri 'none'")


class UIError(ValueError):
    pass


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class App:
    def __init__(self, root: str | Path = ".", *, token: str | None = None, user: str | None = None):
        self.root = Path(root)
        self.token = token or secrets.token_urlsafe(24)
        self.user = user or current_user()
        self.roles = self.root / ".aistudio" / "roles.json"
        self.audit = AuditLog(self.root / ".aistudio" / "audit.log")

    # ---- data access (read-only except the audit trail) -----------------
    def runs(self) -> list[str]:
        d = self.root / "runs"
        return sorted(p.name for p in d.iterdir() if (p / "result.json").exists()) if d.exists() else []

    def run_dir(self, name: str) -> Path:
        if not RUN_NAME.match(name) or name not in self.runs():
            raise UIError("unknown run")
        return self.root / "runs" / name

    def overview(self) -> dict[str, Any]:
        from aistudio.profiles import list_profiles
        from aistudio.skills import list_skills
        from aistudio.presets import list_presets
        return {"runs": self.runs(), "presets": [p.name for p in list_presets(self.root)],
                "skills": list_skills(self.root / "skills"), "profiles": [p.name for p in list_profiles()]}

    # ---- rendering --------------------------------------------------------
    @staticmethod
    def esc(x: Any) -> str:
        return html.escape(str(x), quote=True)

    def page(self, title: str, body: str) -> str:
        return (f"<!doctype html><html><head><meta charset='utf-8'><title>{self.esc(title)} - The Ai College</title>"
                "<style>body{font-family:system-ui,sans-serif;max-width:900px;margin:2em auto;padding:0 1em}"
                "table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:4px 8px;text-align:left}"
                "nav a{margin-right:1em}</style></head><body>"
                "<nav><a href='/'>Overview</a><a href='/audit'>Audit</a><a href='/predict'>Predict</a></nav>"
                f"<h1>{self.esc(title)}</h1>{body}</body></html>")

    def overview_html(self) -> str:
        o = self.overview()
        items = lambda xs: "".join(f"<li>{self.esc(x)}</li>" for x in xs) or "<li>none</li>"
        runs = "".join(f"<li><a href='/runs/{self.esc(r)}'>{self.esc(r)}</a></li>" for r in o["runs"]) or "<li>none</li>"
        return self.page("Overview", f"<h2>Runs</h2><ul>{runs}</ul><h2>Presets</h2><ul>{items(o['presets'])}</ul>"
                         f"<h2>Skill packs</h2><p>installed: {self.esc(o['skills']['installed'])}; built-in: "
                         f"{self.esc(o['skills']['builtin'])}</p><h2>Profiles</h2><ul>{items(o['profiles'])}</ul>")

    def run_html(self, name: str) -> str:
        from aistudio.train_tools import curves
        d = self.run_dir(name)
        result = json.loads((d / "result.json").read_text(encoding="utf-8"))
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))["config"]["train"]
        cv = curves(str(d))
        rows = "".join(f"<tr><th>{self.esc(k)}</th><td>{self.esc(v)}</td></tr>" for k, v in
                       [("status", result["status"]), ("steps", result["steps"]), ("labels", ", ".join(result["labels"])),
                        ("best val loss", result["best_val_loss"]), ("best epoch", cv["best_epoch_by_val_loss"]),
                        ("ngram_max", cfg.get("ngram_max")), ("n_features", cfg.get("n_features")),
                        ("optimizer", cfg.get("optimizer", "adamw")), ("restore_best", cfg.get("restore_best", False))])
        return self.page(f"Run {name}", f"<table>{rows}</table>")

    def audit_html(self) -> str:
        ok, bad = self.audit.verify()
        entries = self.audit._entries()[-50:]
        body = "".join("<tr>" + "".join(f"<td>{self.esc(e.get(k, ''))}</td>" for k in ("ts", "actor", "action", "target")) + "</tr>"
                       for e in entries)
        status = "chain verified" if ok else f"chain BROKEN at line {bad}"
        return self.page("Audit", f"<p>{self.esc(status)}</p><table><tr><th>time</th><th>actor</th><th>action</th>"
                         f"<th>target</th></tr>{body}</table>")

    def predict_form(self, token: str, result: str = "") -> str:
        opts = "".join(f"<option>{self.esc(r)}</option>" for r in self.runs())
        return self.page("Predict", f"<form method='post' action='/predict'><input type='hidden' name='csrf' value='{self.esc(token)}'>"
                         f"<p>Run: <select name='run'>{opts}</select></p>"
                         "<p><textarea name='text' rows='4' cols='70'></textarea></p><button>Predict</button></form>"
                         f"<div>{result}</div>")

    def predict(self, run: str, text: str) -> str:
        from aistudio.inference import predict_texts
        try:
            require("classify", user=self.user, roles_file=self.roles, audit=self.audit, target=f"ui:predict:{run}")
        except PermissionDenied as exc:
            raise UIError(str(exc)) from exc
        if not text.strip() or len(text) > 5000:
            raise UIError("enter between 1 and 5000 characters")
        out = predict_texts(self.run_dir(run), [text])[0]
        self.audit.append(self.user, "classify", f"ui:{run}", {"chars": len(text)})
        return f"<p>label: <b>{self.esc(out['label'])}</b> (probability {self.esc(out.get('probability', ''))})</p>"


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        server_version = "AIStudioUI"

        def _send(self, code: int, body: str) -> None:
            data = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Content-Security-Policy", CSP)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _same_origin(self) -> bool:
            origin = self.headers.get("Origin")
            if origin is None:
                return True
            host = self.headers.get("Host", "")
            return urllib.parse.urlparse(origin).netloc == host

        def do_GET(self):
            path = urllib.parse.urlparse(self.path).path
            try:
                if path == "/":
                    return self._send(200, app.overview_html())
                if path == "/audit":
                    return self._send(200, app.audit_html())
                if path == "/predict":
                    return self._send(200, app.predict_form(app.token))
                if path.startswith("/runs/"):
                    return self._send(200, app.run_html(path[len("/runs/"):]))
                return self._send(404, app.page("Not found", "<p>No such page.</p>"))
            except (UIError, FileNotFoundError, KeyError, ValueError) as exc:
                return self._send(400, app.page("Error", f"<p>{app.esc(exc)}</p>"))

        def do_POST(self):
            if urllib.parse.urlparse(self.path).path != "/predict":
                return self._send(404, app.page("Not found", "<p>No such action.</p>"))
            if not self._same_origin():
                return self._send(403, app.page("Refused", "<p>Cross-origin request refused.</p>"))
            length = min(int(self.headers.get("Content-Length", 0) or 0), 20000)
            form = urllib.parse.parse_qs(self.rfile.read(length).decode("utf-8", "replace"))
            if not secrets.compare_digest(form.get("csrf", [""])[0], app.token):
                return self._send(403, app.page("Refused", "<p>Missing or wrong form token. Reload the page.</p>"))
            try:
                result = app.predict(form.get("run", [""])[0], form.get("text", [""])[0])
                return self._send(200, app.predict_form(app.token, result))
            except UIError as exc:
                return self._send(400, app.predict_form(app.token, f"<p>{app.esc(exc)}</p>"))

        def log_message(self, *args):  # keep the terminal quiet; the audit trail is the record
            pass

    return Handler


def serve(root: str | Path, host: str = "127.0.0.1", port: int = 8765, *, token: str | None = None,
          ready=None) -> ThreadingHTTPServer:
    if not _is_loopback(host):
        raise UIError(f"{host} is not a loopback address; the UI only listens on localhost")
    app = App(root, token=token)
    httpd = ThreadingHTTPServer((host, port), make_handler(app))
    httpd.app = app
    if ready:
        ready(httpd)
    return httpd
