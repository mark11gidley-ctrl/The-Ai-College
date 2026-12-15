"""Local web UI on loopback, standard library only.

Pages: dashboard, runs (with loss/accuracy charts), train, data inspector, predict, explain, compare,
toolkit, audit. No scripts: every page is server-rendered and charts are inline SVG.
Safety: loopback binds only unless team mode and HTTPS are on (below); every POST needs the per-start CSRF token and a same-host Origin; every
value is HTML-escaped; pages send a strict Content-Security-Policy. Actions check the same role file as
the CLI: predict/explain need `classify`, training needs `train`. Data paths must stay inside the project
folder. The guided flow (`/start`, see `aistudio.guided`) can make a project's tested model live, start the
local API and create an API key; those need the `promote` and `configure` roles. Deletion, rollback and key
revocation stay in the CLI, where they are reviewed.

Team mode (`aistudio ui --accounts`): everyone signs in with a local account (`aistudio users add`).
Each request then acts as the signed-in person, with that account's role, and forms carry a CSRF token
derived from that person's session. The session cookie is HttpOnly and SameSite=Strict, and Secure over
HTTPS. Listening beyond this computer needs team mode and a TLS certificate and key.
"""
from __future__ import annotations

import html
import ipaddress
import json
import re
import secrets
import threading
import time
import urllib.parse
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from aistudio.security.audit import AuditLog
from aistudio.security.rbac import PermissionDenied, current_user, require

RUN_NAME = re.compile(r"^[A-Za-z0-9._-]{1,80}$")
CSP = ("default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; frame-ancestors 'none'; "
       "base-uri 'none'; manifest-src 'self'; img-src 'self'")

# Install on a phone or computer as an app (Phase 10). The manifest and icon are public, because a browser
# fetches them without the sign-in cookie; they hold no data. There is no service worker, so nothing from
# the Studio is kept on the device after the page closes.
APP_MANIFEST = {
    "name": "The Ai College", "short_name": "Ai College", "start_url": "/", "scope": "/",
    "display": "standalone", "background_color": "#0c0f17", "theme_color": "#0c0f17",
    "icons": [{"src": "/icon.svg", "sizes": "any", "type": "image/svg+xml", "purpose": "any maskable"}],
}
APP_ICON = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 512 512'>"
            "<rect width='512' height='512' rx='96' fill='#0c0f17'/>"
            "<circle cx='256' cy='256' r='150' fill='none' stroke='#7c9cff' stroke-width='36'/>"
            "<circle cx='256' cy='256' r='58' fill='#a78bfa'/></svg>")
APP_HEAD = ("<link rel='manifest' href='/manifest.webmanifest'><link rel='icon' href='/icon.svg'>"
            "<link rel='apple-touch-icon' href='/icon.svg'><meta name='theme-color' content='#0c0f17'>"
            "<meta name='mobile-web-app-capable' content='yes'>"
            "<meta name='apple-mobile-web-app-title' content='Ai College'>")
PUBLIC_FILES = {"/manifest.webmanifest": "application/manifest+json", "/icon.svg": "image/svg+xml"}


class UIError(ValueError):
    pass


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


SESSION_COOKIE = "aic_session"


class App:
    def __init__(self, root: str | Path = ".", *, token: str | None = None, user: str | None = None,
                 accounts: str | Path | None = None):
        self.root = Path(root)
        self._token = token or secrets.token_urlsafe(24)
        self._owner = user or current_user()
        self._local = threading.local()
        self.accounts = Path(accounts) if accounts else None  # set: team mode, everyone signs in
        self.secure_cookie = False
        self.roles = self.root / ".aistudio" / "roles.json"
        self.audit = AuditLog(self.root / ".aistudio" / "audit.log")
        self.jobs: dict[str, dict] = {}
        self.lock = threading.Lock()

    # In team mode each request runs as the signed-in person, with a CSRF token from their session.
    # Requests run on their own threads, so both live in thread-local storage.
    @property
    def user(self) -> str:
        return getattr(self._local, "user", None) or self._owner

    @property
    def token(self) -> str:
        return getattr(self._local, "token", None) or self._token

    @property
    def login_token(self) -> str:
        """The per-start token, used only on the sign-in form before anyone has a session."""
        return self._token

    @contextmanager
    def acting(self, user: str, token: str):
        self._local.user, self._local.token = user, token
        try:
            yield
        finally:
            self._local.user = self._local.token = None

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

    NAV = [("/start", "Start here"), ("/", "Dashboard"), ("/runs", "Runs"), ("/train", "Train"), ("/data", "Data"),
           ("/sweep", "Sweep"), ("/label", "Label"), ("/calibration", "Calibration"), ("/drift", "Drift"), ("/predict", "Predict"), ("/explain", "Explain"), ("/compare", "Compare"), ("/chat", "Chat"), ("/learn", "Learn"), ("/library", "Library"), ("/route", "Router"), ("/scorecard", "Scorecard"),
           ("/toolkit", "Toolkit"), ("/audit", "Audit")]

    def page(self, title: str, body: str, active: str = "") -> str:
        nav = "".join(f"<a class='{'on' if href == active else ''}' href='{href}'>{label}</a>" for href, label in self.NAV)
        return ("<!doctype html><html lang='en'><head><meta charset='utf-8'>"
                "<meta name='viewport' content='width=device-width,initial-scale=1'>" + APP_HEAD +
                f"<title>{self.esc(title)} - The Ai College</title><style>{STUDIO_CSS}</style></head><body>"
                f"<aside><div class='brand'><span class='logo'></span>The Ai College</div><nav>{nav}</nav>"
                f"{self._who()}</aside>"
                f"<main><h1>{self.esc(title)}</h1>{body}</main></body></html>")

    def _who(self) -> str:
        if self.accounts is None:
            return f"<p class='mut small'>Local only. Signed in as {self.esc(self.user)}.</p>"
        return (f"<p class='mut small'>Signed in as {self.esc(self.user)}.</p>"
                f"<form method='post' action='/logout'><input type='hidden' name='csrf' value='{self.esc(self.token)}'>"
                "<button class='btn ghost' type='submit'>Sign out</button></form>")

    def login_page(self, msg: str = "") -> str:
        note = f"<div class='note'>{self.esc(msg)}</div>" if msg else ""
        return ("<!doctype html><html lang='en'><head><meta charset='utf-8'>"
                "<meta name='viewport' content='width=device-width,initial-scale=1'>" + APP_HEAD +
                f"<title>Sign in - The Ai College</title><style>{STUDIO_CSS}</style></head><body><main>"
                f"<h1>Sign in</h1>{note}<form class='card form' method='post' action='/login'>"
                f"<input type='hidden' name='csrf' value='{self.esc(self._token)}'>"
                "<label>Name <input name='name' autocomplete='username' required maxlength='80'></label>"
                "<label>Password <input name='password' type='password' autocomplete='current-password' "
                "required maxlength='200'></label><button class='btn' type='submit'>Sign in</button></form>"
                "<p class='mut small'>Ask the person who runs this Studio for an account.</p></main></body></html>")

    def _bars(self, items: list[tuple[str, float]], fmt: str = "{:.1%}", cls: str = "") -> str:
        top = max([v for _, v in items] + [1e-9])
        return "".join(
            f"<div class='bar'><span class='bl'>{self.esc(k)}</span><div class='track'><i class='{cls}' "
            f"style='width:{max(0.0, v) / top * 100:.1f}%'></i></div><span class='bv'>{self.esc(fmt.format(v))}</span></div>"
            for k, v in items)

    def _chart(self, series: dict[str, list[float]], title: str) -> str:
        n = max((len(v) for v in series.values()), default=0)
        if n < 2:
            return "<p class='mut'>Not enough epochs to chart.</p>"
        W, H, P = 560, 190, 30
        allv = [x for v in series.values() for x in v]
        lo, hi = min(allv), max(allv)
        span = (hi - lo) or 1.0
        out = [f"<svg viewBox='0 0 {W} {H}' role='img' aria-label='{self.esc(title)}'>",
               f"<line class='ax' x1='{P}' y1='{H - P}' x2='{W - P}' y2='{H - P}'/>"]
        for i, (name, vals) in enumerate(series.items()):
            pts = " ".join(f"{P + j / (len(vals) - 1) * (W - 2 * P):.1f},{H - P - (v - lo) / span * (H - 2 * P):.1f}"
                           for j, v in enumerate(vals))
            out.append(f"<polyline class='ln l{i}' points='{pts}'/>")
        out.append(f"<text x='{P}' y='14' class='cap'>{self.esc(title)}: {lo:.3f} to {hi:.3f}</text>")
        legend = "".join(f"<span class='lg l{i}'>{self.esc(n_)}</span>" for i, n_ in enumerate(series))
        return "".join(out) + f"</svg><div class='legend'>{legend}</div>"

    def _history(self, name: str) -> list[dict]:
        f = self.run_dir(name) / "history.json"
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else []

    def _result(self, name: str) -> dict:
        return json.loads((self.run_dir(name) / "result.json").read_text(encoding="utf-8"))

    def _best_acc(self, name: str) -> float | None:
        try:
            h = self._history(name)
            return max(x["val_accuracy"] for x in h) if h else None
        except (OSError, KeyError, ValueError, UIError):
            return None

    # ---- dashboard -------------------------------------------------------
    def overview_html(self) -> str:
        o = self.overview()
        ok, _ = self.audit.verify()
        stats = [("Runs", len(o["runs"])), ("Presets", len(o["presets"])),
                 ("Skill packs", o["skills"]["installed"] + o["skills"]["builtin"]),
                 ("Audit chain", "verified" if ok else "BROKEN")]
        cards = "".join(f"<div class='stat'><b>{self.esc(v)}</b><span>{self.esc(k)}</span></div>" for k, v in stats)
        recent = ""
        for r in o["runs"][-6:][::-1]:
            acc = self._best_acc(r)
            recent += (f"<a class='card link' href='/runs/{self.esc(r)}'><b>{self.esc(r)}</b>"
                       f"<span class='mut'>best val accuracy {'n/a' if acc is None else f'{acc:.1%}'}</span></a>")
        recent = recent or "<p class='mut'>No runs yet. Open Train to make your first specialist.</p>"
        quick = ("<a class='btn' href='/start'>Start here</a><a class='btn ghost' href='/train'>Train a specialist</a><a class='btn ghost' href='/data'>Inspect data</a>"
                 "<a class='btn ghost' href='/predict'>Try a model</a><a class='btn ghost' href='/toolkit'>See the toolkit</a>")
        presets = "".join(f"<span class='pill'>{self.esc(p)}</span>" for p in o["presets"]) or "<span class='mut'>none</span>"
        return self.page("Dashboard", f"<div class='stats'>{cards}</div><div class='row'>{quick}</div>"
                         f"<h2>Recent runs</h2><div class='grid'>{recent}</div><h2>Presets</h2><p>{presets}</p>", "/")

    # ---- runs ------------------------------------------------------------
    def runs_html(self) -> str:
        rows = ""
        for r in self.runs()[::-1]:
            res = self._result(r)
            acc = self._best_acc(r)
            rows += (f"<a class='card link' href='/runs/{self.esc(r)}'><b>{self.esc(r)}</b>"
                     f"<span class='pill'>{self.esc(res['status'])}</span>"
                     f"<span class='mut'>{self.esc(len(res['labels']))} labels, {self.esc(res['steps'])} steps, "
                     f"val acc {'n/a' if acc is None else f'{acc:.1%}'}</span></a>")
        return self.page("Runs", f"<div class='grid'>{rows or '<p class=mut>No runs yet.</p>'}</div>", "/runs")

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
        hist = self._history(name)
        loss = self._chart({"train loss": [h["train_loss"] for h in hist], "val loss": [h["val_loss"] for h in hist]}, "loss")
        acc = self._chart({"val accuracy": [h["val_accuracy"] for h in hist]}, "validation accuracy")
        links = (f"<a class='btn ghost' href='/explain?run={self.esc(name)}'>Explain a prediction</a>"
                 f"<a class='btn ghost' href='/predict?run={self.esc(name)}'>Predict</a>")
        return self.page(f"Run {name}", f"<div class='row'>{links}</div><div class='split'><div class='card'><table>{rows}</table></div>"
                         f"<div class='card'>{loss}{acc}</div></div>", "/runs")

    # ---- data inspector ---------------------------------------------------
    def data_files(self) -> list[str]:
        out = []
        for pat in ("*.jsonl", "*.csv", "*/*.jsonl", "*/*.csv"):
            for p in self.root.glob(pat):
                rel = p.relative_to(self.root)
                if rel.parts[0] in ("runs", ".aistudio", "docs", "tests", "aistudio", "dist"):
                    continue
                out.append(rel.as_posix())
        return sorted(set(out))

    def safe_data(self, rel: str) -> Path:
        p = (self.root / rel).resolve()
        if self.root.resolve() not in p.parents or not p.is_file() or p.suffix not in (".jsonl", ".csv"):
            raise UIError("choose a .jsonl or .csv file inside the project folder")
        return p

    def data_html(self, rel: str = "") -> str:
        files = self.data_files()
        opts = "".join(f"<option {'selected' if f == rel else ''}>{self.esc(f)}</option>" for f in files)
        form = (f"<form method='get' action='/data' class='row'><select name='file'>{opts}</select>"
                "<button class='btn'>Inspect</button></form>") if files else "<p class='mut'>No .jsonl or .csv files found in the project folder.</p>"
        body = form
        if rel:
            from aistudio.data import read_records
            from aistudio.data.card import build_card
            recs = read_records(self.safe_data(rel))
            card = build_card(recs, name=rel, source=rel)
            bal = self._bars([(k, v["count"]) for k, v in card["class_balance"].items()], "{:.0f}")
            seen: dict[str, int] = {}
            for r in recs:
                seen[r.text.strip().lower()] = seen.get(r.text.strip().lower(), 0) + 1
            dup = sum(c - 1 for c in seen.values() if c > 1)
            counts = [v["count"] for v in card["class_balance"].values()]
            skew = (max(counts) / max(1, min(counts))) if counts else 0
            warn = []
            if dup:
                warn.append(f"{dup} duplicate text(s)")
            if skew >= 3:
                warn.append(f"class imbalance {skew:.1f}x between largest and smallest class")
            if any(c < 10 for c in counts):
                warn.append("a class has fewer than 10 examples")
            if card["pii_scan"]["records_with_email"] or card["pii_scan"]["records_with_phone_like"]:
                warn.append("possible emails or phone numbers found; review before training")
            w = "".join(f"<li>{self.esc(x)}</li>" for x in warn) or "<li class='ok'>No problems found by these checks.</li>"
            lc = card["length_chars"]
            body += (f"<div class='stats'><div class='stat'><b>{card['records']}</b><span>records</span></div>"
                     f"<div class='stat'><b>{len(counts)}</b><span>classes</span></div>"
                     f"<div class='stat'><b>{dup}</b><span>duplicates</span></div>"
                     f"<div class='stat'><b>{self.esc(card['content_hash'][:10])}</b><span>content hash</span></div></div>"
                     f"<div class='split'><div class='card'><h3>Class balance</h3>{bal}</div>"
                     f"<div class='card'><h3>Checks</h3><ul>{w}</ul><h3>Length (chars)</h3>"
                     f"<p class='mut'>{self.esc(json.dumps(lc))}</p></div></div>")
        return self.page("Data inspector", body, "/data")

    # ---- training ---------------------------------------------------------
    def train_form(self, token: str, msg: str = "") -> str:
        from aistudio.presets import list_presets
        presets = list_presets(self.root)
        po = "".join(f"<option value='{self.esc(p.name)}'>{self.esc(p.name)}: {self.esc(p.title)}</option>" for p in presets)
        do = "".join(f"<option>{self.esc(f)}</option>" for f in self.data_files())
        with self.lock:
            jobs = "".join(
                f"<tr><td>{self.esc(j['run'])}</td><td><span class='pill'>{self.esc(j['status'])}</span></td>"
                f"<td class='mut'>{self.esc(j['detail'])}</td></tr>" for j in list(self.jobs.values())[::-1][:10])
        jt = f"<h2>Jobs this session</h2><div class='card'><table>{jobs}</table></div>" if jobs else ""
        return self.page("Train", f"{msg}<form class='card form' method='post' action='/train'>"
                         f"<input type='hidden' name='csrf' value='{self.esc(token)}'>"
                         f"<label>Preset<select name='preset'>{po}</select></label>"
                         f"<label>Data file<select name='data'>{do}</select></label>"
                         "<label>Run name<input name='run' placeholder='my-first-run' pattern='[A-Za-z0-9._-]{1,80}' required></label>"
                         "<label>Seed<input name='seed' type='number' value='0' min='0' max='99999'></label>"
                         "<button class='btn'>Start training</button>"
                         "<p class='mut small'>Needs the trainer role. Labels in the data must match the preset. "
                         "Everything is recorded in the audit log.</p></form>" + jt, "/train")

    def start_training(self, preset: str, data: str, run: str, seed: str) -> str:
        try:
            require("train", user=self.user, roles_file=self.roles, audit=self.audit, target=f"ui:train:{run}")
        except PermissionDenied as exc:
            raise UIError(str(exc)) from exc
        if not RUN_NAME.match(run or ""):
            raise UIError("run name may use letters, digits, dot, dash and underscore (up to 80)")
        run_dir = self.root / "runs" / run
        if run_dir.exists():
            raise UIError("a run with that name already exists; pick another name")
        data_path = self.safe_data(data)
        try:
            seed_i = int(seed or 0)
        except ValueError as exc:
            raise UIError("seed must be a whole number") from exc
        jid = f"{int(time.time())}-{run}"
        with self.lock:
            if any(j["status"] == "running" for j in self.jobs.values()):
                raise UIError("a training job is already running; wait for it to finish")
            self.jobs[jid] = {"run": run, "status": "running", "detail": f"{preset} on {data}"}
        self.audit.append(self.user, "train", f"ui:{run}", {"preset": preset, "data": data})

        def work():
            from aistudio.presets import train_preset
            try:
                res = train_preset(preset, data_path, run_dir, seed=seed_i, project_root=self.root)
                upd = {"status": res["status"], "detail": f"val loss {res['best_val_loss']:.4f}. {res['note']}".strip()}
            except Exception as exc:  # noqa: BLE001 - shown to the person, not swallowed
                upd = {"status": "failed", "detail": str(exc)[:300]}
            with self.lock:
                self.jobs[jid].update(upd)

        threading.Thread(target=work, daemon=True).start()
        return "<div class='note ok'>Training started. Reload this page to see the result.</div>"


    # ---- sweep launcher ---------------------------------------------------
    MAX_TRIALS = 12

    def sweep_form(self, token: str, msg: str = "") -> str:
        from aistudio.presets import list_presets
        po = "".join(f"<option value='{self.esc(p.name)}'>{self.esc(p.name)}</option>" for p in list_presets(self.root))
        do = "".join(f"<option>{self.esc(f)}</option>" for f in self.data_files())
        done = ""
        for d in sorted((self.root / "runs").glob("sweep-*/sweep.json"))[::-1][:3] if (self.root / "runs").exists() else []:
            rows = json.loads(d.read_text(encoding="utf-8"))
            tr = "".join(f"<tr><td>{self.esc(r['trial'])}</td><td>{self.esc(r['overrides'])}</td>"
                         f"<td>{self.esc(round(r['best_val_loss'], 4) if r['best_val_loss'] is not None else 'n/a')}</td></tr>"
                         for r in rows)
            done += f"<h3>{self.esc(d.parent.name)}</h3><div class='card'><table><tr><th>trial</th><th>settings</th><th>val loss</th></tr>{tr}</table></div>"
        return self.page("Hyperparameter sweep",
                         f"{msg}<p class='mut'>Tries every combination of the values you list, ranks them by validation loss, "
                         f"and saves each trial as its own run. Up to {self.MAX_TRIALS} trials.</p>"
                         f"<form class='card form' method='post' action='/sweep'><input type='hidden' name='csrf' value='{self.esc(token)}'>"
                         f"<label>Preset<select name='preset'>{po}</select></label><label>Data file<select name='data'>{do}</select></label>"
                         "<label>Sweep name<input name='run' placeholder='lr-test' pattern='[A-Za-z0-9._-]{1,60}' required></label>"
                         "<label>Learning rates (comma separated)<input name='lrs' value='0.05, 0.1, 0.3'></label>"
                         "<label>N-gram sizes (1, 2 or 3)<input name='ngrams' value='1, 2'></label>"
                         "<label>Epochs per trial<input name='epochs' type='number' value='8' min='1' max='30'></label>"
                         "<button class='btn'>Start sweep</button></form>" + done, "/sweep")

    def start_sweep(self, preset: str, data: str, run: str, lrs: str, ngrams: str, epochs: str) -> str:
        try:
            require("train", user=self.user, roles_file=self.roles, audit=self.audit, target=f"ui:sweep:{run}")
        except PermissionDenied as exc:
            raise UIError(str(exc)) from exc
        if not RUN_NAME.match(run or "") or len(run) > 60:
            raise UIError("sweep name may use letters, digits, dot, dash and underscore (up to 60)")
        name = f"sweep-{run}"
        root_dir = self.root / "runs" / name
        if root_dir.exists():
            raise UIError("a sweep with that name already exists")
        data_path = self.safe_data(data)
        try:
            lr_vals = [float(x) for x in lrs.split(",") if x.strip()]
            ng_vals = [int(x) for x in ngrams.split(",") if x.strip()]
            ep = int(epochs or 8)
        except ValueError as exc:
            raise UIError("learning rates must be numbers and n-gram sizes whole numbers") from exc
        if not lr_vals or not ng_vals or any(not 0 < v <= 10 for v in lr_vals) or any(n not in (1, 2, 3) for n in ng_vals):
            raise UIError("use learning rates in (0, 10] and n-gram sizes 1, 2 or 3")
        if not 1 <= ep <= 30:
            raise UIError("epochs must be between 1 and 30")
        trials = [{"train.lr": lr, "train.ngram_max": n} for lr in dict.fromkeys(lr_vals) for n in dict.fromkeys(ng_vals)]
        if len(trials) > self.MAX_TRIALS:
            raise UIError(f"{len(trials)} trials is too many; the limit is {self.MAX_TRIALS}")
        jid = f"{int(time.time())}-{name}"
        with self.lock:
            if any(j["status"] == "running" for j in self.jobs.values()):
                raise UIError("a job is already running; wait for it to finish")
            self.jobs[jid] = {"run": name, "status": "running", "detail": f"{len(trials)} trials on {data}"}
        self.audit.append(self.user, "train", f"ui:{name}", {"preset": preset, "trials": len(trials)})

        def work():
            from aistudio.data import read_records, stratified_split
            from aistudio.presets import get_preset, preset_config
            from aistudio.sweep import run_trials
            try:
                get_preset(preset, self.root)
                splits = stratified_split(read_records(data_path), val=0.15, test=0.15, seed=0)
                res = run_trials(trials, splits, root_dir, base=preset_config(preset).to_dict(), epochs=ep, workers=2)
                (root_dir / "sweep.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
                best = res[0]
                upd = {"status": "completed", "detail": f"best {best['trial']} val loss {best['best_val_loss']:.4f}"}
            except Exception as exc:  # noqa: BLE001 - shown to the person
                upd = {"status": "failed", "detail": str(exc)[:300]}
            with self.lock:
                self.jobs[jid].update(upd)

        threading.Thread(target=work, daemon=True).start()
        return "<div class='note ok'>Sweep started. Reload to see results.</div>"

    # ---- labeling queue ---------------------------------------------------
    def label_path(self, data: str) -> Path:
        return self.root / "labeled" / (Path(data).stem + ".labeled.jsonl")

    def _labeled_ids(self, data: str) -> set[str]:
        p = self.label_path(data)
        if not p.exists():
            return set()
        return {json.loads(x)["id"] for x in p.read_text(encoding="utf-8").splitlines() if x.strip()}

    def label_page(self, token: str, run: str = "", data: str = "", method: str = "entropy", msg: str = "") -> str:
        files = self.data_files()
        methods = "".join(f"<option {'selected' if m == method else ''}>{m}</option>"
                          for m in ("entropy", "margin", "least_confidence"))
        files_o = "".join(f"<option {'selected' if f == data else ''}>{self.esc(f)}</option>" for f in files)
        sel = (f"<form method='get' action='/label' class='row'>Model {self._run_select(run)} Data "
               f"<select name='file'>{files_o}</select><select name='method'>{methods}</select>"
               "<button class='btn'>Find uncertain examples</button></form>")
        body = f"{msg}<p class='mut'>The model ranks examples it is least sure about. Label those first: they teach it the most. " \
               "Your labels are saved to a new file under <code>labeled/</code>; the source file is never changed.</p>" + sel
        if run and data:
            from aistudio.data import read_records
            from aistudio.data.active import rank
            recs = [r for r in read_records(self.safe_data(data)) if r.id is not None and str(r.id) not in self._labeled_ids(data)]
            batch = rank(self.run_dir(run), recs, method=method, n=8) if recs else []
            labels = json.loads((self.run_dir(run) / "result.json").read_text(encoding="utf-8"))["labels"]
            lo = "".join(f"<option>{self.esc(x)}</option>" for x in labels)
            rows = "".join(
                f"<form class='card form' method='post' action='/label'><input type='hidden' name='csrf' value='{self.esc(token)}'>"
                f"<input type='hidden' name='file' value='{self.esc(data)}'><input type='hidden' name='run' value='{self.esc(run)}'>"
                f"<input type='hidden' name='id' value='{self.esc(b['id'])}'><p>{self.esc(b['text'])}</p>"
                f"<p class='mut small'>uncertainty {self.esc(b['score'])}</p><div class='row'><select name='label'>{lo}</select>"
                "<button class='btn'>Save label</button></div></form>" for b in batch)
            done = len(self._labeled_ids(data))
            body += f"<p><span class='pill'>{done} labeled so far</span></p>" + (rows or "<p class='mut'>Nothing left to label in this file.</p>")
        return self.page("Labeling queue", body, "/label")

    def save_label(self, data: str, run: str, rid: str, label: str) -> str:
        try:
            require("train", user=self.user, roles_file=self.roles, audit=self.audit, target=f"ui:label:{data}")
        except PermissionDenied as exc:
            raise UIError(str(exc)) from exc
        from aistudio.data import read_records
        rec = next((r for r in read_records(self.safe_data(data)) if str(r.id) == rid), None)
        labels = json.loads((self.run_dir(run) / "result.json").read_text(encoding="utf-8"))["labels"]
        if rec is None or label not in labels:
            raise UIError("unknown example or label")
        if rid in self._labeled_ids(data):
            raise UIError("that example is already labeled")
        p = self.label_path(data)
        p.parent.mkdir(exist_ok=True)
        with p.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"id": rid, "text": rec.text, "label": label}, ensure_ascii=False) + "\n")
        self.audit.append(self.user, "label", f"ui:{data}", {"id": rid, "label": label})
        return "<div class='note ok'>Label saved.</div>"


    # ---- calibration ------------------------------------------------------
    def _picker(self, action: str, run: str, data: str, button: str, extra: str = "") -> str:
        files = "".join(f"<option {'selected' if f == data else ''}>{self.esc(f)}</option>" for f in self.data_files())
        return (f"<form method='get' action='{action}' class='row'>Model {self._run_select(run)} Data "
                f"<select name='file'>{files}</select>{extra}<button class='btn'>{button}</button></form>")

    def _scored(self, run: str, data: str):
        """Predictions on a data file. Records whose label the model does not know are skipped and counted."""
        import numpy as np
        from aistudio.data import read_records
        from aistudio.eval.run import predict_probs
        recs = read_records(self.safe_data(data))
        probs, labels = predict_probs(self.run_dir(run), recs)
        known = [i for i, r in enumerate(recs) if r.label in labels]
        if not known:
            raise UIError("none of the labels in this file match the model's labels")
        probs = np.asarray(probs)[known]
        truth = np.array([labels.index(recs[i].label) for i in known])
        pred = probs.argmax(1)
        return probs.max(1), (pred == truth).astype(float), len(recs) - len(known)

    def _reliability_svg(self, rows: list[dict]) -> str:
        W, H, P = 320, 300, 34
        pts = [(r["confidence"], r["accuracy"], r["count"]) for r in rows if r["count"]]
        x = lambda v: P + v * (W - 2 * P)
        y = lambda v: H - P - v * (H - 2 * P)
        dots = "".join(f"<circle class='dot' cx='{x(c):.1f}' cy='{y(a):.1f}' r='{3 + min(9, n ** 0.5):.1f}'/>" for c, a, n in pts)
        line = " ".join(f"{x(c):.1f},{y(a):.1f}" for c, a, _ in pts)
        return (f"<svg viewBox='0 0 {W} {H}' role='img' aria-label='reliability diagram'>"
                f"<rect class='frame' x='{P}' y='{P}' width='{W - 2 * P}' height='{H - 2 * P}'/>"
                f"<line class='diag' x1='{x(0)}' y1='{y(0)}' x2='{x(1)}' y2='{y(1)}'/>"
                f"<polyline class='ln l0' points='{line}'/>{dots}"
                f"<text x='{P}' y='{H - 8}' class='cap'>confidence (x) vs accuracy (y); dashed line is perfect calibration</text></svg>")

    def calibration_html(self, run: str = "", data: str = "") -> str:
        body = ("<p class='mut'>When the model says 80% sure, is it right about 80% of the time? Use a validation file, "
                "not the test set.</p>" + self._picker("/calibration", run, data, "Check calibration"))
        if run and data:
            from aistudio.calibration import ece, reliability_table
            conf, correct, skipped = self._scored(run, data)
            rows = reliability_table(conf, correct)
            e = ece(conf, correct)
            verdict = "well calibrated" if e < 0.05 else "somewhat off" if e < 0.12 else "poorly calibrated"
            tr = "".join(f"<tr><td>{self.esc(r['bin'])}</td><td>{r['count']}</td><td>{self.esc(r['confidence'])}</td>"
                         f"<td>{self.esc(r['accuracy'])}</td></tr>" for r in rows if r["count"])
            note = f"<p class='mut small'>{skipped} example(s) skipped: label not known to the model.</p>" if skipped else ""
            warn = "<p class='mut small'>Fewer than 50 examples: treat this as a rough guide.</p>" if len(conf) < 50 else ""
            body += (f"<div class='stats'><div class='stat'><b>{e:.3f}</b><span>expected calibration error</span></div>"
                     f"<div class='stat'><b>{correct.mean():.1%}</b><span>accuracy</span></div>"
                     f"<div class='stat'><b>{conf.mean():.1%}</b><span>mean confidence</span></div>"
                     f"<div class='stat'><b>{self.esc(verdict)}</b><span>verdict</span></div></div>{note}{warn}"
                     f"<div class='split'><div class='card'>{self._reliability_svg(rows)}</div>"
                     f"<div class='card'><table><tr><th>bin</th><th>n</th><th>confidence</th><th>accuracy</th></tr>{tr}</table>"
                     "<p class='mut small'>To fix a bad score, fit Platt or isotonic scaling from the CLI: <code>aistudio calibration fit</code></p></div></div>")
        return self.page("Calibration", body, "/calibration")

    # ---- drift ------------------------------------------------------------
    def drift_html(self, run: str = "", data: str = "", token: str = "", msg: str = "") -> str:
        body = (f"{msg}<p class='mut'>Compare new inputs with a saved reference profile (confidence, length, label mix). "
                "Needs at least 30 texts. Alerts stay on this screen; nothing is sent anywhere.</p>"
                + self._picker("/drift", run, data, "Check drift"))
        if run and data:
            from aistudio.data import read_records
            from aistudio.monitor import drift_report
            texts = [r.text for r in read_records(self.safe_data(data))]
            ref = (self.run_dir(run) / "monitor_reference.json").exists()
            if not ref:
                body += (f"<form class='card form' method='post' action='/drift'><input type='hidden' name='csrf' value='{self.esc(token)}'>"
                         f"<input type='hidden' name='run' value='{self.esc(run)}'><input type='hidden' name='file' value='{self.esc(data)}'>"
                         "<p>This run has no reference profile yet. Save this file as the reference (use data the model was built for, "
                         "not the new data you want to check).</p><button class='btn'>Save as reference</button></form>")
            else:
                rep = drift_report(self.run_dir(run), texts)
                if rep["status"] != "ok":
                    body += f"<div class='note'>{self.esc(rep['note'])}</div>"
                else:
                    rows = "".join(
                        f"<tr><td>{self.esc(k)}</td><td>{self.esc(v['psi'])}</td><td>{self.esc(v.get('ks', ''))}</td>"
                        f"<td><span class='pill {'badp' if v['verdict'] == 'significant' else 'okp'}'>{self.esc(v['verdict'])}</span></td></tr>"
                        for k, v in rep["checks"].items())
                    al = "".join(f"<li>{self.esc(a)}</li>" for a in rep["alerts"]) or "<li class='ok'>No alerts.</li>"
                    body += (f"<div class='card'><table><tr><th>signal</th><th>PSI</th><th>KS</th><th>verdict</th></tr>{rows}</table></div>"
                             f"<div class='card'><h3>Alerts</h3><ul>{al}</ul>"
                             "<p class='mut small'>PSI under 0.1 is stable, 0.1 to 0.25 is a moderate shift, above 0.25 is significant.</p></div>")
        return self.page("Drift monitor", body, "/drift")

    def save_reference(self, run: str, data: str) -> str:
        try:
            require("train", user=self.user, roles_file=self.roles, audit=self.audit, target=f"ui:reference:{run}")
        except PermissionDenied as exc:
            raise UIError(str(exc)) from exc
        from aistudio.data import read_records
        from aistudio.monitor import build_reference
        try:
            build_reference(self.run_dir(run), [r.text for r in read_records(self.safe_data(data))])
        except ValueError as exc:
            raise UIError(str(exc)) from exc
        self.audit.append(self.user, "monitor.reference", f"ui:{run}", {"file": data})
        return "<div class='note ok'>Reference saved.</div>"

    # ---- predict / explain / compare / toolkit / audit ---------------------
    def _run_select(self, selected: str = "", name: str = "run") -> str:
        return f"<select name='{name}'>" + "".join(
            f"<option {'selected' if r == selected else ''}>{self.esc(r)}</option>" for r in self.runs()) + "</select>"

    def predict_form(self, token: str, result: str = "", run: str = "") -> str:
        return self.page("Predict", f"<form class='card form' method='post' action='/predict'>"
                         f"<input type='hidden' name='csrf' value='{self.esc(token)}'>"
                         f"<label>Run{self._run_select(run)}</label>"
                         "<label>Text<textarea name='text' rows='4'></textarea></label><button class='btn'>Predict</button></form>"
                         f"<div>{result}</div>", "/predict")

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
        return (f"<div class='card'><p>label: <b>{self.esc(out['label'])}</b> "
                f"(probability {self.esc(out.get('probability', ''))})</p></div>")

    def explain_form(self, token: str, result: str = "", run: str = "") -> str:
        return self.page("Explain", "<p class='mut'>See which words pushed the model toward its answer. "
                         "Contributions add up exactly to the model's own score.</p>"
                         f"<form class='card form' method='post' action='/explain'><input type='hidden' name='csrf' value='{self.esc(token)}'>"
                         f"<label>Run{self._run_select(run)}</label>"
                         "<label>Text<textarea name='text' rows='3'></textarea></label><button class='btn'>Explain</button></form>"
                         f"<div>{result}</div>", "/explain")

    def explain(self, run: str, text: str) -> str:
        from aistudio.explain import explain_text
        try:
            require("classify", user=self.user, roles_file=self.roles, audit=self.audit, target=f"ui:explain:{run}")
        except PermissionDenied as exc:
            raise UIError(str(exc)) from exc
        if not text.strip() or len(text) > 5000:
            raise UIError("enter between 1 and 5000 characters")
        try:
            e = explain_text(self.run_dir(run), text, top=8)
        except (KeyError, ValueError, OSError) as exc:
            raise UIError(f"this run cannot be explained: {exc}") from exc
        self.audit.append(self.user, "explain", f"ui:{run}", {"chars": len(text)})
        name = lambda r: " / ".join(r["ngrams"][:2]) or f"feature {r['bucket']}"
        sup = self._bars([(name(r), r["contribution"]) for r in e["supporting"]], "{:+.3f}", "good")
        opp = self._bars([(name(r), abs(r["contribution"])) for r in e["opposing"]], "{:.3f}", "bad")
        return (f"<div class='card'><p>predicted <b>{self.esc(e['predicted'])}</b> "
                f"(probability {self.esc(e['probability'])})</p><div class='split'>"
                f"<div><h3>Pushed toward it</h3>{sup or '<p class=mut>none</p>'}</div>"
                f"<div><h3>Pushed against it</h3>{opp or '<p class=mut>none</p>'}</div></div>"
                f"<p class='mut small'>Check: the parts sum to the model score within {self.esc(e['logit_check'])}.</p></div>")

    def compare_html(self, a: str = "", b: str = "") -> str:
        runs = self.runs()
        form = (f"<form method='get' action='/compare' class='row'>A {self._run_select(a, 'a')} B {self._run_select(b, 'b')}"
                "<button class='btn'>Compare</button></form>") if runs else "<p class='mut'>Train two runs to compare them.</p>"
        body = form
        if a and b:
            rows = ""
            ha, hb = self._history(a), self._history(b)
            ra, rb = self._result(a), self._result(b)
            def best(h, k, fn): return fn(x[k] for x in h) if h else None
            metrics = [("best val loss", ra["best_val_loss"], rb["best_val_loss"], False),
                       ("best val accuracy", best(ha, "val_accuracy", max), best(hb, "val_accuracy", max), True),
                       ("epochs run", len(ha), len(hb), None), ("steps", ra["steps"], rb["steps"], None)]
            for k, x, y, higher in metrics:
                fmt = lambda v: "n/a" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v))
                win = ""
                if higher is not None and x is not None and y is not None and x != y:
                    win = a if (x > y) == higher else b
                rows += f"<tr><th>{self.esc(k)}</th><td>{self.esc(fmt(x))}</td><td>{self.esc(fmt(y))}</td><td class='ok'>{self.esc(win)}</td></tr>"
            body += (f"<div class='card'><table><tr><th></th><th>{self.esc(a)}</th><th>{self.esc(b)}</th><th>better</th></tr>{rows}</table>"
                     "<p class='mut small'>Validation numbers only. For a fair verdict, compare on the held-out test set from the CLI.</p></div>")
        return self.page("Compare runs", body, "/compare")

    TOOLKIT = [
        ("Model families", "Logistic regression (default), hashed-embedding bag, multi-label with per-label thresholds",
         "aistudio family list"),
        ("Calibration", "Platt and isotonic scaling, reliability tables, expected calibration error", "aistudio calibration fit"),
        ("Explainability", "Per-prediction word contributions, global importance, error export", "aistudio explain text"),
        ("Drift monitoring", "PSI and KS drift against a saved reference, opt-in prediction log", "aistudio monitor drift"),
        ("Data platform", "TSV/XLSX import, label agreement, adjudication, active-learning ranking, dataset cards", "aistudio data card"),
        ("Dedupe and synthetic data", "Streaming near-duplicate removal, templated synthetic data with a holdout guard", "aistudio data dedupe-stream"),
        ("Evaluation", "Regression sets, safety probes, fairness checks, model cards", "aistudio eval --help"),
        ("Experiments", "Leaderboard verified against the held-out set, notebook export, retrain checks", "aistudio experiments --help"),
        ("Hyperparameter search", "TPE search, successive halving, sweeps, learning-rate finder", "aistudio sweep --help"),
        ("Security", "Local accounts, key rotation, encrypted backup, tamper-evident audit log", "aistudio security --help"),
        ("Compute", "Local jobs, SSH backend, cost preflight, replayable fixtures", "aistudio jobs --help"),
        ("Data sourcing", "Approved domains only, robots.txt, rate limits, takedown", "aistudio source --help"),
    ]

    def toolkit_html(self) -> str:
        cards = "".join(f"<div class='card'><h3>{self.esc(t)}</h3><p>{self.esc(d)}</p><code>{self.esc(c)}</code></div>"
                        for t, d, c in self.TOOLKIT)
        return self.page("Toolkit", "<p class='mut'>Everything below is built and tested. The Studio covers the common steps; "
                         "the rest run from the command line.</p>" f"<div class='grid'>{cards}</div>", "/toolkit")

    def audit_html(self) -> str:
        ok, bad = self.audit.verify()
        entries = self.audit._entries()[-50:][::-1]
        body = "".join("<tr>" + "".join(f"<td>{self.esc(e.get(k, ''))}</td>" for k in ("ts", "actor", "action", "target")) + "</tr>"
                       for e in entries)
        status = "<span class='pill okp'>chain verified</span>" if ok else f"<span class='pill badp'>chain BROKEN at line {self.esc(bad)}</span>"
        return self.page("Audit", f"<p>{status}</p><div class='card'><table><tr><th>time</th><th>actor</th><th>action</th>"
                         f"<th>target</th></tr>{body}</table></div>", "/audit")


STUDIO_CSS = """
:root{--bg:#0c0f17;--panel:#151a26;--p2:#1c2333;--line:#2a3350;--tx:#e9edf7;--mut:#9aa4bd;--a:#7c9cff;--b:#a78bfa;--ok:#4ade80;--bad:#f87171}
@media(prefers-color-scheme:light){:root{--bg:#f4f6fb;--panel:#fff;--p2:#eef1f8;--line:#dde2ee;--tx:#171b26;--mut:#5b6478;--a:#3557e6;--b:#7c3aed;--ok:#15803d;--bad:#c2410c}}
*{box-sizing:border-box}
body{margin:0;display:grid;grid-template-columns:220px 1fr;min-height:100vh;background:radial-gradient(1000px 500px at 0% -10%,rgba(124,156,255,.15),transparent),var(--bg);color:var(--tx);font:15px/1.55 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
aside{background:var(--panel);border-right:1px solid var(--line);padding:18px 14px;position:sticky;top:0;height:100vh;overflow:auto}
.brand{font-weight:800;font-size:17px;display:flex;align-items:center;gap:10px;margin-bottom:16px}
.logo{width:22px;height:22px;border-radius:7px;background:linear-gradient(135deg,var(--a),var(--b))}
nav{display:flex;flex-direction:column;gap:3px}
nav a{color:var(--mut);text-decoration:none;padding:9px 11px;border-radius:9px}
nav a:hover{background:var(--p2);color:var(--tx)}
nav a.on{background:linear-gradient(135deg,var(--a),var(--b));color:#fff;font-weight:600}
main{padding:28px 30px 60px;max-width:1100px;width:100%}
h1{margin:0 0 16px;font-size:27px;letter-spacing:-.02em}
h2{margin:26px 0 10px;font-size:17px} h3{margin:0 0 8px;font-size:14px;color:var(--mut);text-transform:uppercase;letter-spacing:.05em}
.mut{color:var(--mut)} .small{font-size:12.5px} .ok{color:var(--ok)}
.card{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:16px;margin-bottom:14px}
a.card.link{display:flex;flex-direction:column;gap:4px;text-decoration:none;color:var(--tx)}
a.card.link:hover{border-color:var(--a);transform:translateY(-1px)}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:14px}
.split{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-bottom:16px}
.stat{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:14px}
.stat b{display:block;font-size:24px;background:linear-gradient(135deg,var(--a),var(--b));-webkit-background-clip:text;background-clip:text;color:transparent}
.stat span{color:var(--mut);font-size:12.5px}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:12px}
.btn{display:inline-block;border:0;cursor:pointer;background:linear-gradient(135deg,var(--a),var(--b));color:#fff;padding:9px 15px;border-radius:10px;font:inherit;font-weight:600;text-decoration:none}
.btn.ghost{background:var(--p2);color:var(--tx);border:1px solid var(--line)}
.btn:hover{filter:brightness(1.1)}
.pill{display:inline-block;padding:2px 10px;border-radius:99px;font-size:12px;background:var(--p2);border:1px solid var(--line);margin:2px}
.okp{color:var(--ok)} .badp{color:var(--bad)}
.form{display:flex;flex-direction:column;gap:12px;max-width:640px}
label{display:flex;flex-direction:column;gap:5px;font-size:13px;color:var(--mut)}
input,select,textarea{background:var(--p2);color:var(--tx);border:1px solid var(--line);border-radius:9px;padding:9px 11px;font:inherit}
table{width:100%;border-collapse:collapse;font-size:14px}
td,th{padding:8px 6px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{color:var(--mut);font-weight:600}
.bar{display:grid;grid-template-columns:130px 1fr 60px;gap:8px;align-items:center;margin:5px 0;font-size:13px}
.bl{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.track{background:var(--p2);border-radius:99px;height:9px;overflow:hidden}
.track i{display:block;height:100%;background:linear-gradient(90deg,var(--a),var(--b));border-radius:99px}
.track i.good{background:var(--ok)} .track i.bad{background:var(--bad)}
.bv{text-align:right;color:var(--mut)}
svg{width:100%;height:auto} .ax{stroke:var(--line)} .cap{fill:var(--mut);font-size:11px}
.ln{fill:none;stroke-width:2.2} .dot{fill:var(--b);opacity:.85} .diag{stroke:var(--mut);stroke-dasharray:4 4} .frame{fill:none;stroke:var(--line)} .l0{stroke:var(--a)} .l1{stroke:var(--b)}
.legend{display:flex;gap:14px;font-size:12px;color:var(--mut);margin-bottom:8px}
.lg::before{content:'';display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px;background:var(--a)} .lg.l1::before{background:var(--b)}
.note{padding:11px 14px;border-radius:10px;background:var(--p2);border:1px solid var(--line);margin-bottom:12px}
code{background:var(--p2);padding:2px 7px;border-radius:6px;font-size:12.5px;word-break:break-all}
blockquote{margin:8px 0 12px;padding:12px 14px;border-left:3px solid var(--a);background:var(--p2);border-radius:8px;white-space:pre-wrap}
.steps{line-height:1.9} label.inline{display:flex;gap:8px;align-items:center} button[disabled]{opacity:.45;cursor:not-allowed}
@media(max-width:850px){body{grid-template-columns:1fr}aside{position:static;height:auto}.split{grid-template-columns:1fr}}
@media(prefers-reduced-motion:reduce){*{transition:none!important}}
"""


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

        def _public_file(self) -> bool:
            """Serves the app manifest and icon to anyone, signed in or not. Returns True if it answered."""
            path = urllib.parse.urlparse(self.path).path
            if path not in PUBLIC_FILES:
                return False
            ctype = PUBLIC_FILES[path]
            data = (json.dumps(APP_MANIFEST) if path == "/manifest.webmanifest" else APP_ICON).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "public, max-age=86400")
            self.end_headers()
            self.wfile.write(data)
            return True

        def _same_origin(self) -> bool:
            origin = self.headers.get("Origin")
            if origin is None:
                return True
            host = self.headers.get("Host", "")
            return urllib.parse.urlparse(origin).netloc == host

        def _get(self):
            u = urllib.parse.urlparse(self.path)
            path, q = u.path, {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}
            try:
                if path == "/":
                    return self._send(200, app.overview_html())
                if path == "/runs":
                    return self._send(200, app.runs_html())
                if path == "/audit":
                    return self._send(200, app.audit_html())
                if path == "/toolkit":
                    return self._send(200, app.toolkit_html())
                if path == "/train":
                    return self._send(200, app.train_form(app.token))
                if path == "/sweep":
                    return self._send(200, app.sweep_form(app.token))
                if path == "/calibration":
                    return self._send(200, app.calibration_html(q.get("run", ""), q.get("file", "")))
                if path == "/drift":
                    return self._send(200, app.drift_html(q.get("run", ""), q.get("file", ""), app.token))
                if path == "/label":
                    return self._send(200, app.label_page(app.token, q.get("run", ""), q.get("file", ""),
                                                          q.get("method", "entropy")))
                if path == "/data":
                    return self._send(200, app.data_html(q.get("file", "")))
                if path == "/predict":
                    return self._send(200, app.predict_form(app.token, run=q.get("run", "")))
                if path == "/explain":
                    return self._send(200, app.explain_form(app.token, run=q.get("run", "")))
                if path == "/compare":
                    a, b = q.get("a", ""), q.get("b", "")
                    for r in (a, b):
                        if r:
                            app.run_dir(r)
                    return self._send(200, app.compare_html(a, b))
                if path.startswith("/runs/"):
                    return self._send(200, app.run_html(path[len("/runs/"):]))
                if path == "/chat":
                    from aistudio.chat.page import chat_page
                    return self._send(200, chat_page(app, app.token))
                if path == "/learn":
                    from aistudio.college.page import learn_page
                    return self._send(200, learn_page(app, app.token, lesson=q.get("lesson", ""),
                                                      run=q.get("run", ""), data=q.get("data", "")))
                if path == "/route":
                    from aistudio.router.page import router_page
                    return self._send(200, router_page(app, app.token))
                if path == "/scorecard":
                    from aistudio.scorecard.page import scorecard_page
                    return self._send(200, scorecard_page(app, q.get("name", "")))
                if path == "/library":
                    from aistudio.library.page import library_page
                    return self._send(200, library_page(app, app.token, query=q.get("q", "")))
                if path == "/learn/class":
                    from aistudio.college.page import LearnPageError, class_page
                    try:
                        return self._send(200, class_page(app))
                    except LearnPageError as exc:
                        return self._send(403, app.page("Refused", f"<p>{app.esc(exc)}</p>"))
                if path == "/admin":
                    from aistudio.team.page import AdminPageError, admin_page
                    try:
                        return self._send(200, admin_page(app))
                    except AdminPageError as exc:
                        return self._send(403, app.page("Refused", f"<p>{app.esc(exc)}</p>"))
                if path == "/start" or path.startswith("/start/"):
                    from aistudio import guided
                    page = guided.handle_get(app, path)
                    if page is not None:
                        return self._send(200, page)
                return self._send(404, app.page("Not found", "<p>No such page.</p>"))
            except (UIError, FileNotFoundError, KeyError, ValueError) as exc:
                return self._send(400, app.page("Error", f"<p>{app.esc(exc)}</p>"))

        def _send_file(self, filename: str, data: bytes) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _guided_post(self, path: str):
            from aistudio import guided
            if not self._same_origin():
                return self._send(403, app.page("Refused", "<p>Cross-origin request refused.</p>"))
            ctype = self.headers.get("Content-Type", "")
            declared = int(self.headers.get("Content-Length", 0) or 0)
            multipart = ctype.lower().startswith("multipart/form-data")
            limit = guided.MAX_UPLOAD + 64 * 1024 if multipart else 20000
            if declared > limit:
                return self._send(413, app.page("Too large", "<p>That upload is larger than 25 MB. "
                                                "Split it, or use <code>aistudio project import</code>.</p>"))
            raw = self.rfile.read(declared)
            if multipart:
                try:
                    form, _files = guided.parse_multipart(ctype, raw)
                except guided.GuidedError as exc:
                    return self._send(400, guided.error_page(app, path, exc))
            else:
                form = {k: v[0] for k, v in urllib.parse.parse_qs(raw.decode("utf-8", "replace")).items()}
            if not secrets.compare_digest(form.get("csrf", ""), app.token):
                return self._send(403, app.page("Refused", "<p>Missing or wrong form token. Reload the page.</p>"))
            try:
                kind, out = guided.handle_post(app, path, form, ctype, raw)
            except (guided.GuidedError, UIError, FileNotFoundError, KeyError, ValueError) as exc:
                return self._send(400, guided.error_page(app, path, exc))
            if kind == "file":
                return self._send_file(*out)
            return self._send(200, out)

        def _chat_post(self, path: str):
            from aistudio.chat.page import ChatPageError, handle_post
            if not self._same_origin():
                return self._send(403, app.page("Refused", "<p>Cross-origin request refused.</p>"))
            length = int(self.headers.get("Content-Length", 0) or 0)
            if length > 40000:
                return self._send(413, app.page("Too large", "<p>That question is too long.</p>"))
            form = {k: v[0] for k, v in urllib.parse.parse_qs(self.rfile.read(length).decode("utf-8", "replace")).items()}
            if not secrets.compare_digest(form.get("csrf", ""), app.token):
                return self._send(403, app.page("Refused", "<p>Missing or wrong form token. Reload the page.</p>"))
            try:
                return self._send(200, handle_post(app, path, form))
            except ChatPageError as exc:
                return self._send(400, app.page("Error", f"<p>{app.esc(exc)}</p>"))

        def _learn_post(self, path: str):
            if path.startswith("/library/"):
                from aistudio.library.page import LibraryPageError as PageError, handle_post
            elif path == "/route":
                from aistudio.router.page import RouterPageError as PageError, handle_post
            else:
                from aistudio.college.page import LearnPageError as PageError, handle_post
            if not self._same_origin():
                return self._send(403, app.page("Refused", "<p>Cross-origin request refused.</p>"))
            form = self._read_form(4000)
            if form is None:
                self.close_connection = True
                return self._send(413, app.page("Too large", "<p>That request is too large.</p>"))
            if not secrets.compare_digest(form.get("csrf", ""), app.token):
                return self._send(403, app.page("Refused", "<p>Missing or wrong form token. Reload the page.</p>"))
            try:
                return self._send(200, handle_post(app, path, form))
            except (PageError, UIError) as exc:
                return self._send(400, app.page("Error", f"<p>{app.esc(exc)}</p>"))

        def _post(self):
            path = urllib.parse.urlparse(self.path).path
            if path in ("/learn/done", "/learn/check", "/library/install", "/library/rate", "/route"):
                return self._learn_post(path)
            if path.startswith("/start/"):
                return self._guided_post(path)
            if path in ("/chat", "/chat/test"):
                return self._chat_post(path)
            if path not in ("/predict", "/explain", "/train", "/sweep", "/label", "/drift"):
                return self._send(404, app.page("Not found", "<p>No such action.</p>"))
            if not self._same_origin():
                return self._send(403, app.page("Refused", "<p>Cross-origin request refused.</p>"))
            length = min(int(self.headers.get("Content-Length", 0) or 0), 20000)
            form = urllib.parse.parse_qs(self.rfile.read(length).decode("utf-8", "replace"))
            g = lambda k: form.get(k, [""])[0]
            if not secrets.compare_digest(g("csrf"), app.token):
                return self._send(403, app.page("Refused", "<p>Missing or wrong form token. Reload the page.</p>"))
            try:
                if path == "/predict":
                    return self._send(200, app.predict_form(app.token, app.predict(g("run"), g("text")), g("run")))
                if path == "/explain":
                    return self._send(200, app.explain_form(app.token, app.explain(g("run"), g("text")), g("run")))
                if path == "/drift":
                    note = app.save_reference(g("run"), g("file"))
                    return self._send(200, app.drift_html(g("run"), g("file"), app.token, note))
                if path == "/sweep":
                    note = app.start_sweep(g("preset"), g("data"), g("run"), g("lrs"), g("ngrams"), g("epochs"))
                    return self._send(200, app.sweep_form(app.token, note))
                if path == "/label":
                    note = app.save_label(g("file"), g("run"), g("id"), g("label"))
                    return self._send(200, app.label_page(app.token, g("run"), g("file"), msg=note))
                note = app.start_training(g("preset"), g("data"), g("run"), g("seed"))
                return self._send(200, app.train_form(app.token, note))
            except (UIError, FileNotFoundError, KeyError, ValueError) as exc:
                msg = f"<div class='note'>{app.esc(exc)}</div>"
                form_fn = {"/predict": app.predict_form, "/explain": app.explain_form, "/sweep": app.sweep_form,
                           "/label": lambda t, m: app.label_page(t, msg=m),
                           "/drift": lambda t, m: app.drift_html(token=t, msg=m)}.get(path, app.train_form)
                return self._send(400, form_fn(app.token, msg))

        # ---- team mode: sign-in, sessions, sign-out ---------------------------
        def _redirect(self, to: str, cookie: str | None = None) -> None:
            self.send_response(303)
            self.send_header("Location", to)
            self.send_header("Content-Length", "0")
            self.send_header("Cache-Control", "no-store")
            if cookie is not None:
                self.send_header("Set-Cookie", cookie)
            self.end_headers()

        def _cookie(self, value: str, max_age: int) -> str:
            secure = "; Secure" if app.secure_cookie else ""
            return f"{SESSION_COOKIE}={value}; Path=/; HttpOnly; SameSite=Strict; Max-Age={max_age}{secure}"

        def _session(self) -> str | None:
            from http.cookies import CookieError, SimpleCookie
            try:
                jar = SimpleCookie(self.headers.get("Cookie", ""))
            except CookieError:
                return None
            morsel = jar.get(SESSION_COOKIE)
            return morsel.value if morsel and morsel.value else None

        def _read_form(self, limit: int = 4000) -> dict[str, str] | None:
            length = int(self.headers.get("Content-Length", 0) or 0)
            if length > limit:
                return None
            raw = self.rfile.read(length).decode("utf-8", "replace")
            return {k: v[0] for k, v in urllib.parse.parse_qs(raw).items()}

        def _login(self):
            from aistudio.security import accounts
            if not self._same_origin():
                return self._send(403, app.login_page("Cross-origin request refused."))
            form = self._read_form()
            if form is None:
                return self._send(413, app.login_page("That request is too large."))
            if not secrets.compare_digest(form.get("csrf", ""), app.login_token):
                return self._send(403, app.login_page("The sign-in form is out of date. Reload the page."))
            name = form.get("name", "")[:80]
            session = accounts.login(app.accounts, name, form.get("password", ""))
            if session is None:
                app.audit.append(name or "?", "login.failed", "ui", {})
                # One message for every failure, so the page doesn't say which names exist.
                return self._send(401, app.login_page("That name and password didn't match, or the account "
                                                      "is locked for a while after several wrong tries."))
            app.audit.append(name, "login", "ui", {})
            return self._redirect("/", self._cookie(session, accounts.SESSION_SECONDS))

        def _team(self, method: str):
            from aistudio.security import accounts
            path = urllib.parse.urlparse(self.path).path
            if path == "/login":
                if method == "GET":
                    return self._send(200, app.login_page())
                return self._login()
            session = self._session()
            user = accounts.session_user(app.accounts, session) if session else None
            if user is None:
                if method == "GET":
                    return self._redirect("/login")
                length = int(self.headers.get("Content-Length", 0) or 0)
                if 0 < length <= 64 * 1024:
                    self.rfile.read(length)  # read it, so the browser sees this page and not a reset
                elif length:
                    self.close_connection = True
                return self._send(403, app.login_page("Your session has ended. Sign in again."))
            csrf = accounts.csrf_token(session)
            with app.acting(user, csrf):
                if method == "GET":
                    return self._get()
                if path == "/logout":
                    if not self._same_origin():
                        return self._send(403, app.page("Refused", "<p>Cross-origin request refused.</p>"))
                    form = self._read_form() or {}
                    if not accounts.verify_csrf(session, form.get("csrf", "")):
                        return self._send(403, app.page("Refused", "<p>Missing or wrong form token. Reload the page.</p>"))
                    accounts.logout(app.accounts, session)
                    app.audit.append(user, "logout", "ui", {})
                    return self._redirect("/login", self._cookie("", 0))
                return self._post()

        def do_GET(self):
            if self._public_file():
                return None
            if app.accounts is not None:
                return self._team("GET")
            return self._get()

        def do_POST(self):
            if app.accounts is not None:
                return self._team("POST")
            return self._post()

        def log_message(self, *args):  # keep the terminal quiet; the audit trail is the record
            pass

    return Handler


def _live_accounts(path: Path) -> int:
    from aistudio.security.accounts import list_users
    return sum(1 for u in list_users(path) if not u["disabled"]) if path.exists() else 0


def serve(root: str | Path, host: str = "127.0.0.1", port: int = 8765, *, token: str | None = None,
          ready=None, accounts: bool = False, tls_cert: str | None = None,
          tls_key: str | None = None) -> ThreadingHTTPServer:
    """Solo mode listens on loopback only. Team mode (accounts=True) needs at least one live account in
    .aistudio/accounts.json, and listening beyond this computer also needs a TLS certificate and key."""
    from aistudio.serve import TLSServer, tls_context
    root = Path(root)
    acc = root / ".aistudio" / "accounts.json" if accounts else None
    if acc is not None and not _live_accounts(acc):
        raise UIError("team mode needs at least one account: aistudio users add NAME --role admin")
    if bool(tls_cert) != bool(tls_key):
        raise UIError("give both --tls-cert and --tls-key, or neither")
    if not _is_loopback(host):
        missing = ([] if acc is not None else ["team mode (--accounts)"]) + \
                  ([] if tls_cert else ["a TLS certificate and key (--tls-cert, --tls-key)"])
        if missing:
            raise UIError(f"{host} is not a loopback address; listening beyond this computer needs "
                          + " and ".join(missing))
    try:
        ctx = tls_context(tls_cert, tls_key) if tls_cert else None
    except ValueError as exc:
        raise UIError(str(exc)) from None
    app = App(root, token=token, accounts=acc)
    app.secure_cookie = ctx is not None
    httpd = TLSServer((host, port), make_handler(app))
    httpd.ssl_context = ctx
    httpd.scheme = "https" if ctx is not None else "http"
    httpd.app = app
    if ready:
        ready(httpd)
    return httpd
