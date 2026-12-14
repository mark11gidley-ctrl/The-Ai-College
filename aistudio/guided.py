"""Guided flow in the Studio: one clear path from a new project to a model in use.

Start here -> new project -> add examples -> check -> label -> train and test -> use it.

The pages sit on top of `aistudio.realproject`, so a project made here is the same folder the
`aistudio project` commands use, and the other way round. Projects live in `<root>/projects/<name>`.

Safety follows the rest of the Studio: every form carries the per-start token, every value is escaped,
uploads are size-limited and kept inside the project folder, and each action checks the same role file
as the CLI (adding data, labelling and training need `train`; trying a model needs `classify`; making
a model live and starting the local API need `promote`; creating an API key needs `configure`). Every
action is written to the audit log.
"""
from __future__ import annotations

import email.parser
import email.policy
import json
import re
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

from aistudio.security.rbac import PermissionDenied, require

NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")
UPLOAD_TYPES = {".mbox", ".csv", ".tsv", ".txt", ".zip"}
MAX_UPLOAD = 25 * 1024 * 1024          # bytes sent by the browser
MAX_UNZIPPED = 200 * 1024 * 1024       # bytes written when a .zip is unpacked
MAX_ZIP_FILES = 20000
MAX_PASTE = 500_000                    # characters


class GuidedError(ValueError):
    """A problem the person can fix; the message says how."""


# ---- helpers ---------------------------------------------------------------------------------------
def _esc(x: Any) -> str:
    import html
    return html.escape(str(x), quote=True)


def projects_dir(root: Path) -> Path:
    return Path(root) / "projects"


def list_projects(root: Path) -> list[str]:
    d = projects_dir(root)
    if not d.exists():
        return []
    return sorted(p.name for p in d.iterdir() if (p / "project.json").exists() and NAME.match(p.name))


def project_path(root: Path, name: str) -> Path:
    if not NAME.match(name or "") or name not in list_projects(root):
        raise GuidedError("unknown project")
    return projects_dir(root) / name


def _need(app, permission: str, target: str) -> None:
    try:
        require(permission, user=app.user, roles_file=app.roles, audit=app.audit, target=target)
    except PermissionDenied as exc:
        raise GuidedError(str(exc)) from exc


def latest_summary(proj: Path) -> dict | None:
    exp = proj / "experiments"
    if not exp.exists():
        return None
    for d in sorted(exp.iterdir(), reverse=True):
        f = d / "summary.json"
        if f.exists():
            return json.loads(f.read_text(encoding="utf-8"))
    return None


def parse_multipart(content_type: str, body: bytes) -> tuple[dict[str, str], dict[str, tuple[str, bytes]]]:
    """(fields, files) from a multipart/form-data body. files maps field name -> (filename, bytes)."""
    if not content_type.lower().startswith("multipart/form-data"):
        raise GuidedError("expected a file upload form")
    msg = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
        b"Content-Type: " + content_type.encode("latin-1") + b"\r\nMIME-Version: 1.0\r\n\r\n" + body)
    if not msg.is_multipart():
        raise GuidedError("the upload could not be read; try again")
    fields: dict[str, str] = {}
    files: dict[str, tuple[str, bytes]] = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        filename = part.get_filename()
        data = part.get_payload(decode=True) or b""
        if filename is not None:
            files[name] = (filename, data)
        else:
            fields[name] = data.decode("utf-8", "replace")
    return fields, files


def safe_upload_name(filename: str) -> str:
    base = Path(filename.replace("\\", "/")).name
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(base).stem).strip("-.")[:60] or "upload"
    suffix = Path(base).suffix.lower()
    if suffix not in UPLOAD_TYPES:
        raise GuidedError(f"choose a {', '.join(sorted(UPLOAD_TYPES))} file")
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{stem}{suffix}"


def unzip_safely(archive: Path, dest: Path) -> Path:
    """Unpack a .zip of labelled folders inside dest, refusing paths that leave it and zip bombs."""
    dest = dest.resolve()
    total = 0
    with zipfile.ZipFile(archive) as z:
        members = [m for m in z.infolist() if not m.is_dir()]
        if len(members) > MAX_ZIP_FILES:
            raise GuidedError(f"the zip holds more than {MAX_ZIP_FILES} files")
        for m in members:
            total += m.file_size
            if total > MAX_UNZIPPED:
                raise GuidedError("the zip unpacks to more than 200 MB")
            target = (dest / m.filename).resolve()
            if not target.is_relative_to(dest) or target == dest:
                raise GuidedError(f"the zip has a path outside its folder: {m.filename}")
        for m in members:
            target = (dest / m.filename).resolve()
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(m))
    # A zip made by "compress folder" usually holds one top folder; import from inside it.
    inner = [p for p in dest.iterdir() if not p.name.startswith((".", "__MACOSX"))]
    return inner[0] if len(inner) == 1 and inner[0].is_dir() else dest


# ---- actions ---------------------------------------------------------------------------------------
def create_project(app, name: str, labels: str, task: str) -> str:
    from aistudio.realproject import ProjectError, init_project
    _need(app, "train", f"ui:project:{name}")
    name = (name or "").strip().lower()
    if not NAME.match(name):
        raise GuidedError("project name: lowercase letters, digits and dashes, up to 40, starting with a letter or digit")
    if name in list_projects(app.root):
        raise GuidedError("a project with that name already exists")
    try:
        init_project(projects_dir(app.root) / name, name, labels.split(","), task=task.strip())
    except ProjectError as exc:
        raise GuidedError(str(exc)) from exc
    app.audit.append(app.user, "project.init", f"ui:{name}", {"labels": labels})
    return name


def import_upload(app, name: str, content_type: str, body: bytes) -> str:
    from aistudio.realproject import ProjectError, import_examples, open_project
    proj = project_path(app.root, name)
    _need(app, "train", f"ui:import:{name}")
    fields, files = parse_multipart(content_type, body)
    redact = fields.get("keep_pii") != "on"
    up = proj / "uploads"
    up.mkdir(exist_ok=True)
    pasted = (fields.get("paste") or "").strip()
    if "file" in files and files["file"][0]:
        fname, data = files["file"]
        if not data:
            raise GuidedError("the chosen file is empty")
        dest = up / safe_upload_name(fname)
        dest.write_bytes(data)
        source, kind = dest, "auto"
        if dest.suffix == ".zip":
            try:
                source, kind = unzip_safely(dest, up / dest.stem), "folder"
            except zipfile.BadZipFile as exc:
                raise GuidedError("that .zip file could not be opened") from exc
    elif pasted:
        if len(pasted) > MAX_PASTE:
            raise GuidedError("that is too much text to paste at once; upload it as a file instead")
        source = up / f"{time.strftime('%Y%m%d-%H%M%S')}-pasted.txt"
        source.write_text(pasted + "\n", encoding="utf-8")
        kind = "lines"
    else:
        raise GuidedError("choose a file or paste some examples first")
    label_col = (fields.get("label_col") or "").strip() or None
    text_col = (fields.get("text_col") or "").strip() or "text"
    try:
        res = import_examples(open_project(proj), source, kind=kind, redact_pii=redact,
                              text_col=text_col, label_col=label_col)
    except (ProjectError, KeyError, UnicodeDecodeError) as exc:
        raise GuidedError(f"could not import: {exc}") from exc
    app.audit.append(app.user, "project.import", f"ui:{name}", {k: res[k] for k in ("kind", "to_pool", "labelled")})
    pii = sum(res["pii_redacted"].values())
    return (f"Added {res['to_pool']} example(s) to label and {res['labelled']} already labelled. "
            f"{res['duplicates_skipped']} duplicate(s) skipped. "
            + (f"{pii} personal detail(s) replaced." if redact else "Personal details were kept as they are."))


def label_one(app, name: str, rid: str, label: str) -> str:
    from aistudio.realproject import ProjectError, open_project, set_label, skip
    proj = project_path(app.root, name)
    _need(app, "train", f"ui:label:{name}")
    p = open_project(proj)
    if not re.fullmatch(r"[0-9a-f]{8,64}", rid or ""):
        raise GuidedError("unknown example")
    if label == "__skip__":
        skip(p, rid)
        return "Skipped."
    try:
        set_label(p, rid, label, by=app.user)
    except ProjectError as exc:
        raise GuidedError(str(exc)) from exc
    return f"Saved as {label}."


def start_experiment(app, name: str) -> str:
    from aistudio.realproject import ProjectError, experiment, open_project, status
    proj = project_path(app.root, name)
    _need(app, "train", f"ui:experiment:{name}")
    p = open_project(proj)
    st = status(p)
    if not st["ready_for_experiment"]:
        raise GuidedError("not ready yet: " + "; ".join(st["warnings"]))
    jid = f"exp-{name}"
    with app.lock:
        if app.jobs.get(jid, {}).get("status") == "running":
            raise GuidedError("an experiment for this project is already running")
        app.jobs[jid] = {"run": name, "status": "running", "detail": "training and testing", "started": time.time()}
    app.audit.append(app.user, "project.experiment", f"ui:{name}", {"labelled": st["labelled"]})

    def work():
        try:
            s = experiment(p)
            upd = {"status": "done", "detail": f"the model {s['verdict']}"}
        except (ProjectError, ValueError) as exc:
            upd = {"status": "failed", "detail": str(exc)[:300]}
        except Exception as exc:  # noqa: BLE001 - shown to the person, not swallowed
            upd = {"status": "failed", "detail": f"{type(exc).__name__}: {str(exc)[:300]}"}
        with app.lock:
            app.jobs[jid].update(upd)

    threading.Thread(target=work, daemon=True).start()
    return "Training and testing started. This page refreshes the result when you reload it."


def best_run(proj: Path) -> Path:
    s = latest_summary(proj)
    if not s or not s.get("best_run") or not Path(s["best_run"]).exists():
        raise GuidedError("run the experiment first")
    return Path(s["best_run"])


def try_model(app, name: str, text: str) -> dict:
    from aistudio.inference import predict_texts
    proj = project_path(app.root, name)
    _need(app, "classify", f"ui:try:{name}")
    if not text.strip() or len(text) > 5000:
        raise GuidedError("enter between 1 and 5000 characters")
    out = predict_texts(best_run(proj), [text])[0]
    app.audit.append(app.user, "classify", f"ui:project:{name}", {"chars": len(text)})
    return out


def export_bytes(app, name: str) -> tuple[str, bytes]:
    from aistudio.bundle import export_bundle
    proj = project_path(app.root, name)
    _need(app, "read", f"ui:export:{name}")
    s = latest_summary(proj)
    out = proj / "exports" / f"{name}-{s['stamp'] if s else 'model'}.aisb"
    res = export_bundle(best_run(proj), out)
    app.audit.append(app.user, "export", f"ui:{name}", {"sha256": res["sha256"]})
    return out.name, out.read_bytes()


def registry(app):
    from aistudio.registry import Registry
    return Registry(app.root / "registry", audit=app.audit)


def can_go_live(summary: dict) -> tuple[bool, str]:
    """A model goes live only if, on the locked test set, it does at least as well as naive Bayes and
    better than always guessing the most common label. A tie with naive Bayes is allowed: on easy tasks
    both can be perfect."""
    t = summary["test"]
    m, nb, maj = t["model"]["accuracy"], t["naive_bayes"]["accuracy"], t["majority"]["accuracy"]
    if m <= maj:
        return False, ("this model is no better than always guessing the most common label, so it is not "
                       "made live. Label more examples and run the experiment again")
    if m < nb:
        return False, ("a simple naive Bayes baseline did better than this model on the test set, so it is "
                       "not made live. Label more examples and run the experiment again")
    return True, ""


def make_live(app, name: str) -> str:
    from aistudio.registry import RegistryError
    proj = project_path(app.root, name)
    _need(app, "register", f"ui:register:{name}")
    _need(app, "promote", f"ui:promote:{name}")
    s = latest_summary(proj)
    if not s:
        raise GuidedError("run the experiment first")
    ok, why = can_go_live(s)
    if not ok:
        raise GuidedError(why)
    reg = registry(app)
    try:
        entry = reg.register(name, best_run(proj), license="private", author=app.user, actor=app.user)
        reg.promote(name, entry["version"], actor=app.user, reason=f"guided flow: experiment {s['stamp']}")
    except RegistryError as exc:
        raise GuidedError(str(exc)) from exc
    return f"Version {entry['version']} of {name} is now the live model."


def live_version(app, name: str) -> int | None:
    try:
        return registry(app).production_version(name)
    except Exception:  # noqa: BLE001 - no registry yet means nothing is live
        return None


def keys_file(app) -> Path:
    return app.root / ".aistudio" / "api_keys.json"


def start_api(app, name: str) -> str:
    from aistudio.serve import make_server
    project_path(app.root, name)
    _need(app, "promote", f"ui:serve:{name}")
    if live_version(app, name) is None:
        raise GuidedError("make a model live first")
    servers = app.__dict__.setdefault("api_servers", {})
    with app.lock:
        if name in servers:
            return f"The API is already running on port {servers[name]['port']}."
    kf = keys_file(app)
    httpd, _ = make_server(registry(app), [name], host="127.0.0.1", port=0,
                           api_keys_file=str(kf) if kf.exists() else None, audit=app.audit)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    port = httpd.server_address[1]
    with app.lock:
        servers[name] = {"httpd": httpd, "port": port}
    app.audit.append(app.user, "serve.start", f"ui:{name}", {"port": port, "keys": kf.exists()})
    return f"The API is running on http://127.0.0.1:{port} (this computer only)."


def stop_api(app, name: str) -> str:
    project_path(app.root, name)
    _need(app, "promote", f"ui:serve:{name}")
    servers = app.__dict__.setdefault("api_servers", {})
    with app.lock:
        s = servers.pop(name, None)
    if not s:
        return "The API was not running."
    s["httpd"].shutdown()
    s["httpd"].server_close()
    app.audit.append(app.user, "serve.stop", f"ui:{name}", {"port": s["port"]})
    return "The API is stopped."


def issue_key(app, name: str) -> str:
    from aistudio import apikeys
    project_path(app.root, name)
    _need(app, "configure", f"ui:key:{name}")
    kf = keys_file(app)
    kf.parent.mkdir(parents=True, exist_ok=True)
    key_name = f"{name}-{time.strftime('%Y%m%d%H%M%S')}"
    token = apikeys.issue(kf, key_name, ["classify"], days=30)
    app.audit.append(app.user, "apikey.issue", key_name, {"scopes": ["classify"], "days": 30})
    return token


# ---- pages -----------------------------------------------------------------------------------------
STEPS = ["Add examples", "Check", "Label", "Train and test", "Use it"]


def start_page(app, token: str, msg: str = "") -> str:
    from aistudio.realproject import open_project, status
    cards = ""
    for n in list_projects(app.root):
        st = status(open_project(projects_dir(app.root) / n))
        s = latest_summary(projects_dir(app.root) / n)
        res = f"the model {s['verdict']}" if s else "not trained yet"
        cards += (f"<a class='card link' href='/start/{_esc(n)}'><b>{_esc(n)}</b>"
                  f"<span class='mut'>{_esc(st['task'] or ', '.join(st['per_label']))}</span>"
                  f"<span class='mut'>{st['labelled']} of {st['goal']} labelled. {_esc(res)}.</span></a>")
    steps = "".join(f"<li>{_esc(s)}</li>" for s in ["Create a project for one task", *STEPS])
    form = (f"<form class='card form' method='post' action='/start/new'>"
            f"<input type='hidden' name='csrf' value='{_esc(token)}'>"
            "<label>Project name<input name='name' placeholder='my-inbox' pattern='[a-z0-9][a-z0-9-]{0,39}' required></label>"
            "<label>What should it sort?<input name='task' placeholder='Sort my email into folders'></label>"
            "<label>Labels, separated by commas<input name='labels' placeholder='bills, work, personal' required></label>"
            "<button class='btn'>Create project</button>"
            "<p class='mut small'>Pick one small job you already do by hand, with 2 to 6 labels.</p></form>")
    body = (f"{msg}<p>Build a specialist in six steps, without the command line. The expert pages in the menu "
            f"are still there when you want them.</p><ol class='steps'>{steps}</ol>"
            f"<h2>Your projects</h2><div class='grid'>{cards or '<p class=mut>No projects yet.</p>'}</div>"
            f"<h2>New project</h2>{form}")
    return app.page("Start here", body, "/start")


def _note(msg: str) -> str:
    return msg if msg.startswith("<") else (f"<div class='note ok'>{_esc(msg)}</div>" if msg else "")


def project_page(app, token: str, name: str, msg: str = "", result: str = "") -> str:
    from aistudio.realproject import open_project, status, to_label
    proj = project_path(app.root, name)
    p = open_project(proj)
    st = status(p)
    s = latest_summary(proj)
    csrf = f"<input type='hidden' name='csrf' value='{_esc(token)}'>"
    act = f"/start/{_esc(name)}"

    # 1. add examples
    add = (f"<form class='card form' method='post' action='{act}/import' enctype='multipart/form-data'>{csrf}"
           "<label>Upload a file<input type='file' name='file' accept='.mbox,.csv,.tsv,.txt,.zip'></label>"
           "<label>Or paste examples, one per line<textarea name='paste' rows='4'></textarea></label>"
           "<details><summary>Options for CSV files</summary>"
           "<label>Text column<input name='text_col' value='text'></label>"
           "<label>Label column (if your file already has labels)<input name='label_col'></label></details>"
           "<label class='inline'><input type='checkbox' name='keep_pii'> Keep emails, phone numbers and similar details "
           "(they are replaced by default)</label>"
           "<button class='btn'>Add examples</button>"
           "<p class='mut small'>A Gmail or Thunderbird <code>.mbox</code> export, a CSV, a text file with one example per "
           "line, or a .zip of folders named after your labels.</p></form>")

    # 2. check
    bars = app._bars([(k, v) for k, v in st["per_label"].items()], "{:.0f}") if st["per_label"] else ""
    warn = "".join(f"<li>{_esc(w)}</li>" for w in st["warnings"]) or "<li class='ok'>No problems found.</li>"
    check = (f"<div class='stats'><div class='stat'><b>{st['labelled']}</b><span>labelled</span></div>"
             f"<div class='stat'><b>{st['waiting_in_pool']}</b><span>waiting for a label</span></div>"
             f"<div class='stat'><b>{st['progress']:.0%}</b><span>of the goal of {st['goal']}</span></div></div>"
             f"<div class='split'><div class='card'><h3>Examples per label</h3>{bars}</div>"
             f"<div class='card'><h3>Checks</h3><ul>{warn}</ul></div></div>")

    # 3. label
    run_dir = None
    if s and s.get("best_run") and Path(s["best_run"]).exists():
        run_dir = s["best_run"]
    nxt = to_label(p, 1, run_dir=run_dir)
    if nxt:
        row = nxt[0]
        buttons = "".join(f"<button class='btn' name='label' value='{_esc(l)}'>{_esc(l)}</button>" for l in p.labels)
        order = "The model is least sure about this one." if run_dir else "In the order you added them."
        label = (f"<form class='card form' method='post' action='{act}/label'>{csrf}"
                 f"<input type='hidden' name='id' value='{_esc(row['id'])}'>"
                 f"<p class='mut small'>{_esc(order)}</p><blockquote>{_esc(row['text'][:1500])}</blockquote>"
                 f"<div class='row'>{buttons}<button class='btn ghost' name='label' value='__skip__'>Skip</button></div></form>")
    else:
        label = "<p class='mut'>Nothing waiting for a label. Add more examples in step 1.</p>"

    # 4. train and test
    with app.lock:
        job = dict(app.jobs.get(f"exp-{name}", {}))
    jobline = ""
    if job:
        jobline = f"<div class='note'>Latest run: {_esc(job['status'])}. {_esc(job['detail'])}</div>"
    ready = st["ready_for_experiment"]
    train = (f"{jobline}<form class='card form' method='post' action='{act}/experiment'>{csrf}"
             f"<p>Trains three settings over three seeds each, picks the best on held-back examples, then tests it "
             f"once against two simple baselines on examples it never saw.</p>"
             f"<button class='btn' {'' if ready else 'disabled'}>Train and test</button>"
             + ("" if ready else "<p class='mut small'>Each label needs at least 5 examples first.</p>") + "</form>")
    if s:
        t = s["test"]
        rows = "".join(f"<tr><th>{_esc(k.replace('_', ' '))}</th><td>{v['accuracy']:.1%}</td><td>{v['macro_f1']:.3f}</td></tr>"
                       for k, v in t.items())
        train += (f"<div class='card'><p><b>Result: the model {_esc(s['verdict'])}.</b></p>"
                  f"<table><tr><th></th><th>accuracy</th><th>macro F1</th></tr>{rows}</table>"
                  f"<p class='mut small'>{s['sizes']['test']} test examples, chosen setting "
                  f"{_esc(s['validation']['chosen_profile'])}. Full report: "
                  f"<code>{_esc(Path(s['report'] if 'report' in s else 'report.md').name)}</code> in "
                  f"<code>projects/{_esc(name)}/experiments/{_esc(s['stamp'])}</code>.</p></div>")

    # 5. use it
    if s:
        live = live_version(app, name)
        servers = app.__dict__.get("api_servers", {})
        api = servers.get(name)
        use = (f"<div class='split'><form class='card form' method='post' action='{act}/try'>{csrf}"
               f"<h3>Try it</h3><label>Text<textarea name='text' rows='3'></textarea></label>"
               f"<button class='btn'>Ask the model</button>{result}</form>"
               f"<div class='card'><h3>Take it with you</h3>"
               f"<form method='post' action='{act}/export'>{csrf}<button class='btn ghost'>Download the model (.aisb)</button></form>"
               "<p class='mut small'>A checked bundle another copy of The Ai College can import.</p>"
               f"<h3>Make it live</h3><p>{'Live: version ' + str(live) if live else 'Not live yet.'}</p>"
               f"<form method='post' action='{act}/live'>{csrf}<button class='btn ghost'>Make this result the live model</button></form>")
        if live:
            if api:
                use += (f"<p>The API is running on <code>http://127.0.0.1:{api['port']}</code>. Send "
                        f"<code>POST /predict</code> with <code>{{\"text\": \"...\"}}</code>, and "
                        f"<code>Authorization: Bearer &lt;key&gt;</code> once a key exists.</p>"
                        f"<form method='post' action='{act}/stop'>{csrf}<button class='btn ghost'>Stop the API</button></form>")
            else:
                use += f"<form method='post' action='{act}/serve'>{csrf}<button class='btn ghost'>Start the local API</button></form>"
            use += (f"<form method='post' action='{act}/key'>{csrf}<button class='btn ghost'>Create an API key</button></form>"
                    "<p class='mut small'>The API listens on this computer only. Once a key exists, every request needs one; "
                    "restart the API after creating the first key.</p>")
        use += "</div></div>"
    else:
        use = "<p class='mut'>Train and test first.</p>"

    sections = [add, check, label, train, use]
    body = _note(msg) + "".join(
        f"<h2><span class='pill'>{i}</span> {_esc(STEPS[i - 1])}</h2>{sec}" for i, sec in enumerate(sections, 1))
    title = f"{p.name}" + (f": {p.task}" if p.task else "")
    return app.page(title, body, "/start")


# ---- routing ---------------------------------------------------------------------------------------
ROUTE = re.compile(r"^/start/([a-z0-9][a-z0-9-]{0,39})(?:/(import|label|experiment|try|export|live|serve|stop|key))?$")


def handle_get(app, path: str) -> str | None:
    if path in ("/start", "/start/"):
        return start_page(app, app.token)
    m = ROUTE.match(path)
    if m and m.group(2) is None:
        return project_page(app, app.token, m.group(1))
    return None


def handle_post(app, path: str, form: dict[str, str], content_type: str = "", raw: bytes = b"") -> tuple[str, Any]:
    """Returns ("html", page) or ("file", (filename, bytes)). Raises GuidedError for problems to show."""
    if path == "/start/new":
        name = create_project(app, form.get("name", ""), form.get("labels", ""), form.get("task", ""))
        return "html", project_page(app, app.token, name, "Project created. Add some examples to start.")
    m = ROUTE.match(path)
    if not m or m.group(2) is None:
        raise GuidedError("no such action")
    name, action = m.group(1), m.group(2)
    if action == "import":
        note = import_upload(app, name, content_type, raw)
    elif action == "label":
        note = label_one(app, name, form.get("id", ""), form.get("label", ""))
    elif action == "experiment":
        note = start_experiment(app, name)
    elif action == "try":
        out = try_model(app, name, form.get("text", ""))
        prob = out.get("probability")
        res = (f"<p>Answer: <b>{_esc(out['label'])}</b>"
               + (f" ({float(prob):.0%} sure)" if isinstance(prob, (int, float)) else "") + "</p>")
        return "html", project_page(app, app.token, name, result=res)
    elif action == "export":
        return "file", export_bytes(app, name)
    elif action == "live":
        note = make_live(app, name)
    elif action == "serve":
        note = start_api(app, name)
    elif action == "stop":
        note = stop_api(app, name)
    else:  # key
        token = issue_key(app, name)
        note = ("<div class='note ok'>Copy this key now. It will not be shown again: "
                f"<code>{_esc(token)}</code></div>")
    return "html", project_page(app, app.token, name, note)


def error_page(app, path: str, exc: Exception) -> str:
    msg = f"<div class='note'>{_esc(exc)}</div>"
    m = ROUTE.match(path)
    if m and m.group(1) in list_projects(app.root):
        return project_page(app, app.token, m.group(1), msg)
    return start_page(app, app.token, msg)
