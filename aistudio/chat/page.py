"""The Chat page in the Studio: ask two local models the same question side by side, and run a test set
on both to see whether a fine-tuned model beats its base.

Models come from the Ollama app on this computer. Test sets live in `<project>/chat/tests/*.jsonl`
(the format is in `aistudio.chat.evalset`); results are saved to `<project>/chat/results/`.
"""
from __future__ import annotations

import html
import json
import threading
import time
from pathlib import Path
from typing import Any

from aistudio.chat import evalset
from aistudio.chat.dataset import ChatDataError
from aistudio.chat.ollama import Ollama, OllamaError
from aistudio.security.rbac import PermissionDenied, require

MAX_PROMPT = 8000


class ChatPageError(RuntimeError):
    pass


def _esc(x: Any) -> str:
    return html.escape(str(x), quote=True)


def client(app) -> Ollama:
    c = getattr(app, "ollama", None)
    if c is None:
        c = Ollama()
        app.ollama = c
    return c


def _need(app, permission: str, target: str) -> None:
    try:
        require(permission, user=app.user, roles_file=app.roles, audit=app.audit, target=target)
    except PermissionDenied as exc:
        raise ChatPageError(str(exc)) from exc


def tests_dir(app) -> Path:
    return Path(app.root) / "chat" / "tests"


def test_sets(app) -> list[str]:
    d = tests_dir(app)
    return sorted(p.name for p in d.glob("*.jsonl")) if d.is_dir() else []


def _test_path(app, name: str) -> Path:
    if name not in test_sets(app):
        raise ChatPageError("choose a test set from the list")
    return tests_dir(app) / name


def ask_both(app, a: str, b: str, prompt: str, system: str = "") -> list[dict]:
    _need(app, "classify", "ui:chat")
    prompt = prompt.strip()
    if not prompt:
        raise ChatPageError("type a question first")
    if len(prompt) > MAX_PROMPT or len(system) > MAX_PROMPT:
        raise ChatPageError(f"keep the question and system prompt under {MAX_PROMPT} characters")
    c = client(app)
    known = c.models()
    out = []
    for m in (a, b):
        if not m:
            continue
        if m not in known:
            raise ChatPageError(f"{m} is not one of the models in Ollama")
        t0 = time.monotonic()
        try:
            text, err = c.ask(m, prompt, system=system), ""
        except OllamaError as exc:
            text, err = "", str(exc)
        out.append({"model": m, "answer": text, "error": err, "seconds": round(time.monotonic() - t0, 1)})
    if not out:
        raise ChatPageError("choose at least one model")
    app.audit.append(app.user, "chat.ask", "ui:chat", {"models": [o["model"] for o in out], "chars": len(prompt)})
    return out


def start_test(app, a: str, b: str, test_name: str, judge: str = "") -> str:
    _need(app, "eval", f"ui:chat-test:{test_name}")
    path = _test_path(app, test_name)
    try:
        items = evalset.load(path)
    except ChatDataError as exc:
        raise ChatPageError(str(exc)) from exc
    c = client(app)
    known = c.models()
    for m in (a, b, judge):
        if m and m not in known:
            raise ChatPageError(f"{m} is not one of the models in Ollama")
    if not a or not b or a == b:
        raise ChatPageError("choose two different models to compare")
    jid = f"chat-{test_name}"
    with app.lock:
        if app.jobs.get(jid, {}).get("status") == "running":
            raise ChatPageError("that test set is already running")
        app.jobs[jid] = {"run": test_name, "status": "running", "detail": f"{a} vs {b}", "started": time.time()}
    app.audit.append(app.user, "chat.test", f"ui:{test_name}", {"a": a, "b": b, "judge": judge or None})

    def work():
        try:
            jg = c.generator(judge) if judge else None
            ra = evalset.run(items, c.generator(a), judge=jg, judge_name=judge, model_name=a)
            rb = evalset.run(items, c.generator(b), judge=jg, judge_name=judge, model_name=b)
            cmp = evalset.compare(ra, rb)
            out = Path(app.root) / "chat" / "results" / f"{Path(test_name).stem}-{time.strftime('%Y%m%d-%H%M%S')}.json"
            evalset.save({"test_set": test_name, "a": ra, "b": rb, "comparison": cmp}, out)
            upd = {"status": "done", "detail": cmp["verdict"], "result": out.name}
        except Exception as exc:  # noqa: BLE001 - shown on the page
            upd = {"status": "failed", "detail": f"{type(exc).__name__}: {str(exc)[:300]}"}
        with app.lock:
            app.jobs[jid].update(upd)

    threading.Thread(target=work, daemon=True).start()
    return f"Testing {a} against {b} on {test_name}. Reload this page to see the result."


def latest_results(app, n: int = 5) -> list[dict]:
    d = Path(app.root) / "chat" / "results"
    out = []
    for p in sorted(d.glob("*.json"), reverse=True)[:n] if d.is_dir() else []:
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
            out.append({"file": p.name, "test_set": r["test_set"], "a": r["a"]["model"], "b": r["b"]["model"],
                        "a_rate": r["a"]["pass_rate"], "b_rate": r["b"]["pass_rate"],
                        "verdict": r["comparison"]["verdict"]})
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return out


def _select(name: str, models: list[str], chosen: str, blank: str = "") -> str:
    opts = ([f"<option value=''>{_esc(blank)}</option>"] if blank else []) + [
        f"<option {'selected' if m == chosen else ''}>{_esc(m)}</option>" for m in models]
    return f"<select name='{name}'>{''.join(opts)}</select>"


def _rate(x) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def chat_page(app, token: str, *, a: str = "", b: str = "", prompt: str = "", system: str = "",
              answers: list[dict] | None = None, msg: str = "") -> str:
    c = client(app)
    try:
        models = c.models()
        down = ""
    except OllamaError as exc:
        models, down = [], str(exc)
    if down:
        body = (f"{msg}<div class='card'><p>{_esc(down)}</p><p class='mut'>The Chat page uses the Ollama app on this "
                "computer. Install it from ollama.com, start it, then pull a small model, for example "
                "<code>ollama pull qwen2.5:1.5b</code>, and reload this page.</p></div>")
        return app.page("Chat", body, "/chat")
    if not models:
        body = (f"{msg}<div class='card'><p>Ollama is running but has no models yet.</p><p class='mut'>Pull one, "
                "for example <code>ollama pull qwen2.5:1.5b</code>, and reload this page.</p></div>")
        return app.page("Chat", body, "/chat")
    a = a or models[0]
    b = b if b or len(models) < 2 else models[1]
    csrf = f"<input type='hidden' name='csrf' value='{_esc(token)}'>"
    ask = (f"<form class='card form' method='post' action='/chat'>{csrf}"
           f"<label>Model A {_select('a', models, a)}</label><label>Model B {_select('b', models, b, 'none')}</label>"
           f"<label>System prompt (optional)<textarea name='system' rows='2'>{_esc(system)}</textarea></label>"
           f"<label>Question<textarea name='prompt' rows='4' required>{_esc(prompt)}</textarea></label>"
           "<button class='btn'>Ask both</button></form>")
    out = ""
    if answers:
        cols = "".join(
            f"<div class='card'><h3>{_esc(r['model'])} <span class='mut small'>{r['seconds']} s</span></h3>"
            + (f"<div class='note'>{_esc(r['error'])}</div>" if r["error"] else f"<blockquote>{_esc(r['answer'])}</blockquote>")
            + "</div>" for r in answers)
        out = f"<div class='grid2'>{cols}</div>"
    sets = test_sets(app)
    if sets:
        test = (f"<form class='card form' method='post' action='/chat/test'>{csrf}<h3>Run a test set on both</h3>"
                f"<label>Test set {_select('test', sets, '')}</label>"
                f"<label>Model A {_select('a', models, a)}</label><label>Model B {_select('b', models, b)}</label>"
                f"<label>Judge model for open answers (optional) {_select('judge', models, '', 'no judge')}</label>"
                "<button class='btn ghost'>Run test</button></form>")
    else:
        test = ("<div class='card'><h3>Test sets</h3><p class='mut'>Put a test set in <code>chat/tests/</code> "
                "(one question per line, with a checkable answer) to compare a fine-tuned model with its base. "
                "See docs/chat-specialists.md.</p></div>")
    with app.lock:
        jobs = [j for k, j in app.jobs.items() if k.startswith("chat-")]
    running = "".join(f"<p class='mut'>{_esc(j['run'])}: {_esc(j['status'])}, {_esc(j['detail'])}</p>" for j in jobs[-3:])
    rows = "".join(f"<tr><td>{_esc(r['test_set'])}</td><td>{_esc(r['a'])} {_rate(r['a_rate'])}</td>"
                   f"<td>{_esc(r['b'])} {_rate(r['b_rate'])}</td><td>{_esc(r['verdict'])}</td></tr>"
                   for r in latest_results(app))
    results = (f"<div class='card'><h3>Recent test results</h3><table><tr><th>Test set</th><th>A</th><th>B</th>"
               f"<th>Verdict</th></tr>{rows}</table></div>") if rows else ""
    return app.page("Chat", f"{msg}{ask}{out}{test}{running}{results}", "/chat")


def handle_post(app, path: str, form: dict[str, str]) -> str:
    g = lambda k: form.get(k, "")  # noqa: E731
    try:
        if path == "/chat":
            ans = ask_both(app, g("a"), g("b"), g("prompt"), g("system"))
            return chat_page(app, app.token, a=g("a"), b=g("b"), prompt=g("prompt"), system=g("system"), answers=ans)
        if path == "/chat/test":
            note = start_test(app, g("a"), g("b"), g("test"), g("judge"))
            return chat_page(app, app.token, a=g("a"), b=g("b"), msg=f"<div class='note'>{_esc(note)}</div>")
    except (ChatPageError, OllamaError) as exc:
        return chat_page(app, app.token, a=g("a"), b=g("b"), prompt=g("prompt"), system=g("system"),
                         msg=f"<div class='note'>{_esc(exc)}</div>")
    raise ChatPageError("no such action")
