"""The Router page in the Studio: see the team, ask it a question, and see which specialist answered and why.

The team is set up with `aistudio router` (see docs/router.md); this page only reads it and asks it.
"""
from __future__ import annotations

import html
from typing import Any

from aistudio.chat.ollama import OllamaError
from aistudio.router import core
from aistudio.security.rbac import PermissionDenied, require


class RouterPageError(RuntimeError):
    pass


def _esc(x: Any) -> str:
    return html.escape(str(x), quote=True)


def _need(app, permission: str, target: str) -> None:
    try:
        require(permission, user=app.user, roles_file=app.roles, audit=app.audit, target=target)
    except PermissionDenied as exc:
        raise RouterPageError(str(exc)) from exc


def _client(app):
    from aistudio.chat.page import client
    return client(app)


def ask(app, text: str) -> dict:
    _need(app, "classify", "ui:router")
    text = (text or "").strip()
    if not text:
        raise RouterPageError("type a question first")
    router = core.Router(core.load(app.root), app.root, client=_client(app))
    res = router.route(text)
    app.audit.append(app.user, "router.ask", "ui:router",
                     {"specialist": res["specialist"], "answered_by": res["answered_by"], "chars": len(text)})
    return res


def _team_html(cfg: dict) -> str:
    rows = ""
    for s in cfg["specialists"]:
        kind = f"text run <code>{_esc(s['run'])}</code>" if "run" in s else f"chat model {_esc(s['ollama'])}"
        need = f"{s['min_confidence']:.2f}" if "run" in s else "n/a"
        rows += (f"<tr><td>{_esc(s['name'])}</td><td>{kind}</td><td>{need}</td>"
                 f"<td>{_esc(s.get('about', ''))}</td></tr>")
    gate = cfg.get("gate")
    fb = cfg.get("fallback")
    picks = (f"A gate (<code>{_esc(gate['run'])}</code>) picks the specialist, and sends questions it is "
             f"less than {gate['min_confidence']:.2f} sure about to the fallback." if gate else
             "No gate: the most confident text specialist answers.")
    backup = (f"Unsure questions go to <b>{_esc(fb['ollama'])}</b> in Ollama." if fb else
              "No fallback model: unsure answers are kept and marked unsure.")
    return (f"<div class='card'><h3>Team</h3><table><tr><th>Specialist</th><th>Model</th><th>Answers when at "
            f"least this sure</th><th>About</th></tr>{rows}</table><p class='mut'>{picks} {backup}</p></div>")


def _result_html(res: dict) -> str:
    who = res["answered_by"] or "nobody"
    if res["kind"] == "label":
        answer = f"<p class='big'>{_esc(res['answer'] or 'no clear answer')}</p>"
    elif res["kind"] == "answer":
        answer = f"<blockquote>{_esc(res['answer'])}</blockquote>"
    else:
        answer = "<p>No answer.</p>"
    facts = [f"Routed to: {_esc(res['specialist'] or 'no specialist')} ({_esc(res['chosen_by'])})",
             f"Answered by: {_esc(who)}"]
    if res.get("confidence") is not None:
        facts.append(f"Specialist's confidence: {res['confidence']:.2f}")
    if res.get("reason"):
        facts.append(f"Why: {_esc(res['reason'])}")
    if res.get("unsure"):
        facts.append("Marked unsure")
    if res.get("fallback_error"):
        facts.append(f"Fallback problem: {_esc(res['fallback_error'])}")
    return (f"<div class='card'><h3>Answer</h3>{answer}<ul>"
            + "".join(f"<li>{f}</li>" for f in facts) + f"</ul><p class='mut small'>{res['seconds']} s</p></div>")


def router_page(app, token: str, *, text: str = "", result: dict | None = None, msg: str = "") -> str:
    try:
        cfg = core.load(app.root)
        problems = core.notes(app.root, cfg)
    except (core.RouterError, OSError, ValueError, KeyError) as exc:
        return app.page("Router", f"<div class='note'>{_esc(exc)}</div>", "/route")
    if not cfg["specialists"]:
        body = (f"{msg}<div class='card'><p>The router sends each question to the specialist that fits it, and "
                "hands questions no specialist is sure about to a bigger model in Ollama.</p><p class='mut'>Set up "
                "a team first, for example <code>aistudio router add banking --run runs/banking</code> and "
                "<code>aistudio router fallback --ollama qwen2.5:14b</code>. See docs/router.md.</p></div>")
        return app.page("Router", body, "/route")
    warn = "".join(f"<div class='note'>{_esc(n)}</div>" for n in problems)
    csrf = f"<input type='hidden' name='csrf' value='{_esc(token)}'>"
    form = (f"<form class='card form' method='post' action='/route'>{csrf}"
            f"<label>Question<textarea name='text' rows='3' required>{_esc(text)}</textarea></label>"
            "<button class='btn'>Ask the team</button></form>")
    out = _result_html(result) if result else ""
    return app.page("Router", f"{msg}{warn}{_team_html(cfg)}{form}{out}", "/route")


def handle_post(app, path: str, form: dict[str, str]) -> str:
    if path != "/route":
        raise RouterPageError("no such action")
    text = form.get("text", "")
    try:
        return router_page(app, app.token, text=text, result=ask(app, text))
    except (RouterPageError, core.RouterError, OllamaError) as exc:
        return router_page(app, app.token, text=text, msg=f"<div class='note'>{_esc(exc)}</div>")
