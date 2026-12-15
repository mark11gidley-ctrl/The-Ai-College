"""The Scorecard page in the Studio: pick a scorecard and read its side-by-side report and verdict.

Scoring is done with `aistudio scorecard add` (see docs/scorecard.md), because a big model can take hours
over a full test set; this page only reads what has been scored.
"""
from __future__ import annotations

import html

from aistudio.scorecard import core, render
from aistudio.security.rbac import PermissionDenied, require


def _esc(x) -> str:
    return html.escape(str(x), quote=True)


def scorecard_page(app, name: str = "") -> str:
    try:
        require("eval", user=app.user, roles_file=app.roles, audit=app.audit, target="ui:scorecard")
    except PermissionDenied as exc:
        return app.page("Scorecard", f"<div class='note'>{_esc(exc)}</div>", "/scorecard")
    cards = core.names(app.root)
    if not cards:
        body = ("<div class='card'><p>A scorecard puts your small models, the router's team and a big model side "
                "by side on the same test questions, and says whether the small setup matched the big one.</p>"
                "<p class='mut'>Start one with <code>aistudio scorecard new banking77 test.jsonl</code>, then add "
                "contestants with <code>aistudio scorecard add</code>. See docs/scorecard.md.</p></div>")
        return app.page("Scorecard", body, "/scorecard")
    name = name if name in cards else cards[0]
    links = " ".join(f"<a class='pill{' on' if c == name else ''}' href='/scorecard?name={_esc(c)}'>{_esc(c)}</a>"
                     for c in cards)
    try:
        rep = core.build(app.root, name)
    except (core.ScorecardError, OSError, ValueError, KeyError) as exc:
        return app.page("Scorecard", f"<div class='card'>{links}</div><div class='note'>{_esc(exc)}</div>",
                        "/scorecard")
    note = f"<p class='mut'>{_esc(rep['note'])}</p>" if rep.get("note") else ""
    return app.page("Scorecard", f"<div class='card'>{links}{note}</div>{render.html_fragment(rep)}", "/scorecard")
