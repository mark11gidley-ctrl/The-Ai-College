"""Community site: turn this library's listing into a folder of static web pages (Phase 10).

The pages hold what `library list` and `library show` already show: names, authors, descriptions, labels,
licences, the verified score against its baseline, ratings and remix lineage, plus each model card. No
model files and no test data go in. The folder can be put on any web host; putting it online is the
owner's decision, so this command only writes files here. Every value is HTML-escaped and each page
forbids scripts with a Content-Security-Policy."""
from __future__ import annotations

import html
import json
import re
import time
from pathlib import Path

from aistudio.library.specialist import SpecialistError

MARKER = ".aicollege-site"
HEAD = ("<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<meta http-equiv='Content-Security-Policy' content=\"default-src 'none'; style-src 'unsafe-inline'; "
        "img-src 'self'; base-uri 'none'; form-action 'none'\">"
        "<meta name='referrer' content='no-referrer'>")
CSS = ("<style>body{font:16px/1.5 system-ui,sans-serif;margin:0 auto;max-width:960px;padding:24px;"
       "color:#1c2333}table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #dde;"
       "padding:8px;text-align:left;vertical-align:top}pre{white-space:pre-wrap;background:#f5f6fa;"
       "padding:16px;border-radius:8px}.mut{color:#667}a{color:#3953c4}</style>")


class SiteError(SpecialistError):
    pass


def _e(x) -> str:
    return html.escape("" if x is None else str(x), quote=True)


def _pct(x) -> str:
    return "" if x is None else f"{x:.0%}"


def _slug(i: int, ref: str) -> str:
    return f"{i:03d}-" + (re.sub(r"[^A-Za-z0-9._-]+", "-", ref).strip("-.")[:60] or "item") + ".html"


def build(root, out: str | Path, *, title: str = "Specialists from The Ai College") -> dict:
    from aistudio.library.catalogue import list_entries, show
    out = Path(out)
    if out.exists() and any(out.iterdir()) and not (out / MARKER).exists():
        raise SiteError(f"{out} has other files in it; choose an empty folder")
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.html"):  # a rebuild replaces only pages this command wrote
        old.unlink()
    rows = list_entries(root)
    pages = {r["ref"]: _slug(i, r["ref"]) for i, r in enumerate(rows, 1)}
    by_ref = {r["ref"]: r for r in rows}
    trs = []
    for r in rows:
        stars = f"{r['stars']:.1f} ({r['ratings']})" if r["stars"] is not None else "not rated"
        trs.append(f"<tr><td><a href='{pages[r['ref']]}'>{_e(r['name'])}</a> <span class='mut'>v{_e(r['version'])}"
                   f"</span><br><span class='mut'>{_e(r['description'])}</span></td><td>{_e(r['author'])}</td>"
                   f"<td>{_e(', '.join(r['labels']))}</td><td>{_pct(r['verified_accuracy'])} "
                   f"<span class='mut'>vs {_pct(r['baseline'])}</span></td><td>{_e(r['licence'])}</td>"
                   f"<td>{_e(stars)}</td></tr>")
    stamp = time.strftime("%Y-%m-%d", time.gmtime())
    index = (f"{HEAD}<title>{_e(title)}</title>{CSS}</head><body><h1>{_e(title)}</h1>"
             f"<p class='mut'>{len(rows)} specialist(s). Each score was measured on its own test set when it "
             f"was published. Updated {stamp}.</p>"
             "<table><tr><th>Specialist</th><th>Author</th><th>Labels</th><th>Verified score</th>"
             f"<th>Licence</th><th>Rating</th></tr>{''.join(trs)}</table>"
             + ("" if rows else "<p>Nothing is listed yet.</p>") + "</body></html>")
    (out / "index.html").write_text(index, encoding="utf-8")
    for r in rows:
        d = show(root, r["ref"])
        parent = d.get("forked_from")
        lineage = ""
        if parent:
            link = f"<a href='{pages[parent]}'>{_e(parent)}</a>" if parent in by_ref else _e(parent)
            lineage = f"<p>Remixed from {link}.</p>"
        body = (f"{HEAD}<title>{_e(d['name'])} - {_e(title)}</title>{CSS}</head><body>"
                f"<p><a href='index.html'>All specialists</a></p><h1>{_e(d['name'])}</h1>"
                f"<p>{_e(d['description'])}</p><table>"
                f"<tr><th>Version</th><td>{_e(d['version'])}</td></tr>"
                f"<tr><th>Author</th><td>{_e(d['author'])}</td></tr>"
                f"<tr><th>Labels</th><td>{_e(', '.join(d['labels']))}</td></tr>"
                f"<tr><th>Licence</th><td>{_e(d['licence'])} {_e(d.get('licence_note') or '')}</td></tr>"
                f"<tr><th>Verified score</th><td>{_pct(r['verified_accuracy'])} on {_e(r['test_examples'])} "
                f"test examples, against a baseline of {_pct(r['baseline'])}</td></tr>"
                f"<tr><th>Library reference</th><td><code>{_e(d['ref'])}</code></td></tr></table>{lineage}"
                f"<h2>Model card</h2><pre>{_e(d['model_card'] or 'No model card.')}</pre></body></html>")
        (out / pages[r["ref"]]).write_text(body, encoding="utf-8")
    (out / "index.json").write_text(json.dumps({"format": "aicollege-library-index/1", "entries": rows},
                                               indent=2), encoding="utf-8")
    (out / MARKER).write_text("written by aistudio library site\n", encoding="utf-8")
    return {"folder": str(out), "pages": len(rows) + 1}
