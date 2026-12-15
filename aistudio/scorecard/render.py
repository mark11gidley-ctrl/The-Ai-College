"""The scorecard report as Markdown or HTML. Both are built from `core.report`'s dictionary."""
from __future__ import annotations

import html

from aistudio.scorecard.core import STATUS_WORDS, _points


def human_bytes(n: int | None) -> str:
    if not n:
        return "n/a"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return "n/a"


def human_count(n: int | None) -> str:
    if not n:
        return ""
    for div, unit in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if n >= div:
            return f"{n / div:.1f}{unit}"
    return str(n)


def _speed(r: dict) -> str:
    q = r["questions_per_second"]
    if q is None:
        return "n/a"
    text = f"{q:,.0f}" if q >= 100 else f"{q:.1f}" if q >= 1 else f"{q:.2f}"
    return text + (" (est.)" if r.get("speed_note") else "")


def _vs(r: dict) -> str:
    v = r.get("vs_reference")
    if not v:
        return ""
    if v["status"] == "reference":
        return STATUS_WORDS["reference"]
    lo, hi = v["range_points"]
    out = f"{v['points']:+.1f} pts ({lo:+.1f} to {hi:+.1f}), {STATUS_WORDS[v['status']]}"
    if v.get("times_faster"):
        out += f", {v['times_faster']:g}x as fast"
    return out


def _size(r: dict) -> str:
    s = human_bytes(r["size_bytes"])
    p = human_count(r.get("parameters"))
    return f"{s} ({p} weights)" if p else s


def _share(r: dict) -> str:
    return "" if r.get("fallback_share") is None else f"{r['fallback_share'] * 100:.0f}%"


COLUMNS = ("Step", "Contestant", "Macro-F1 (95% range)", "Accuracy", "Against the big model", "Questions/s",
           "Size", "Memory", "Sent to big model")


def table_rows(rep: dict) -> list[list[str]]:
    rows = []
    for r in rep["contestants"]:
        lo, hi = r["macro_f1_range"]
        rows.append(["" if r["step"] is None else str(r["step"]), r["label"],
                     f"{r['macro_f1'] * 100:.1f} ({lo * 100:.1f} to {hi * 100:.1f})", f"{r['accuracy'] * 100:.1f}%",
                     _vs(r), _speed(r), _size(r), human_bytes(r["memory_bytes"]), _share(r)])
    return rows


def _intro(rep: dict) -> str:
    ts = rep["test_set"]
    return (f"Test set: {ts['file']}, {ts['questions']} questions, {ts['labels']} labels. Every contestant answered "
            f"the same questions. Matching means at most {_points(rep['margin_points'])} of macro-F1 behind the "
            f"big model even at the low end of a 95% range from {rep['resamples']:,} resamples of the test set. "
            f"The speed goal is {rep['speed_goal']:g} times as fast.")


def _md_cell(x: str) -> str:
    return str(x).replace("|", "\\|").replace("\n", " ")


def markdown(rep: dict) -> str:
    out = [f"# Scorecard: {rep['scorecard']}", ""]
    if rep.get("note"):
        out += [rep["note"], ""]
    out += [f"**Verdict:** {rep['verdict']['text']}", "", _intro(rep), ""]
    if rep["contestants"]:
        out += ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
        out += ["| " + " | ".join(_md_cell(c) for c in row) + " |" for row in table_rows(rep)]
        out += ["", "Macro-F1 and accuracy are percentages. Speeds marked (est.) come from per-question times "
                "while the router's big model was also answering every question for the comparison.", ""]
    gaps = rep.get("biggest_gaps") or {}
    if gaps.get("labels"):
        out += [f"## Labels where {gaps['contestant']} trails {rep['reference']} most", "",
                "| Label | Its F1 | Big model's F1 | Gap (points) |", "|---|---|---|---|"]
        out += [f"| {_md_cell(g['label'])} | {g['f1']:.2f} | {g['reference_f1']:.2f} | {g['gap_points']:+.1f} |"
                for g in gaps["labels"]]
        out.append("")
    if rep["contestants"]:
        names = [r["label"] for r in rep["contestants"]]
        out += ["## Each label's F1", "", "| Label | Questions | " + " | ".join(_md_cell(x) for x in names) + " |",
                "|" + "---|" * (len(names) + 2)]
        for lab, scores in rep["per_label_f1"].items():
            out.append(f"| {_md_cell(lab)} | {rep['support'][lab]} | "
                       + " | ".join(f"{scores[x]:.2f}" for x in names) + " |")
        out.append("")
    if rep["warnings"]:
        out += ["## Worth knowing", ""] + [f"- {w}" for w in rep["warnings"]] + [""]
    if rep["not_finished"]:
        out += ["## Not finished", ""] + [f"- {w['label']}: {w['scored']} questions scored; carry on with "
                                          "`--resume`" for w in rep["not_finished"]] + [""]
    return "\n".join(out)


def _e(x) -> str:
    return html.escape(str(x), quote=True)


def html_fragment(rep: dict) -> str:
    """The report as HTML for the Studio page or a standalone file. Every value is escaped."""
    v = rep["verdict"]
    tone = {"yes": "ok", "yes, as a team": "ok", "no": "bad"}.get(v["answer"], "")
    parts = [f"<div class='card'><h3>Verdict</h3><p class='big {tone}'>{_e(v['text'])}</p>"
             f"<p class='mut'>{_e(_intro(rep))}</p></div>"]
    if rep["contestants"]:
        head = "".join(f"<th>{_e(c)}</th>" for c in COLUMNS)
        body = "".join("<tr>" + "".join(f"<td>{_e(c)}</td>" for c in row) + "</tr>" for row in table_rows(rep))
        parts.append(f"<div class='card'><h3>Side by side</h3><table><tr>{head}</tr>{body}</table>"
                     "<p class='mut small'>Macro-F1 and accuracy are percentages. (est.) speeds are estimates from "
                     "per-question times.</p></div>")
    gaps = rep.get("biggest_gaps") or {}
    if gaps.get("labels"):
        rows = "".join(f"<tr><td>{_e(g['label'])}</td><td>{g['f1']:.2f}</td><td>{g['reference_f1']:.2f}</td>"
                       f"<td>{g['gap_points']:+.1f}</td></tr>" for g in gaps["labels"])
        parts.append(f"<div class='card'><h3>Labels where {_e(gaps['contestant'])} trails most</h3><table><tr>"
                     f"<th>Label</th><th>Its F1</th><th>Big model's F1</th><th>Gap (points)</th></tr>{rows}</table></div>")
    if rep["contestants"]:
        names = [r["label"] for r in rep["contestants"]]
        head = "<th>Label</th><th>Questions</th>" + "".join(f"<th>{_e(x)}</th>" for x in names)
        rows = "".join(f"<tr><td>{_e(lab)}</td><td>{rep['support'][lab]}</td>"
                       + "".join(f"<td>{s[x]:.2f}</td>" for x in names) + "</tr>"
                       for lab, s in rep["per_label_f1"].items())
        parts.append(f"<div class='card'><details><summary>Each label's F1</summary><table><tr>{head}</tr>{rows}"
                     "</table></details></div>")
    notes = list(rep["warnings"]) + [f"{w['label']}: {w['scored']} questions scored so far; carry on with --resume."
                                     for w in rep["not_finished"]]
    if notes:
        parts.append("<div class='card'><h3>Worth knowing</h3><ul>" + "".join(f"<li>{_e(n)}</li>" for n in notes)
                     + "</ul></div>")
    return "".join(parts)


def html_page(rep: dict) -> str:
    style = ("body{font-family:system-ui,sans-serif;max-width:1100px;margin:2em auto;padding:0 1em}"
             "table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:4px 8px;text-align:left}"
             ".mut{color:#555}.small{font-size:.9em}.big{font-size:1.15em}.ok{color:#126b2f}.bad{color:#9b1c1c}")
    return (f"<!doctype html><meta charset='utf-8'><title>Scorecard: {_e(rep['scorecard'])}</title>"
            f"<style>{style}</style><h1>Scorecard: {_e(rep['scorecard'])}</h1>{html_fragment(rep)}")
