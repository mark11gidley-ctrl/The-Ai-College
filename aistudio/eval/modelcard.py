"""Model cards exported as Markdown and HTML, generated from the evaluation numbers of a run."""
from __future__ import annotations

import html
import json
from pathlib import Path


def card_data(run_dir: str | Path, eval_result: dict) -> dict:
    run = Path(run_dir)
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    return {"run": run.name, "labels": eval_result.get("labels", []), "n": eval_result.get("n"),
            "metrics": eval_result.get("metrics", {}), "model_hash": eval_result.get("model_hash"),
            "suite_hash": eval_result.get("suite_hash"), "confusion": eval_result.get("confusion", []),
            "config_name": cfg.get("config", {}).get("name", run.name),
            "limitations": ["Evaluated only on the suite named by suite_hash.",
                            "Classifier scores are not calibrated unless a calibration report says so.",
                            "Results do not transfer to inputs unlike the evaluation data."]}


def to_markdown(d: dict) -> str:
    m = d["metrics"]
    lines = [f"# Model card: {d['config_name']}", "", f"- Labels: {', '.join(d['labels'])}",
             f"- Evaluated examples: {d['n']}", f"- Model hash: `{d['model_hash']}`",
             f"- Suite hash: `{d['suite_hash']}`", "", "## Metrics", "",
             f"- Accuracy: {m.get('accuracy')}", f"- Macro F1: {m.get('macro_f1')}",
             f"- Mean NLL: {m.get('nll')}", "", "## Limitations", ""]
    lines += [f"- {x}" for x in d["limitations"]]
    return "\n".join(lines) + "\n"


def to_html(d: dict) -> str:
    e = html.escape
    m = d["metrics"]
    rows = "".join(f"<li>{e(x)}</li>" for x in d["limitations"])
    return (f"<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
            f"<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src 'unsafe-inline'\">"
            f"<title>Model card: {e(d['config_name'])}</title></head><body>"
            f"<h1>Model card: {e(d['config_name'])}</h1>"
            f"<p>Labels: {e(', '.join(d['labels']))}</p><p>Examples: {e(str(d['n']))}</p>"
            f"<p>Model hash: <code>{e(str(d['model_hash']))}</code></p>"
            f"<p>Suite hash: <code>{e(str(d['suite_hash']))}</code></p>"
            f"<h2>Metrics</h2><ul><li>Accuracy: {e(str(m.get('accuracy')))}</li>"
            f"<li>Macro F1: {e(str(m.get('macro_f1')))}</li></ul>"
            f"<h2>Limitations</h2><ul>{rows}</ul></body></html>")


def export(run_dir: str | Path, eval_result: dict, out_dir: str | Path) -> tuple[Path, Path]:
    d = card_data(run_dir, eval_result)
    o = Path(out_dir)
    o.mkdir(parents=True, exist_ok=True)
    md, hp = o / "model_card.md", o / "model_card.html"
    md.write_text(to_markdown(d), encoding="utf-8")
    hp.write_text(to_html(d), encoding="utf-8")
    return md, hp
