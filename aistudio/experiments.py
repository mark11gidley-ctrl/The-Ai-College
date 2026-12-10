"""Experiment tables, exports, a holdout-verified leaderboard, and report notebooks.

The table is built on the existing Tracker (aistudio/tracking.py). The leaderboard only ranks runs
whose evaluation was done on the project's holdout suite AND whose model file still matches the hash
recorded in that evaluation. Anything else is listed as excluded, with the reason.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from aistudio.security.model_io import model_hash


def run_table(tracker, status: str | None = None, tag: str | None = None) -> list[dict]:
    return tracker.search(status=status, tag=tag)


def export_table(rows: list[dict], fmt: str, out: str | Path) -> int:
    p = Path(out)
    if fmt == "json":
        p.write_text(json.dumps(rows, indent=2, default=str), encoding="utf-8")
    elif fmt == "csv":
        cols = list(rows[0].keys()) if rows else []
        with p.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
    elif fmt == "markdown":
        if not rows:
            p.write_text("_no runs_\n", encoding="utf-8")
            return 0
        cols = list(rows[0].keys())
        lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        lines += ["| " + " | ".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + " |" for r in rows]
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        raise ValueError("fmt must be json, csv or markdown")
    return len(rows)


def leaderboard(run_dirs: list[str | Path], holdout_suite_hash: str, metric: str = "accuracy") -> dict:
    """Rank runs by a holdout metric. Only verified numbers are ranked; the rest are excluded with reasons."""
    ranked, excluded = [], []
    for rd in run_dirs:
        run = Path(rd)
        ev = run / "eval.json"
        if not ev.exists():
            excluded.append({"run": run.name, "reason": "no holdout evaluation (eval.json missing)"})
            continue
        data = json.loads(ev.read_text(encoding="utf-8"))
        if data.get("suite_hash") != holdout_suite_hash:
            excluded.append({"run": run.name, "reason": "evaluated on a different suite than the holdout"})
            continue
        if data.get("model_hash") != model_hash(run):
            excluded.append({"run": run.name, "reason": "model file changed since it was evaluated"})
            continue
        if not data.get("n"):
            excluded.append({"run": run.name, "reason": "evaluation has no scored examples"})
            continue
        value = data["metrics"].get(metric)
        if value is None:
            excluded.append({"run": run.name, "reason": f"metric '{metric}' not in evaluation"})
            continue
        ranked.append({"run": run.name, metric: value, "n": data["n"]})
    ranked.sort(key=lambda r: -r[metric])
    return {"metric": metric, "holdout_suite_hash": holdout_suite_hash, "ranked": ranked, "excluded": excluded}


def notebook_for_run(run_dir: str | Path, out: str | Path) -> Path:
    """Write an unexecuted Jupyter notebook that shows the run's config, curves and evaluation numbers."""
    run = Path(run_dir)
    result = json.loads((run / "result.json").read_text(encoding="utf-8"))
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8")) if (run / "config.json").exists() else {}
    ev = json.loads((run / "eval.json").read_text(encoding="utf-8")) if (run / "eval.json").exists() else None
    history = json.loads((run / "history.json").read_text(encoding="utf-8")) if (run / "history.json").exists() else []

    def md(text: str) -> dict:
        return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}

    def code(text: str) -> dict:
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                "source": text.splitlines(keepends=True)}

    cells = [
        md(f"# Run report: {run.name}\n\nStatus: {result.get('status')}. Steps: {result.get('steps')}. "
           f"Best validation loss: {result.get('best_val_loss')}. Data hash: `{result.get('data_hash')}`.\n"),
        md("## Config\n"),
        code("import json\nprint(json.dumps(" + json.dumps(cfg.get("config", {})) + ", indent=2))\n"),
        md("## Training curves\n\nThe history is embedded below, so this notebook runs without the run directory.\n"),
        code("import matplotlib.pyplot as plt\nhistory = " + json.dumps(history) + "\n"
             "epochs = [h['epoch'] for h in history]\n"
             "for k in ('train_loss', 'val_loss', 'val_accuracy'):\n"
             "    ys = [h.get(k) for h in history]\n"
             "    if any(y is not None for y in ys):\n"
             "        plt.plot(epochs, ys, label=k)\n"
             "plt.legend(); plt.xlabel('epoch'); plt.show()\n"),
        md("## Evaluation\n\n" + (
            "No holdout evaluation has been recorded for this run." if ev is None else
            f"Examples: {ev.get('n')}. Metrics: {json.dumps(ev.get('metrics', {}))}. "
            f"Suite hash: `{ev.get('suite_hash')}`.")),
    ]
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                       "language": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    p = Path(out)
    p.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    return p
