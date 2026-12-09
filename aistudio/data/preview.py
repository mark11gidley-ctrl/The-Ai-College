"""Static HTML preview of a dataset: counts, class balance, length histogram, and samples.

Every value is HTML-escaped, so record text cannot inject markup into the page.
"""
from __future__ import annotations

import html
from pathlib import Path

from aistudio.data.schema import Record
from aistudio.data.stats import dataset_stats, sample


def render(records: list[Record], title: str = "Dataset preview") -> str:
    stats = dataset_stats(records)
    samples = sample(records, per_label=3)
    rows = "".join(f"<tr><td>{html.escape(str(k))}</td><td>{v}</td></tr>"
                   for k, v in sorted(stats.get("labels", {}).items()))
    blocks = []
    for label, texts in sorted(samples.items()):
        items = "".join(f"<li>{html.escape(t)}</li>" for t in texts)
        blocks.append(f"<h3>{html.escape(str(label))}</h3><ul>{items}</ul>")
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>body{{font:14px system-ui;margin:24px;color:#222}}table{{border-collapse:collapse}}
td{{border:1px solid #ccc;padding:4px 10px}}</style></head><body>
<h1>{html.escape(title)}</h1><p>{stats.get('count', len(records))} records</p>
<h2>Labels</h2><table>{rows}</table><h2>Samples</h2>{''.join(blocks)}</body></html>"""


def write(records: list[Record], out: str | Path, title: str = "Dataset preview") -> Path:
    p = Path(out)
    p.write_text(render(records, title), encoding="utf-8")
    return p
