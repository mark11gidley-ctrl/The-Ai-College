import json
import os
import subprocess
import sys
from pathlib import Path

from aistudio.config import default_config
from aistudio.data import Record, stratified_split
from aistudio.train import train

ROOT = Path(__file__).resolve().parents[1]


def test_compare_two_runs_from_the_cli(tmp_path):
    recs = []
    for i in range(12):
        recs.append(Record(text=f"where is my parcel tracking {i}", label="tracking", id=f"t{i}"))
        recs.append(Record(text=f"return this jacket for refund {i}", label="returns", id=f"r{i}"))
    splits = stratified_split(recs, val=0.2, test=0.2, seed=0)
    for name, epochs in [("a", 5), ("b", 1)]:
        cfg = default_config(name=name, train={"epochs": epochs, "batch_size": 4, "lr": 0.2,
                                               "n_features": 2 ** 12, "seed": 1})
        train(cfg, splits, tmp_path / name, data_hash="x")
    data = tmp_path / "eval.jsonl"
    data.write_text("\n".join(json.dumps({"id": r.id, "text": r.text, "label": r.label}) for r in recs),
                    encoding="utf-8")
    out = subprocess.run(
        [sys.executable, "-m", "aistudio", "compare", str(tmp_path / "a"), str(tmp_path / "b"),
         str(data), "--audit", str(tmp_path / "audit.log")],
        capture_output=True, text=True, cwd=str(ROOT),
        env={**os.environ, "PYTHONPATH": str(ROOT)},
    )
    assert out.returncode == 0, out.stderr
    result = json.loads(out.stdout)
    assert result["n"] == len(recs)
    assert result["a_wins"] + result["b_wins"] + result["ties"] == len(recs)
