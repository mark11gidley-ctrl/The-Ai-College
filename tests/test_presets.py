import json
import subprocess
import sys
from pathlib import Path

import pytest

from aistudio.presets import PRESETS, demo_records, get_preset, list_presets, preset_config, scaffold, train_preset
from aistudio.train.optim import SpikeDetector

ROOT = Path(__file__).resolve().parents[1]


def test_every_preset_has_labels_and_demo_data_in_its_label_set():
    assert len(list_presets()) >= 6
    for p in list_presets():
        assert len(p.labels) >= 2
        recs = demo_records(p, per_label=5)
        assert {r["label"] for r in recs} <= set(p.labels)
        assert len(recs) == 5 * len(p.labels)


def test_preset_config_applies_the_tuned_training_settings():
    cfg = preset_config("sentiment")
    assert cfg.train.lr == 0.05 and cfg.train.batch_size == 16 and cfg.train.ngram_max == 2


def test_unknown_preset_is_a_clear_error():
    with pytest.raises(KeyError):
        get_preset("nope")


def test_scaffold_refuses_to_overwrite(tmp_path):
    scaffold("sentiment", tmp_path / "s", per_label=3)
    assert (tmp_path / "s" / "config.json").exists()
    with pytest.raises(FileExistsError):
        scaffold("sentiment", tmp_path / "s", per_label=3)


def test_train_preset_end_to_end_and_rejects_foreign_labels(tmp_path):
    root = scaffold("sentiment", tmp_path / "s", per_label=60)
    out = train_preset("sentiment", root / "data.jsonl", tmp_path / "run")
    assert out["labels"] == get_preset("sentiment").labels
    assert out["steps"] > 0
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"id": "x", "text": "hello there", "label": "spam"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not in preset"):
        train_preset("sentiment", bad, tmp_path / "run2")


def test_cli_lists_presets():
    out = subprocess.run([sys.executable, "-m", "aistudio", "presets", "list"], capture_output=True,
                         text=True, cwd=str(ROOT), env={**__import__("os").environ, "PYTHONPATH": str(ROOT)})
    assert out.returncode == 0 and "support-triage" in out.stdout


def test_one_noisy_batch_does_not_pause_when_sustain_is_three():
    d = SpikeDetector(factor=4.0, warmup=2, sustain=3)
    for s in range(5):
        assert d.check(s, 0.15, 1.0) is None
    assert d.check(5, 0.95, 1.0) is None          # one bad batch
    assert d.check(6, 0.15, 1.0) is None          # back to normal resets the streak
    assert d.check(7, 0.95, 1.0) is None
    assert d.check(8, 0.95, 1.0) is None
    assert "loss" in d.check(9, 0.95, 1.0)        # three in a row
    assert d.check(10, float("nan"), 1.0) is not None  # non-finite never waits
