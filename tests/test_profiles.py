import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from aistudio.bench import _mean_sd, bench_profile
from aistudio.profiles import (PROFILES, describe, estimate_memory_mb, get_profile, list_profiles, profile_hash,
                               resolve, train_profile)
from aistudio.presets import demo_records, get_preset

ROOT = Path(__file__).resolve().parents[1]


def test_general_profiles_exist_with_versions():
    assert set(PROFILES) == {"baseline-fast", "balanced", "balanced-v2", "thorough", "low-memory"}
    assert PROFILES["balanced-v2"].version == 2
    assert all(p.version == 1 for p in list_profiles() if p.name != "balanced-v2")


def test_balanced_matches_the_current_runconfig_defaults():
    from aistudio.config import RunConfig
    base = RunConfig().train
    cfg = resolve("balanced").train
    assert (cfg.ngram_max, cfg.n_features, cfg.batch_size, cfg.lr, cfg.epochs, cfg.patience) == \
        (base.ngram_max, base.n_features, base.batch_size, base.lr, base.epochs, base.patience)


def test_resolve_applies_overrides_and_validates():
    assert resolve("baseline-fast", {"lr": 0.1}).train.lr == 0.1
    with pytest.raises(Exception):
        resolve("balanced", {"lr": -1})  # RunConfig validation still applies


def test_thorough_declares_a_sweep_and_low_memory_does_not():
    assert get_profile("thorough").sweep_grid and get_profile("thorough").sweep_seeds == 3
    assert not get_profile("low-memory").sweep_grid


def test_thorough_excludes_three_grams_until_measured():
    assert get_profile("thorough").ngram_max == 2


def test_memory_estimate_scales_with_classes_and_features():
    small = estimate_memory_mb("low-memory", 12)
    big = estimate_memory_mb("balanced", 12)
    assert small < big
    assert estimate_memory_mb("balanced", 24) == pytest.approx(2 * big, rel=1e-3)


def test_profile_hash_is_stable_and_changes_with_values(monkeypatch):
    h = profile_hash("balanced")
    assert h == profile_hash("balanced") and len(h) == 16
    from dataclasses import replace
    monkeypatch.setitem(PROFILES, "balanced", replace(PROFILES["balanced"], lr=0.07))
    assert profile_hash("balanced") != h


def test_describe_includes_memory_when_classes_given():
    assert "memory_mb_estimate" in describe("balanced", n_classes=5)
    assert "memory_mb_estimate" not in describe("balanced")


def test_unknown_profile_is_a_clear_error():
    with pytest.raises(KeyError, match="choose from"):
        get_profile("nope")


def test_train_profile_end_to_end(tmp_path):
    root = tmp_path / "d.jsonl"
    recs = demo_records(get_preset("sentiment"), per_label=40)
    root.write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")
    out = train_profile("baseline-fast", root, tmp_path / "run")
    assert out["profile"] == "baseline-fast" and out["profile_version"] == 1 and out["steps"] > 0


def test_mean_and_sd_are_correct():
    m, sd = _mean_sd([0.8, 0.9, 1.0])
    assert m == pytest.approx(0.9) and sd == pytest.approx(0.1)
    assert _mean_sd([0.5]) == (0.5, 0.0)


def test_bench_is_deterministic_and_reports_spread(tmp_path):
    recs = demo_records(get_preset("sentiment"), per_label=60)
    data = tmp_path / "d.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")
    a = bench_profile("baseline-fast", data, seeds=(0, 1, 2))
    b = bench_profile("baseline-fast", data, seeds=(0, 1, 2))
    strip = lambda rows: [{k: v for k, v in r.items() if k != "seconds"} for r in rows]  # wall clock varies
    assert strip(a["runs"]) == strip(b["runs"])
    assert "test_accuracy_mean" not in a and a["test_reported"] is False


def test_bench_refuses_single_seed_from_cli(tmp_path):
    data = tmp_path / "d.jsonl"
    data.write_text(json.dumps({"id": "1", "text": "a b", "label": "x"}) + "\n", encoding="utf-8")
    out = subprocess.run([sys.executable, "-m", "aistudio", "bench", "--profile", "balanced", "--data", str(data),
                          "--seeds", "0"], capture_output=True, text=True, cwd=str(ROOT),
                         env={**os.environ, "PYTHONPATH": str(ROOT)})
    assert out.returncode == 1 and "at least 3 seeds" in out.stdout


def test_profiles_list_cli():
    out = subprocess.run([sys.executable, "-m", "aistudio", "profiles", "list"], capture_output=True, text=True,
                         cwd=str(ROOT), env={**os.environ, "PYTHONPATH": str(ROOT)})
    assert out.returncode == 0 and "baseline-fast" in out.stdout
