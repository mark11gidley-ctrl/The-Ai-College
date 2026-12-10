import json

import pytest

from aistudio import flow as F
from aistudio.config import default_config
from aistudio.data import Record, stratified_split
from aistudio.presets import demo_records, get_preset
from aistudio.registry import Registry
from aistudio.security.audit import AuditLog
from aistudio.train import train


def _data(tmp_path, labels_count=2, per_label=80, name="d.jsonl"):
    p = get_preset("sentiment")
    recs = demo_records(p, per_label=per_label)
    if labels_count == 2:
        recs = [r for r in recs if r["label"] in ("positive", "negative")]
    path = tmp_path / name
    path.write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")
    return path


def _cfg(**train):
    return default_config(name="t", train={"epochs": 3, "batch_size": 8, "n_features": 2 ** 12, **train})


def test_dry_run_writes_nothing(tmp_path):
    data = _data(tmp_path)
    p = F.plan(_cfg(), data)
    assert p.problems == [] and p.n_train > 0 and p.cost == 0.0
    assert not (tmp_path / "run").exists()


def test_plan_reports_bad_data_before_training(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"id": "1", "text": "", "label": "x"}) + "\n", encoding="utf-8")
    p = F.plan(_cfg(), bad)
    assert p.problems


def test_memory_guard_refuses_before_training(tmp_path):
    data = _data(tmp_path)
    big = default_config(name="t", train={"epochs": 3, "batch_size": 8, "n_features": 2 ** 20})  # ~33 MB estimate
    with pytest.raises(F.FlowRefused, match="max_memory_mb"):
        F.run(big, data, tmp_path / "run", max_memory_mb=1)
    assert not (tmp_path / "run" / "checkpoints").exists()


def test_guarded_run_reports_val_accuracy_and_test_only_when_asked(tmp_path):
    out = F.run(_cfg(), _data(tmp_path), tmp_path / "run")
    assert 0 <= out["val_accuracy"] <= 1
    assert "test_accuracy" not in out and out["plan"]["cost"] == 0.0
    out2 = F.run(_cfg(), _data(tmp_path), tmp_path / "run2", report_test=True)
    assert 0 <= out2["test_accuracy"] <= 1 and out2["test_reported"] is True


def test_warm_start_from_a_compatible_run_works(tmp_path):
    data = _data(tmp_path)
    F.run(_cfg(), data, tmp_path / "base")
    out = F.run(_cfg(epochs=1), data, tmp_path / "next", warm_start=tmp_path / "base")
    assert out["warm_started"] is True


def test_warm_start_refused_when_labels_differ(tmp_path):
    F.run(_cfg(), _data(tmp_path), tmp_path / "base")
    other = _data(tmp_path, labels_count=4, name="four.jsonl")
    from aistudio.train.checkpoint import CheckpointError
    with pytest.raises(CheckpointError, match="label set differs"):
        F.run(_cfg(), other, tmp_path / "next", warm_start=tmp_path / "base")


def test_warm_start_refused_when_featurizer_differs(tmp_path):
    data = _data(tmp_path)
    F.run(_cfg(), data, tmp_path / "base")
    from aistudio.train.checkpoint import CheckpointError
    with pytest.raises(CheckpointError, match="featurizer differs"):
        F.run(_cfg(ngram_max=1), data, tmp_path / "next", warm_start=tmp_path / "base")


def _registered(tmp_path, name, run_dir, acc):
    reg = Registry(tmp_path / "reg", audit=AuditLog(tmp_path / "audit.log"))
    reg.register(name, run_dir, license="MIT", author="tester")
    version = reg.models()[name]["versions"][-1]["version"]
    reg.attach_eval(name, version, {"metrics": {"accuracy": acc}, "suite_hash": "s", "metrics_version": 1})
    return reg, version


def test_promotion_blocked_on_regression_and_allowed_on_improvement(tmp_path):
    data = _data(tmp_path)
    F.run(_cfg(), data, tmp_path / "a")
    F.run(_cfg(epochs=1), data, tmp_path / "b")
    reg = Registry(tmp_path / "reg", audit=AuditLog(tmp_path / "audit.log"))
    reg.register("m", tmp_path / "a", license="MIT", author="t")
    reg.register("m", tmp_path / "b", license="MIT", author="t")
    v1, v2 = [v["version"] for v in reg.models()["m"]["versions"]]
    reg.attach_eval("m", v1, {"metrics": {"accuracy": 0.90}, "suite_hash": "s", "metrics_version": 1})
    reg.attach_eval("m", v2, {"metrics": {"accuracy": 0.80}, "suite_hash": "s", "metrics_version": 1})
    reg.promote("m", v1, actor="ops", reason="first")
    with pytest.raises(F.FlowRefused, match="regression"):
        F.promote(reg, "m", v2, actor="ops")
    reg.attach_eval("m", v2, {"metrics": {"accuracy": 0.95}, "suite_hash": "s", "metrics_version": 1})
    F.promote(reg, "m", v2, actor="ops")
    assert reg.production_version("m") == v2


def test_promotion_needs_an_eval_result(tmp_path):
    data = _data(tmp_path)
    F.run(_cfg(), data, tmp_path / "a")
    reg = Registry(tmp_path / "reg", audit=AuditLog(tmp_path / "audit.log"))
    reg.register("m", tmp_path / "a", license="MIT", author="t")
    v = reg.models()["m"]["versions"][-1]["version"]
    check = F.promotion_check(reg, "m", v)
    assert check["allowed"] is False and "no eval result" in check["reason"]
