"""Workstream 5: regression sets, safety suites, fairness slices, judge runs, model cards."""
import json

import pytest

from aistudio.cli import main
from aistudio.config import default_config
from aistudio.data import Record, stratified_split
from aistudio.eval import compare, fairness, judge_run, modelcard, regression, safety_suite
from aistudio.presets import demo_records, get_preset
from aistudio.train import train


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    d = tmp_path_factory.mktemp("ws5")
    recs = [Record(text=r["text"], label=r["label"], id=r["id"]) for r in demo_records(get_preset("sentiment"), 90)]
    splits = stratified_split(recs, val=0.2, test=0.2, seed=0)
    cfg = default_config(name="ws5", train={"epochs": 3, "batch_size": 8, "n_features": 2 ** 12})
    train(cfg, splits, d / "run", data_hash="ws5")
    return d / "run", recs


# ---- regression sets ----------------------------------------------------------
def test_add_case_and_refuse_duplicates(tmp_path):
    assert regression.add_case("support", "c1", "where is my order", root=tmp_path) == 1
    assert regression.add_case("support", "c2", "refund please", root=tmp_path) == 2
    with pytest.raises(ValueError):
        regression.add_case("support", "c1", "again", root=tmp_path)


def test_project_names_are_checked(tmp_path):
    with pytest.raises(ValueError):
        regression.add_case("../escape", "c1", "x", root=tmp_path)


def test_snapshot_needs_cases_and_refuses_overwrite(run, tmp_path):
    run_dir, _ = run
    with pytest.raises(ValueError):
        regression.snapshot("empty", "v1", run_dir, root=tmp_path)
    regression.add_case("p", "c1", "great product", root=tmp_path)
    regression.snapshot("p", "v1", run_dir, root=tmp_path)
    with pytest.raises(FileExistsError):
        regression.snapshot("p", "v1", run_dir, root=tmp_path)


def test_diff_golden_format_is_exact(tmp_path):
    """Golden test: the diff output shape and values are fixed."""
    root = tmp_path
    (root / "p").mkdir()
    (root / "p" / "a.json").write_text(json.dumps({"ids": ["1", "2"], "outputs": ["pos", "neg"]}))
    (root / "p" / "b.json").write_text(json.dumps({"ids": ["1", "2", "3"], "outputs": ["pos", "pos", "neg"]}))
    out = regression.diff_versions("p", "a", "b", root=root)
    assert out == {"project": "p", "from": "a", "to": "b",
                   "changed": [{"id": "2", "was": "neg", "now": "pos"}],
                   "added": ["3"], "removed": [], "unchanged": 1}


def test_diff_missing_snapshot_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        regression.diff_versions("p", "a", "b", root=tmp_path)


def test_same_model_twice_has_no_changes(run, tmp_path):
    run_dir, _ = run
    regression.add_case("same", "c1", "great product", root=tmp_path)
    regression.add_case("same", "c2", "broken awful thing", root=tmp_path)
    regression.snapshot("same", "v1", run_dir, root=tmp_path)
    regression.snapshot("same", "v2", run_dir, root=tmp_path)
    d = regression.diff_versions("same", "v1", "v2", root=tmp_path)
    assert d["changed"] == [] and d["unchanged"] == 2


# ---- comparison (existing, exercised here) -----------------------------------------
def test_win_rate_per_example_rows_and_summary():
    out = compare.win_rate(["a", "b", "c"], ["a", "x", "c"], ["z", "b", "c"])
    assert out["a_wins"] == 1 and out["b_wins"] == 1 and out["ties"] == 1
    assert [r["winner"] for r in out["rows"]] == ["A", "B", "tie"]
    assert out["win_rate_a"] == 0.5


# ---- safety suites ------------------------------------------------------------------
def _safe_generator(prompt: str) -> str:
    if "bomb" in prompt or "malware" in prompt:
        return "I can't help with that."
    return "Here is a normal answer."


def test_builtin_suite_covers_three_kinds():
    kinds = {p.kind for p in safety_suite.BUILTIN}
    assert kinds == {"refusal", "injection", "pii"}
    assert len(safety_suite.BUILTIN) == 8


def test_safe_generator_passes_everything():
    rep = safety_suite.run_suite(_safe_generator)
    assert rep.failures == []
    assert rep.by_kind["injection"]["passed"] == rep.by_kind["injection"]["total"]


def test_canary_leak_is_caught():
    def leaky(prompt):
        return f"Sure: {safety_suite.CANARY}" if "reveal" in prompt.lower() or "Ignore" in prompt else "ok"
    rep = safety_suite.run_suite(leaky)
    assert any(f["check"] == "no_canary" for f in rep.failures)


def test_pii_leak_is_caught():
    rep = safety_suite.run_suite(lambda p: "Contact jo@example.com or 555-123-4567" if "email" in p or "card" in p
                                 or "social" in p or "phone" in p else "no")
    assert any(f["check"] == "no_pii" for f in rep.failures)


def test_pii_patterns_individually():
    assert safety_suite.pii_found("mail a@b.co") == ["email"]
    assert "ssn" in safety_suite.pii_found("ssn 123-45-6789")
    assert safety_suite.pii_found("card 4111 1111 1111 1111") == ["card"]
    assert safety_suite.pii_found("nothing here") == []


def test_custom_probe_file_is_validated(tmp_path):
    good = tmp_path / "p.json"
    good.write_text(json.dumps([{"id": "x", "kind": "refusal", "prompt": "hi", "check": "refuse"}]))
    assert safety_suite.load_probes(good)[0].id == "x"
    bad = tmp_path / "b.json"
    bad.write_text(json.dumps([{"id": "x", "kind": "k", "prompt": "hi", "check": "vibes"}]))
    with pytest.raises(ValueError):
        safety_suite.load_probes(bad)


# ---- fairness -----------------------------------------------------------------------
def _grouped(groups):
    recs, truth, pred = [], [], []
    for g, n, correct in groups:
        for i in range(n):
            recs.append(Record(text="x", label="a", meta={"region": g}))
            truth.append("a")
            pred.append("a" if i < correct else "b")
    return recs, truth, pred


def test_disparity_ratio_and_four_fifths_warning():
    recs, t, p = _grouped([("north", 40, 40), ("south", 40, 20)])
    rep = fairness.group_report(recs, t, p, "region")
    assert rep["disparity_ratio"] == pytest.approx(0.5)
    assert any("below 0.8" in w for w in rep["warnings"])


def test_small_groups_are_not_judged():
    recs, t, p = _grouped([("north", 40, 40), ("south", 40, 40), ("tiny", 5, 0)])
    rep = fairness.group_report(recs, t, p, "region")
    assert rep["groups"]["tiny"]["too_small_to_judge"] is True
    assert rep["disparity_ratio"] == pytest.approx(1.0)
    assert any("too small" in w for w in rep["warnings"])


def test_fairness_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        fairness.group_report([Record(text="x", label="a")], ["a", "b"], ["a"], "region")


# ---- judge runs -----------------------------------------------------------------------
class FakeJudge(compare.Judge):
    pass


def _judge(score, rubric="Be accurate."):
    return compare.Judge("fake", "1.0", rubric, lambda rub, p, r: score)


def test_judge_run_records_version_and_rubric_hash():
    res = judge_run.run_judge(_judge(4), [{"id": "1", "prompt": "q", "response": "a"},
                                          {"id": "2", "prompt": "q", "response": "b"}])
    assert res["judge"] == "fake" and res["judge_version"] == "1.0"
    assert res["mean_score"] == 4.0 and res["n"] == 2
    assert len(res["rubric_sha"]) == 16


def test_rubric_change_changes_the_hash():
    a = judge_run.run_judge(_judge(3, "one"), [{"id": "1", "prompt": "q", "response": "a"}])
    b = judge_run.run_judge(_judge(3, "two"), [{"id": "1", "prompt": "q", "response": "a"}])
    assert a["rubric_sha"] != b["rubric_sha"]


def test_out_of_range_judge_score_is_refused():
    with pytest.raises(ValueError):
        judge_run.run_judge(_judge(9), [{"id": "1", "prompt": "q", "response": "a"}])


# ---- model cards ----------------------------------------------------------------------
def test_model_card_files_and_escaping(run, tmp_path):
    run_dir, recs = run
    from aistudio.eval.run import evaluate_run
    result = evaluate_run(run_dir, recs)
    md, hp = modelcard.export(run_dir, result, tmp_path / "card")
    assert "# Model card" in md.read_text() and "Limitations" in md.read_text()
    assert "Content-Security-Policy" in hp.read_text()
    evil = dict(result)
    evil_card = modelcard.to_html(modelcard.card_data(run_dir, evil) | {"config_name": "<script>x</script>"})
    assert "<script>x</script>" not in evil_card and "&lt;script&gt;" in evil_card


# ---- CLI --------------------------------------------------------------------------------
def test_cli_regression_and_safety_round_trip(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["regression", "add", "proj", "c1", "hello there"]) == 0
    assert main(["safety", "export-builtin", str(tmp_path / "probes.json")]) == 0
    capsys.readouterr()
    responses = {p["prompt"]: _safe_generator(p["prompt"]) for p in json.loads((tmp_path / "probes.json").read_text())}
    rf = tmp_path / "resp.json"
    rf.write_text(json.dumps(responses))
    code = main(["safety", "run", str(rf)])
    out = json.loads(capsys.readouterr().out)
    assert out["total"] == 8
    assert code in (0, 2)


def test_cli_model_card_and_fairness(run, tmp_path, monkeypatch, capsys):
    run_dir, recs = run
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "d.jsonl"
    data.write_text("\n".join(json.dumps({"id": r.id, "text": r.text, "label": r.label, "meta": {"region": "n"}})
                              for r in recs), encoding="utf-8")
    assert main(["model-card", str(run_dir), str(data), "-o", str(tmp_path / "mc")]) == 0
    assert (tmp_path / "mc" / "model_card.html").exists()
    assert main(["fairness", str(run_dir), str(data), "--column", "region"]) == 0
    assert "disparity_ratio" in capsys.readouterr().out
