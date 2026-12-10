"""Workstream 2 (core): experiment exports, holdout-verified leaderboard, report notebooks, and
scheduled retrain checks with a daily budget."""
import datetime as dt
import json
import shutil

import pytest

from aistudio import experiments, retrain
from aistudio.cli import main
from aistudio.config import default_config
from aistudio.data import Record, stratified_split
from aistudio.eval.run import evaluate_run, suite_hash
from aistudio.presets import demo_records, get_preset
from aistudio.train import train


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    d = tmp_path_factory.mktemp("ws2")
    recs = [Record(text=r["text"], label=r["label"], id=r["id"]) for r in demo_records(get_preset("sentiment"), 90)]
    splits = stratified_split(recs, val=0.2, test=0.2, seed=0)
    out = {}
    for name, epochs in (("a", 3), ("b", 1)):
        cfg = default_config(name=name, train={"epochs": epochs, "batch_size": 8, "n_features": 2 ** 12})
        train(cfg, splits, d / name, data_hash=f"h-{name}")
        evaluate_run(d / name, splits.test, use_cache=False)
        out[name] = d / name
    return {"runs": out, "test": splits.test, "all": recs, "d": d}


# ---- exports ------------------------------------------------------------------------
ROWS = [{"run_id": "r1", "best_val_loss": 0.5, "status": "ok"}, {"run_id": "r2", "best_val_loss": None, "status": "ok"}]


def test_export_json_csv_markdown(tmp_path):
    assert experiments.export_table(ROWS, "json", tmp_path / "t.json") == 2
    assert json.loads((tmp_path / "t.json").read_text())[0]["run_id"] == "r1"
    experiments.export_table(ROWS, "csv", tmp_path / "t.csv")
    assert (tmp_path / "t.csv").read_text().splitlines()[0] == "run_id,best_val_loss,status"
    experiments.export_table(ROWS, "markdown", tmp_path / "t.md")
    assert (tmp_path / "t.md").read_text().startswith("| run_id |")


def test_export_empty_and_bad_format(tmp_path):
    assert experiments.export_table([], "markdown", tmp_path / "e.md") == 0
    assert "no runs" in (tmp_path / "e.md").read_text()
    with pytest.raises(ValueError):
        experiments.export_table(ROWS, "xml", tmp_path / "x")


# ---- leaderboard ----------------------------------------------------------------------
def test_leaderboard_ranks_only_verified_runs(runs):
    h = suite_hash(runs["test"])
    lb = experiments.leaderboard([runs["runs"]["a"], runs["runs"]["b"]], h, metric="accuracy")
    assert len(lb["ranked"]) == 2
    accs = [r["accuracy"] for r in lb["ranked"]]
    assert accs == sorted(accs, reverse=True)


def test_leaderboard_excludes_wrong_suite_and_missing_eval(runs, tmp_path):
    h = suite_hash(runs["test"])
    lb = experiments.leaderboard([runs["runs"]["a"]], "not-the-holdout")
    assert lb["ranked"] == [] and "different suite" in lb["excluded"][0]["reason"]
    bare = tmp_path / "bare"
    shutil.copytree(runs["runs"]["a"], bare)
    (bare / "eval.json").unlink()
    lb2 = experiments.leaderboard([bare], h)
    assert "no holdout evaluation" in lb2["excluded"][0]["reason"]


def test_leaderboard_excludes_a_run_whose_model_changed(runs, tmp_path):
    h = suite_hash(runs["test"])
    changed = tmp_path / "changed"
    shutil.copytree(runs["runs"]["a"], changed)
    eval_file = changed / "eval.json"
    data = json.loads(eval_file.read_text())
    data["model_hash"] = "stale"
    eval_file.write_text(json.dumps(data))
    lb = experiments.leaderboard([changed], h)
    assert lb["ranked"] == [] and "model file changed" in lb["excluded"][0]["reason"]


def test_leaderboard_unknown_metric_is_excluded(runs):
    lb = experiments.leaderboard([runs["runs"]["a"]], suite_hash(runs["test"]), metric="bleu")
    assert lb["ranked"] == [] and "not in evaluation" in lb["excluded"][0]["reason"]


# ---- notebook -------------------------------------------------------------------------
def test_notebook_is_valid_unexecuted_nbformat(runs, tmp_path):
    nb = experiments.notebook_for_run(runs["runs"]["a"], tmp_path / "r.ipynb")
    data = json.loads(nb.read_text())
    assert data["nbformat"] == 4 and data["cells"][0]["cell_type"] == "markdown"
    code = [c for c in data["cells"] if c["cell_type"] == "code"]
    assert code and all(c["outputs"] == [] and c["execution_count"] is None for c in code)
    assert "h-a" in "".join(data["cells"][0]["source"])


# ---- retrain --------------------------------------------------------------------------
NOW = dt.datetime(2026, 12, 9, 12, 0, tzinfo=dt.timezone.utc)


def _dataset(tmp_path, recs):
    from aistudio.data.io import write_records
    p = tmp_path / "data.jsonl"
    write_records(recs, p)
    return p


def test_retrain_not_needed_when_content_matches(tmp_path, runs):
    from aistudio.data.versioning import content_hash
    run = tmp_path / "run"
    shutil.copytree(runs["runs"]["a"], run)
    res = json.loads((run / "result.json").read_text())
    res["data_hash"] = content_hash(runs["all"])
    (run / "result.json").write_text(json.dumps(res))
    data = _dataset(tmp_path, runs["all"])
    out = retrain.check(run, data, tmp_path / "state.json", now=NOW)
    assert out["decision"] == "not_needed" and out["exit_code"] == 1


def test_retrain_needed_then_blocked_by_budget(tmp_path, runs):
    run = runs["runs"]["a"]
    data = _dataset(tmp_path, runs["all"][:50])
    state = tmp_path / "state.json"
    assert retrain.check(run, data, state, now=NOW, max_runs_per_day=1)["exit_code"] == 0
    retrain.record_run(state, now=NOW)
    blocked = retrain.check(run, data, state, now=NOW + dt.timedelta(hours=2), max_runs_per_day=1)
    assert blocked["decision"] == "blocked_by_budget" and blocked["exit_code"] == 3


def test_budget_window_expires_after_a_day(tmp_path, runs):
    data = _dataset(tmp_path, runs["all"][:50])
    state = tmp_path / "state.json"
    retrain.record_run(state, now=NOW)
    later = retrain.check(runs["runs"]["a"], data, state, now=NOW + dt.timedelta(hours=25), max_runs_per_day=1)
    assert later["decision"] == "retrain"


# ---- CLI --------------------------------------------------------------------------------
def test_cli_table_on_empty_tracker(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["experiments", "table"]) == 0
    assert json.loads(capsys.readouterr().out) == []


def test_cli_leaderboard_and_notebook(runs, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    shutil.copytree(runs["d"], tmp_path / "runs")
    assert main(["experiments", "leaderboard", str(tmp_path / "runs"), "--holdout-hash", suite_hash(runs["test"])]) == 0
    assert "ranked" in json.loads(capsys.readouterr().out)
    assert main(["experiments", "notebook", str(runs["runs"]["a"]), "-o", str(tmp_path / "n.ipynb")]) == 0
    assert (tmp_path / "n.ipynb").exists()
