import io
import json

import pytest

from aistudio import inference as I
from aistudio.config import default_config
from aistudio.data import Record, stratified_split
from aistudio.presets import demo_records, get_preset
from aistudio.registry import Registry, RegistryError
from aistudio.security.audit import AuditLog
from aistudio.train import train


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    d = tmp_path_factory.mktemp("inf")
    recs = [Record(text=r["text"], label=r["label"], id=r["id"]) for r in demo_records(get_preset("sentiment"), 60)]
    splits = stratified_split(recs, val=0.2, test=0.2, seed=0)
    cfg = default_config(name="inf", train={"epochs": 3, "batch_size": 8, "n_features": 2 ** 12})
    train(cfg, splits, d / "run", data_hash="inf")
    return d / "run"


def test_predictions_use_only_the_label_set(run):
    out = I.predict_texts(run, ["great excellent love", "broken terrible awful"])
    assert all(o["label"] in {"positive", "negative", "neutral", "unknown"} for o in out)


def test_abstain_threshold_returns_unknown_below_it(run):
    strict = I.predict_texts(run, ["zzz qqq"], threshold=0.999)[0]
    assert strict["label"] == "unknown" and strict["unknown"] is True


def test_threshold_is_stored_per_run_and_validated(run):
    I.set_threshold(run, 0.4)
    assert I.get_threshold(run) == 0.4
    with pytest.raises(ValueError):
        I.set_threshold(run, 1.5)


def test_batch_predict_resumes_without_repeating_work(run, tmp_path):
    src = tmp_path / "in.jsonl"
    src.write_text("\n".join(json.dumps({"id": str(i), "text": f"great product {i}", "label": "positive"})
                             for i in range(10)), encoding="utf-8")
    out = tmp_path / "out.jsonl"
    first = I.batch_predict(run, src, out, chunk=4)
    assert first["written"] == 10
    again = I.batch_predict(run, src, out, chunk=4)
    assert again["written"] == 0 and again["already_done"] == 10
    assert len(out.read_text(encoding="utf-8").splitlines()) == 10


def test_stream_accepts_json_and_raw_lines(run):
    buf = io.StringIO()
    n = I.stream_predict(run, ['{"text": "love it"}', "plain text line", ""], buf)
    assert n == 2 and len(buf.getvalue().splitlines()) == 2


def test_playground_compares_two_runs(run):
    out = I.playground(run, run, "great product")
    assert out["agree"] is True and out["a"]["run"] == str(run)


def test_saved_prompts_and_session_export(run, tmp_path):
    I.add_prompt("sentiment", "great product", tmp_path)
    assert I.list_prompts("sentiment", tmp_path) == ["great product"]
    md = I.export_session((str(run), str(run)), ["great product"], "markdown")
    assert md.startswith("# Playground session") and "| input |" in md
    assert json.loads(I.export_session((str(run), str(run)), ["x"], "json"))[0]["text"] == "x"


def test_registry_tag_and_restore_keep_history(run, tmp_path):
    reg = Registry(tmp_path / "reg", audit=AuditLog(tmp_path / "a.log"))
    reg.register("m", run, license="MIT", author="t")
    reg.register("m", run, license="MIT", author="t")
    reg.tag("m", 1, "staging", actor="ops")
    with pytest.raises(RegistryError, match="unknown tag"):
        reg.tag("m", 1, "gold", actor="ops")
    new = reg.restore("m", 1, actor="ops", reason="rollback test")
    versions = reg.models()["m"]["versions"]
    assert new == 3 and len(versions) == 3          # history kept, restore added a version
    assert versions[2]["restored_from"] == 1 and "staging" in versions[0].get("tags", [])
    assert reg.verify("m", 3)
