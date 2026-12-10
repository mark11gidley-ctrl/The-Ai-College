import json

import pytest

from aistudio import presets as P

NEW = ("legal-clause-type", "meeting-action-tagger", "medical-intake-urgency", "code-review-severity",
       "email-intent", "product-review-aspect")
ORIGINAL = {"support-triage", "sentiment", "intake-router", "tutor-topic", "code-router", "recipe-tagger"}


def test_original_six_presets_still_exist_with_their_labels():
    names = {p.name for p in P.list_presets()}
    assert ORIGINAL <= names
    assert P.get_preset("sentiment").labels == ["negative", "neutral", "positive"]


def test_six_new_presets_exist_with_guardrails_and_demo_data():
    for n in NEW:
        p = P.get_preset(n)
        assert p.category and p.labels
        assert p.is_builtin and p.version == 1
        assert len(p.labels) >= 2


def test_medical_preset_states_it_is_not_advice_and_keeps_data_local():
    p = P.get_preset("medical-intake-urgency")
    text = " ".join(p.guardrails).lower()
    assert "not medical advice" in text and "must not be the only check" in text
    assert "do not send it to a provider" in text


def test_user_preset_is_loaded_from_the_project_folder(tmp_path):
    (tmp_path / "presets").mkdir()
    (tmp_path / "presets" / "my-bot.json").write_text(json.dumps({
        "name": "my-bot", "title": "My bot", "description": "x",
        "labels": {"a": ["alpha"], "b": ["beta"]}, "train": {"epochs": 3}}), encoding="utf-8")
    p = P.get_preset("my-bot", tmp_path)
    assert p.source == "user" and p.train["epochs"] == 3 and p.train["lr"] == 0.05


def test_validate_reports_line_numbers_for_bad_json(tmp_path):
    f = tmp_path / "bad.json"
    f.write_text('{\n  "name": "x",\n  "labels": \n}\n', encoding="utf-8")
    problems = P.validate_file(f)
    assert problems and ":" in problems[0] and "syntax" in problems[0]


def test_validate_reports_every_field_problem(tmp_path):
    f = tmp_path / "p.json"
    f.write_text(json.dumps({"name": "Bad Name", "title": "t", "description": "d",
                             "labels": {"only": ["one"]}, "train": {"api_key": "x", "turbo": 1}}), encoding="utf-8")
    problems = P.validate_file(f)
    text = "\n".join(problems)
    assert "name" in text and "at least two labels" in text and "secret" in text and "turbo" in text


def test_clone_writes_an_editable_copy_and_refuses_to_overwrite(tmp_path):
    path = P.clone_preset("sentiment", "my-sentiment", tmp_path)
    assert path.exists() and P.validate_file(path) == []
    with pytest.raises(FileExistsError):
        P.clone_preset("sentiment", "my-sentiment", tmp_path)


def test_demo_data_is_marked_and_reported_as_demo(tmp_path):
    root = P.scaffold("sentiment", tmp_path / "s", per_label=50)
    out = P.train_preset("sentiment", root / "data.jsonl", tmp_path / "run")
    assert out["data_kind"] == "demo" and "demo number" in out["note"]


def test_user_data_is_reported_as_user(tmp_path):
    root = P.scaffold("sentiment", tmp_path / "s", per_label=50)
    real = tmp_path / "real.jsonl"
    real.write_text((root / "data.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
    out = P.train_preset("sentiment", real, tmp_path / "run")
    assert out["data_kind"] == "user" and out["note"] == ""


def test_user_preset_cannot_add_a_trainable_secret(tmp_path):
    with pytest.raises(ValueError, match="secret"):
        P.preset_from_dict({"name": "ok-name", "title": "t", "description": "d",
                            "labels": {"a": ["x"], "b": ["y"]}, "train": {"api_key": "k"}})
