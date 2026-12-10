import copy
import json

import pytest

from aistudio import skills as S
from aistudio.creation import create, good_data_check
from aistudio.data import Record


def test_builtin_packs_are_valid_and_marked_demo():
    for name in S.BUILTIN:
        pack = S.builtin_pack(name)
        assert S.validate_pack(pack) == []
        assert pack["data_kind"] == "demo"
        assert "DEMO" in pack["files"]["README.md"]["text"]


def test_pack_rejects_secret_like_and_unknown_keys():
    pack = copy.deepcopy(S.builtin_pack("faq-intent"))
    pack["api_key"] = "abc"
    pack["extra"] = 1
    problems = S.validate_pack(pack)
    assert any("secret" in p for p in problems)
    assert any("unknown key" in p for p in problems)


def test_pack_rejects_executable_content():
    pack = copy.deepcopy(S.builtin_pack("faq-intent"))
    pack["hook"] = "print('x')"
    assert any("executable" in p for p in S.validate_pack(pack))


def test_tampered_file_fails_checksum():
    pack = copy.deepcopy(S.builtin_pack("review-sentiment"))
    pack["files"]["data.jsonl"]["text"] = pack["files"]["data.jsonl"]["text"] + "\n"
    assert any("checksum" in p for p in S.validate_pack(pack))


def test_disallowed_file_name_is_refused():
    pack = copy.deepcopy(S.builtin_pack("review-sentiment"))
    text = "x = 1\n"
    pack["files"]["run.py"] = {"sha256": S._sha(text), "text": text}
    assert any("not allowed" in p for p in S.validate_pack(pack))


def test_install_never_overwrites_and_writes_only_text(tmp_path):
    dest = S.install_pack("builtin:support-ticket-router", tmp_path)
    assert {p.name for p in dest.iterdir()} == {"pack.json", "README.md", "data.jsonl", "template.csv"}
    with pytest.raises(FileExistsError):
        S.install_pack("builtin:support-ticket-router", tmp_path)


def test_pack_folder_round_trip(tmp_path):
    folder = S.new_pack_folder("my-spec", ["yes", "no"], tmp_path)
    (folder / "data.jsonl").write_text('{"text": "sure thing", "label": "yes"}\n', encoding="utf-8")
    out = S.pack_folder(folder, tmp_path / "my-spec.json")
    assert S.validate_pack(S.load_pack(out)) == []


def test_good_data_check_stops_tiny_or_single_label_data():
    tiny = [Record("a b c", "x"), Record("d e f", "y")]
    res = good_data_check(tiny)
    assert res["pass"] is False and res["problems"]


def test_create_stops_before_training_when_data_fails(tmp_path):
    data = tmp_path / "d.jsonl"
    data.write_text('{"text": "one", "label": "a"}\n', encoding="utf-8")
    out = create("balanced", str(data), tmp_path / "run")
    assert out["stopped_at"] == "data check"
    assert not (tmp_path / "run").exists()


def test_create_dry_run_plans_without_training(tmp_path):
    from aistudio.data import Record as R
    rows = []
    for i in range(30):
        rows.append({"text": f"where is my parcel {i} tracking", "label": "tracking"})
        rows.append({"text": f"refund for the jacket number {i}", "label": "returns"})
    data = tmp_path / "d.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out = create("balanced", str(data), tmp_path / "run", dry_run=True)
    assert out["stopped_at"].startswith("dry run")
    assert not (tmp_path / "run").exists()
    assert all(step["cost"] == 0 for step in out["steps"])
