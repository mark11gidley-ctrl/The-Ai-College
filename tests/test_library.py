"""Phase 7: specialist files, a score the College checks itself, licence and privacy checks, the library
(publish, install, rate, report, takedown, remix) and its Studio page."""
import io
import json
import os
import zipfile

import pytest

from aistudio.library import catalogue, specialist
from aistudio.library.specialist import SpecialistError
from aistudio.presets import demo_records, get_preset, train_preset
from tests.test_phase6_ui import _get, _post, _start

TOKEN = "tok123"


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    root = tmp_path_factory.mktemp("lib")
    recs = demo_records(get_preset("sentiment"), per_label=100, seed=0)
    data = root / "train.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")
    train_preset("sentiment", data, root / "runs" / "senti", seed=0)
    test = root / "test.jsonl"
    test.write_text("\n".join(json.dumps(r) for r in demo_records(get_preset("sentiment"), per_label=20, seed=7)),
                    encoding="utf-8")
    spec = root / "mood.aicspec"
    specialist.pack(root / "runs" / "senti", test, spec, name="mood", version="1.0.0", licence="MIT",
                    author="Ana", description="Sorts reviews by mood")
    return {"root": root, "run": root / "runs" / "senti", "test": test, "spec": spec, "data": data}


def _pack(made, out, **kw):
    args = dict(name="mood", version="1.0.0", licence="MIT", author="Ana", description="Sorts reviews by mood")
    args.update(kw)
    return specialist.pack(made["run"], made["test"], out, **args)


def test_verify_scores_the_test_set_here(made):
    res = specialist.verify(made["spec"])
    assert res["matches_claim"] and res["beats_baseline"]
    assert res["verified"]["examples"] == 60 and res["licence"] == "MIT"


def test_pack_refuses_bad_licence_names_and_personal_details(made, tmp_path):
    with pytest.raises(SpecialistError, match="licence"):
        _pack(made, tmp_path / "a.aicspec", licence="whatever")
    with pytest.raises(SpecialistError, match="name"):
        _pack(made, tmp_path / "a.aicspec", name="Bad Name")
    with pytest.raises(SpecialistError, match="version"):
        _pack(made, tmp_path / "a.aicspec", version="1")
    with pytest.raises(SpecialistError, match="personal details"):
        _pack(made, tmp_path / "a.aicspec", description="Write to ana@example.com for help")
    rows = [json.loads(x) for x in made["test"].read_text().splitlines()]
    rows[0]["text"] = "call me on 555-867-5309 today"
    leaky = tmp_path / "leaky.jsonl"
    leaky.write_text("\n".join(json.dumps(r) for r in rows))
    with pytest.raises(SpecialistError, match="personal details"):
        specialist.pack(made["run"], leaky, tmp_path / "b.aicspec", name="mood", version="1.0.0",
                        licence="MIT", author="Ana", description="x")
    small = tmp_path / "small.jsonl"
    small.write_text("\n".join(json.dumps(r) for r in rows[1:5]))
    with pytest.raises(SpecialistError, match="at least"):
        specialist.pack(made["run"], small, tmp_path / "c.aicspec", name="mood", version="1.0.0",
                        licence="MIT", author="Ana", description="x")


def _rewrite(src, dst, change):
    zin = zipfile.ZipFile(src)
    files = {n: zin.read(n) for n in zin.namelist()}
    change(files)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for n, b in files.items():
            z.writestr(n, b)
    dst.write_bytes(buf.getvalue())


def test_tampered_files_are_refused(made, tmp_path):
    bad = tmp_path / "bad.aicspec"
    _rewrite(made["spec"], bad, lambda f: f.__setitem__("holdout.jsonl", f["holdout.jsonl"] + b"\n"))
    with pytest.raises(SpecialistError, match="checksum"):
        specialist.verify(bad)
    _rewrite(made["spec"], bad, lambda f: f.__setitem__("../evil.py", b"x"))
    with pytest.raises(SpecialistError, match="unexpected file"):
        specialist.verify(bad)

    def inflate(f):
        m = json.loads(f["manifest.json"])
        m["claimed"]["accuracy"] = 0.999
        f["manifest.json"] = json.dumps(m).encode()
    _rewrite(made["spec"], bad, inflate)
    assert not specialist.verify(bad)["matches_claim"]
    with pytest.raises(SpecialistError, match="isn't listed"):
        catalogue.publish(tmp_path, bad, "ana")
    (tmp_path / "junk.aicspec").write_bytes(b"not a zip")
    with pytest.raises(SpecialistError, match="isn't a specialist"):
        specialist.verify(tmp_path / "junk.aicspec")


def test_publish_install_rate_report_takedown(made, tmp_path):
    root = tmp_path
    res = catalogue.publish(root, made["spec"], "ana")
    assert res["listed"] == "mood@1.0.0" and not res["already"]
    assert catalogue.publish(root, made["spec"], "ana")["already"]
    rows = catalogue.list_entries(root, "review")
    assert [r["ref"] for r in rows] == ["mood@1.0.0"] and rows[0]["verified_accuracy"] > 0.8
    assert catalogue.list_entries(root, "nothing-like-this") == []
    shown = catalogue.show(root, "mood")
    assert "Model card" in shown["model_card"]
    inst = catalogue.install(root, "mood", root / "runs")
    from aistudio.inference import predict_texts
    assert predict_texts(inst["run_dir"], ["great product, love it"])[0]["label"]
    with pytest.raises(SpecialistError, match="already exists"):
        catalogue.install(root, "mood@1.0.0", root / "runs")
    assert catalogue.rate(root, "mood", "ana", 4)["stars"] == 4
    assert catalogue.rate(root, "mood", "bo", 2)["stars"] == 3
    with pytest.raises(SpecialistError, match="1 to 5"):
        catalogue.rate(root, "mood", "bo", 9)
    catalogue.report(root, "mood", "bo", "the labels look wrong")
    assert catalogue.reports(root)[0]["reports"][0]["reason"] == "the labels look wrong"
    catalogue.takedown(root, "mood", "admin", "copied data")
    assert catalogue.list_entries(root) == []
    with pytest.raises(SpecialistError, match="taken down"):
        catalogue.publish(root, made["spec"], "ana")
    with pytest.raises(SpecialistError, match="no mood"):
        catalogue.install(root, "mood", root / "runs2")


def test_same_version_with_other_contents_is_refused(made, tmp_path):
    catalogue.publish(tmp_path, made["spec"], "ana")
    other = tmp_path / "other.aicspec"
    _pack(made, other, description="Different words, same version")
    with pytest.raises(SpecialistError, match="different contents"):
        catalogue.publish(tmp_path, other, "ana")
    newer = tmp_path / "newer.aicspec"
    _pack(made, newer, version="1.1.0")
    catalogue.publish(tmp_path, newer, "ana")
    assert catalogue.show(tmp_path, "mood")["version"] == "1.1.0"


def test_stored_file_changed_after_listing_is_refused(made, tmp_path):
    res = catalogue.publish(tmp_path, made["spec"], "ana")
    stored = tmp_path / ".aistudio" / "library" / "files"
    other = tmp_path / "other.aicspec"
    _pack(made, other, description="Changed later")
    f = next(stored.iterdir())
    f.write_bytes(other.read_bytes())
    with pytest.raises(SpecialistError, match="changed since it was listed"):
        catalogue.install(tmp_path, res["listed"], tmp_path / "runs")


def test_remix_records_where_it_came_from_and_keeps_share_alike(made, tmp_path):
    sa = tmp_path / "sa.aicspec"
    _pack(made, sa, licence="CC-BY-SA-4.0")
    catalogue.publish(tmp_path, sa, "ana")
    res = catalogue.remix(tmp_path, "mood", made["data"], tmp_path / "runs" / "mine")
    assert res["forked_from"] == "mood@1.0.0" and "same licence" in res["licence_note"]
    with pytest.raises(SpecialistError, match="CC-BY-SA-4.0"):
        specialist.pack(tmp_path / "runs" / "mine", made["test"], tmp_path / "f.aicspec", name="my-mood",
                        version="1.0.0", licence="MIT", author="Bo", description="my fork")
    out = specialist.pack(tmp_path / "runs" / "mine", made["test"], tmp_path / "f.aicspec", name="my-mood",
                          version="1.0.0", licence="CC-BY-SA-4.0", author="Bo", description="my fork")
    catalogue.publish(tmp_path, out["file"], "bo")
    assert {r["ref"]: r["forked_from"] for r in catalogue.list_entries(tmp_path)}["my-mood@1.0.0"] == "mood@1.0.0"
    with pytest.raises(SpecialistError, match="isn't empty"):
        catalogue.remix(tmp_path, "mood", made["data"], tmp_path / "runs" / "mine")


def test_export_index_has_listings_but_no_files(made, tmp_path):
    catalogue.publish(tmp_path, made["spec"], "ana")
    out = tmp_path / "index.json"
    catalogue.export_index(tmp_path, out)
    idx = json.loads(out.read_text())
    assert idx["format"] == "aicollege-library-index/1" and idx["entries"][0]["ref"] == "mood@1.0.0"
    assert "holdout" not in out.read_text()


def _cli(args, cwd):
    from aistudio.cli import main
    old = os.getcwd()
    os.chdir(cwd)
    try:
        return main(args)
    finally:
        os.chdir(old)


def test_library_cli_and_roles(made, tmp_path):
    spec = str(made["spec"])
    assert _cli(["library", "verify", spec], tmp_path) == 0
    assert _cli(["library", "publish", spec], tmp_path) == 0
    assert _cli(["library", "list"], tmp_path) == 0
    assert _cli(["library", "install", "mood"], tmp_path) == 0
    assert (tmp_path / "runs" / "mood-1.0.0" / "library.json").exists()
    assert _cli(["library", "install", "nope"], tmp_path) == 2
    assert "library.publish" in (tmp_path / ".aistudio" / "audit.log").read_text()
    (tmp_path / ".aistudio" / "roles.json").write_text(json.dumps({"owner": "trainer"}))
    assert _cli(["library", "takedown", "mood", "--reason", "x"], tmp_path) == 3
    (tmp_path / ".aistudio" / "roles.json").write_text(json.dumps({"owner": "viewer"}))
    assert _cli(["library", "install", "mood@1.0.0", "--runs", "other"], tmp_path) == 3
    assert _cli(["library", "rate", "mood", "5"], tmp_path) == 0


def test_studio_library_page(made, tmp_path):
    catalogue.publish(tmp_path, made["spec"], "ana")
    httpd, base = _start(tmp_path, TOKEN)
    try:
        code, body, _ = _get(base + "/library")
        assert code == 200 and "href='/library'" in body and "mood" in body and "checked on this" in body
        code, body, _ = _get(base + "/library?q=<script>")
        assert code == 200 and "<script>" not in body
        code, body = _post(base + "/library/install", {"csrf": TOKEN, "ref": "mood"})
        assert code == 200 and "Installed as" in body
        assert (tmp_path / "runs" / "mood-1.0.0" / "model_state.npz").exists()
        code, body = _post(base + "/library/rate", {"csrf": TOKEN, "ref": "mood", "stars": "4"})
        assert code == 200 and "rated 4.0 of 5" in body
        code, body = _post(base + "/library/install", {"csrf": "wrong", "ref": "mood"})
        assert code == 403
        code, body = _post(base + "/library/rate", {"csrf": TOKEN, "ref": "mood", "stars": "4"},
                           origin="http://evil.test")
        assert code == 403
    finally:
        httpd.shutdown()
