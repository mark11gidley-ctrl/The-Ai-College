import json
import shutil
import subprocess
import sys

import pytest

from aistudio.cli import main
from aistudio.inference import predict_texts, set_threshold
from aistudio.portable import PortableError, export
from aistudio.presets import demo_records, get_preset, train_preset
from aistudio.text import stable_hash

TEXTS = ["Where is my parcel? It was due yesterday", "I want a refund for this broken jacket",
         "ünïcödé café naïve résumé", "", "!!!", "please please please cancel my order now",
         "x" * 300, "quote \" and </script> and   line"]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("p")
    recs = demo_records(get_preset("support-triage"), per_label=40, seed=0)
    data = root / "d.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    from aistudio.security.classify import write_meta
    write_meta(data, "original")
    train_preset("support-triage", data, root / "run", seed=0)
    set_threshold(root / "run", 0.3)
    return root / "run"


def _same(a, b):
    assert a["label"] == b["label"] and a["predicted"] == b["predicted"] and a["unknown"] == b["unknown"]
    assert abs(a["probability"] - b["probability"]) <= 2e-4


def test_python_export_matches_the_college(run, tmp_path):
    out = tmp_path / "triage.py"
    res = export(run, "python", out)
    assert res["weights_kept"] > 0
    proc = subprocess.run([sys.executable, "-I", str(out), *TEXTS], capture_output=True, text=True, check=True)
    got = [json.loads(line) for line in proc.stdout.splitlines()]
    for g, want in zip(got, predict_texts(run, TEXTS)):
        _same(g, want)


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_js_export_matches_the_college_and_its_hash(run, tmp_path):
    out = tmp_path / "triage.js"
    export(run, "js", out)
    words = ["parcel", "refund_jacket", "café", "a" * 200, "x" * 128, "x" * 129, ""]
    probe = tmp_path / "probe.js"
    probe.write_text(
        "const m = require(" + json.dumps(str(out)) + ");\n"
        "console.log(JSON.stringify(" + json.dumps(TEXTS) + ".map(m.predict)));\n", encoding="utf-8")
    proc = subprocess.run(["node", str(probe)], capture_output=True, text=True, check=True)
    for g, want in zip(json.loads(proc.stdout), predict_texts(run, TEXTS)):
        _same(g, want)
    # the hash itself, including the 128-byte block edges
    src = out.read_text(encoding="utf-8")
    hp = tmp_path / "hash.js"
    hp.write_text(src.split("const STOP")[0].replace("const MODEL = ", "const MODEL_ = ", 1) +
                  "console.log(JSON.stringify(" + json.dumps(words) + ".map(w => hash64(w).toString())));\n",
                  encoding="utf-8")
    proc = subprocess.run(["node", str(hp)], capture_output=True, text=True, check=True)
    assert [int(x) for x in json.loads(proc.stdout)] == [stable_hash(w) for w in words]


def test_html_export_is_one_safe_offline_page(run, tmp_path):
    out = tmp_path / "triage.html"
    export(run, "html", out)
    page = out.read_text(encoding="utf-8")
    assert page.count("</script>") == 1 and "default-src 'none'" in page
    assert "http://" not in page and "https://" not in page


def test_refuses_encrypted_and_other_families(run, tmp_path):
    enc = tmp_path / "enc"
    shutil.copytree(run, enc)
    (enc / "model_state.npz.enc").write_bytes(b"x")
    with pytest.raises(PortableError, match="encrypted"):
        export(enc, "python", tmp_path / "a.py")
    other = tmp_path / "other"
    shutil.copytree(run, other)
    from aistudio.families import FAMILY_FILE
    (other / FAMILY_FILE).write_text(json.dumps({"family": "embedbag"}))
    with pytest.raises(PortableError, match="only logreg"):
        export(other, "js", tmp_path / "a.js")
    with pytest.raises(PortableError, match="not a finished run"):
        export(tmp_path, "js", tmp_path / "a.js")


def test_cli_exports_and_audits(run, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["portable", "--run", str(run), "--to", "python", "-o", "m.py"]) == 0
    assert json.loads(capsys.readouterr().out)["target"] == "python"
    assert "model.portable" in (tmp_path / ".aistudio" / "audit.log").read_text()
    (tmp_path / ".aistudio" / "roles.json").write_text(json.dumps({"owner": "viewer"}))
    assert main(["portable", "--run", str(run), "--to", "js", "-o", "m.js"]) == 3
