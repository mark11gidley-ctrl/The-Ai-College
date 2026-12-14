"""Phase 10: the public API (v1) and its clients, installing the Studio as an app, and the community site."""
import json
import shutil
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from aistudio import apikeys
from aistudio.registry import Registry
from aistudio.serve import MAX_BATCH, make_server
from tests.test_serve import _run

CLIENTS = Path(__file__).resolve().parents[1] / "clients"
sys.path.insert(0, str(CLIENTS / "python"))
import aicollege_client as client_mod  # noqa: E402


@pytest.fixture
def api(tmp_path):
    reg = Registry(tmp_path / "reg")
    reg.register("clf", _run(tmp_path, "r1"), license="Apache-2.0", author="me")
    reg.promote("clf", 1, actor="me")
    keys = tmp_path / "keys.json"
    key = apikeys.issue(keys, "app", ["classify"])
    httpd, srv = make_server(reg, ["clf"], host="127.0.0.1", port=0, rate_capacity=1000, rate_refill=1000,
                             api_keys_file=str(keys), key_rate_capacity=40, key_rate_refill=0.001)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", key, srv
    httpd.shutdown()


def _call(base, path, body=None, key=None):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                 headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, dict(r.headers), json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), json.loads(e.read())


def test_v1_predict_single_and_batch(api):
    base, key, _ = api
    code, headers, out = _call(base, "/v1/predict", {"text": "where is my parcel"}, key)
    assert code == 200 and headers["X-API-Version"] == "1"
    assert out["model"] == "clf" and out["results"][0]["label"] == "tracking"
    code, _, out = _call(base, "/v1/predict", {"texts": ["where is my parcel", "refund this jacket"],
                                               "model": "clf"}, key)
    assert code == 200 and [r["label"] for r in out["results"]] == ["tracking", "returns"]
    # the original route still answers in its old shape
    code, _, out = _call(base, "/predict", {"text": "where is my parcel"}, key)
    assert code == 200 and out["label"] == "tracking" and "results" not in out


def test_v1_errors_are_structured(api):
    base, key, _ = api
    code, _, out = _call(base, "/v1/predict", {"text": "x"})
    assert code == 401 and out["error"]["code"] == "unauthorized"
    code, _, out = _call(base, "/v1/predict", {"texts": ["a"] * (MAX_BATCH + 1)}, key)
    assert code == 400 and out["error"]["code"] == "bad_request"
    code, _, out = _call(base, "/v1/predict", {"text": "a", "texts": ["b"]}, key)
    assert code == 400
    code, _, out = _call(base, "/v1/predict", {"texts": ["ok", ""]}, key)
    assert code == 400
    code, _, out = _call(base, "/v1/predict", ["not", "an", "object"], key)
    assert code == 400 and "object" in out["error"]["message"]
    code, _, out = _call(base, "/v1/predict", {"text": "a", "model": "nope"}, key)
    assert code == 404 and out["error"]["code"] == "not_found"
    # the old route keeps its plain-string errors
    code, _, out = _call(base, "/predict", {"text": "x"})
    assert code == 401 and isinstance(out["error"], str)


def test_v1_models_and_health(api):
    base, key, _ = api
    code, _, out = _call(base, "/v1/health")
    assert code == 200 and out["models"] == ["clf"]
    assert _call(base, "/v1/models")[0] == 401
    code, _, out = _call(base, "/v1/models", key=key)
    assert out["models"] == [{"name": "clf", "labels": ["returns", "tracking"], "versions": [1], "split": {"1": 1.0}}]


def test_a_batch_costs_one_token_per_text(api):
    base, key, _ = api
    # the key allows 40 requests in a burst; one batch of 32 leaves 8, so the next batch of 32 is refused
    assert _call(base, "/v1/predict", {"texts": ["where is my parcel"] * 32}, key)[0] == 200
    code, _, out = _call(base, "/v1/predict", {"texts": ["where is my parcel"] * 32}, key)
    assert code == 429 and out["error"]["code"] == "rate_limited"


def test_python_client(api):
    base, key, _ = api
    c = client_mod.Client(base, api_key=key)
    assert c.health()["status"] == "ok"
    assert c.models()[0]["name"] == "clf"
    assert c.predict("where is my parcel")["label"] == "tracking"
    assert [r["label"] for r in c.predict_many(["refund this jacket", "tracking number"], model="clf")] == \
        ["returns", "tracking"]
    with pytest.raises(client_mod.APIError) as err:
        client_mod.Client(base, api_key="wrong").predict("x")
    assert err.value.status == 401 and err.value.code == "unauthorized"


def test_python_client_refuses_plain_http_off_this_computer():
    with pytest.raises(ValueError, match="https"):
        client_mod.Client("http://10.0.0.5:8765")
    with pytest.raises(ValueError):
        client_mod.Client("https://user:pw@example.org")
    client_mod.Client("https://ai.example.org:8765")
    client_mod.Client("http://localhost:8765")


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_client(api):
    base, key, _ = api
    script = (
        "const { AiCollegeClient, APIError } = await import(process.argv[1]);"
        "const c = new AiCollegeClient(process.argv[2], { apiKey: process.argv[3] });"
        "const one = await c.predict('where is my parcel');"
        "const many = await c.predictMany(['refund this jacket', 'tracking number'], { model: 'clf' });"
        "let denied = '';"
        "try { await new AiCollegeClient(process.argv[2], { apiKey: 'wrong' }).predict('x'); }"
        " catch (e) { denied = e instanceof APIError ? e.code : String(e); }"
        "let plain = '';"
        "try { new AiCollegeClient('http://10.0.0.5:8765'); } catch (e) { plain = e.message; }"
        "console.log(JSON.stringify({ one: one.label, many: many.map(r => r.label), denied, plain,"
        " models: (await c.models()).length }));")
    url = (CLIENTS / "js" / "aicollege-client.mjs").as_uri()
    done = subprocess.run(["node", "--input-type=module", "-e", script, url, base, key],
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout)
    assert out["one"] == "tracking" and out["many"] == ["returns", "tracking"]
    assert out["denied"] == "unauthorized" and "https" in out["plain"] and out["models"] == 1


def test_the_studio_can_be_installed_as_an_app(tmp_path):
    from tests.test_phase6_ui import _start
    (tmp_path / ".aistudio").mkdir()
    httpd, base = _start(tmp_path)
    try:
        with urllib.request.urlopen(base + "/manifest.webmanifest") as r:
            m = json.loads(r.read())
            assert r.headers["Content-Type"] == "application/manifest+json"
        assert m["start_url"] == "/" and m["display"] == "standalone" and m["icons"][0]["src"] == "/icon.svg"
        with urllib.request.urlopen(base + "/icon.svg") as r:
            assert r.read().startswith(b"<svg") and r.headers["Content-Type"] == "image/svg+xml"
        with urllib.request.urlopen(base + "/") as r:
            page = r.read().decode()
            assert "rel='manifest' href='/manifest.webmanifest'" in page
            assert "manifest-src 'self'" in r.headers["Content-Security-Policy"]
            assert "serviceWorker" not in page
    finally:
        httpd.shutdown()


def test_manifest_is_public_in_team_mode_but_pages_are_not(tmp_path):
    from aistudio.security.accounts import add_user
    from aistudio.webui import serve
    (tmp_path / ".aistudio").mkdir()
    add_user(tmp_path / ".aistudio" / "accounts.json", "ana", "a long enough password", role="admin")
    httpd = serve(tmp_path, "127.0.0.1", 0, accounts=True)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        with urllib.request.urlopen(base + "/manifest.webmanifest") as r:
            assert json.loads(r.read())["name"] == "The Ai College"
        with urllib.request.urlopen(base + "/runs") as r:  # follows the redirect to sign in
            assert "Sign in" in r.read().decode() and r.url.endswith("/login")
    finally:
        httpd.shutdown()


def test_library_site(tmp_path, monkeypatch, capsys):
    from aistudio.cli import main
    from aistudio.library import catalogue, specialist
    from aistudio.library.site import SiteError, build
    from aistudio.presets import demo_records, get_preset, train_preset
    monkeypatch.chdir(tmp_path)
    recs = demo_records(get_preset("sentiment"), per_label=60, seed=0)
    data = tmp_path / "train.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")
    train_preset("sentiment", data, tmp_path / "runs" / "senti", seed=0)
    test = tmp_path / "test.jsonl"
    test.write_text("\n".join(json.dumps(r) for r in demo_records(get_preset("sentiment"), per_label=20, seed=7)),
                    encoding="utf-8")
    spec = tmp_path / "mood.aicspec"
    specialist.pack(tmp_path / "runs" / "senti", test, spec, name="mood", version="1.0.0", licence="MIT",
                    author="Ana <script>alert(1)</script>", description="Sorts reviews by mood")
    catalogue.publish(tmp_path, spec, by="ana")
    assert main(["library", "site", "-o", "site"]) == 0
    index = (tmp_path / "site" / "index.html").read_text()
    assert "mood" in index and "<script>" not in index and "&lt;script&gt;" in index
    assert "default-src 'none'" in index
    pages = sorted(p.name for p in (tmp_path / "site").glob("0*.html"))
    assert len(pages) == 1 and "Model card" in (tmp_path / "site" / pages[0]).read_text()
    assert not list((tmp_path / "site").glob("*.aicspec"))
    assert json.loads((tmp_path / "site" / "index.json").read_text())["entries"][0]["name"] == "mood"
    assert main(["library", "site", "-o", "site"]) == 0  # a rebuild of its own folder is fine
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "notes.txt").write_text("mine")
    with pytest.raises(SiteError, match="empty folder"):
        build(tmp_path, tmp_path / "other")
    assert main(["library", "site", "-o", "other"]) == 2
