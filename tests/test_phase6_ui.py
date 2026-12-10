import json
import threading
import urllib.error
import urllib.parse
import urllib.request

import pytest

from aistudio.config import default_config
from aistudio.data import stratified_split
from aistudio.train import train
from aistudio.webui import UIError, serve
from tests.test_train import toy_records


def _project(tmp_path, monkeypatch):
    monkeypatch.setenv("AISTUDIO_CACHE", str(tmp_path / "cache"))
    splits = stratified_split(toy_records(20), val=0.2, test=0.2, seed=0)
    cfg = default_config(name="ui", train=dict(epochs=2, batch_size=4, lr=0.3, n_features=2**11, seed=1))
    train(cfg, splits, tmp_path / "runs" / "demo-run", data_hash="ui", resume=False)
    (tmp_path / ".aistudio").mkdir(exist_ok=True)
    return tmp_path


def _start(root, token="tok123", user="owner"):
    from aistudio.webui import App, make_handler
    from http.server import ThreadingHTTPServer
    app = App(root, token=token, user=user)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_port}"


def _get(url):
    try:
        with urllib.request.urlopen(url) as r:
            return r.status, r.read().decode(), dict(r.headers)
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode(), dict(exc.headers)


def _post(url, data, origin=None):
    body = urllib.parse.urlencode(data).encode()
    req = urllib.request.Request(url, data=body, method="POST")
    if origin:
        req.add_header("Origin", origin)
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode()


def test_refuses_non_loopback_bind(tmp_path):
    with pytest.raises(UIError, match="loopback"):
        serve(tmp_path, "0.0.0.0", 0)


def test_pages_render_with_security_headers(tmp_path, monkeypatch):
    root = _project(tmp_path, monkeypatch)
    httpd, base = _start(root)
    try:
        status, body, headers = _get(base + "/")
        assert status == 200 and "demo-run" in body
        assert "default-src 'none'" in headers["Content-Security-Policy"]
        assert headers["X-Frame-Options"] == "DENY"
        status, body, _ = _get(base + "/runs/demo-run")
        assert status == 200 and "best epoch" in body
        status, body, _ = _get(base + "/audit")
        assert "chain" in body
    finally:
        httpd.shutdown()


def test_run_name_traversal_is_refused(tmp_path, monkeypatch):
    root = _project(tmp_path, monkeypatch)
    httpd, base = _start(root)
    try:
        status, _, _ = _get(base + "/runs/..%2F..%2Fetc")
        assert status == 400
    finally:
        httpd.shutdown()


def test_post_without_token_is_refused(tmp_path, monkeypatch):
    root = _project(tmp_path, monkeypatch)
    httpd, base = _start(root)
    try:
        status, body = _post(base + "/predict", {"run": "demo-run", "text": "where is my parcel"})
        assert status == 403
        status, body = _post(base + "/predict", {"run": "demo-run", "text": "x", "csrf": "wrong"})
        assert status == 403
    finally:
        httpd.shutdown()


def test_cross_origin_post_is_refused_even_with_token(tmp_path, monkeypatch):
    root = _project(tmp_path, monkeypatch)
    httpd, base = _start(root)
    try:
        status, _ = _post(base + "/predict", {"run": "demo-run", "text": "parcel", "csrf": "tok123"},
                          origin="http://evil.example")
        assert status == 403
    finally:
        httpd.shutdown()


def test_prediction_works_with_token_and_is_escaped(tmp_path, monkeypatch):
    root = _project(tmp_path, monkeypatch)
    httpd, base = _start(root)
    try:
        payload = "<script>alert(1)</script> where is my parcel"
        status, body = _post(base + "/predict", {"run": "demo-run", "text": payload, "csrf": "tok123"},
                             origin=base)
        assert status == 200
        assert "<script>alert(1)</script>" not in body
        assert "label:" in body
    finally:
        httpd.shutdown()


def test_viewer_role_cannot_predict(tmp_path, monkeypatch):
    root = _project(tmp_path, monkeypatch)
    (root / ".aistudio" / "roles.json").write_text(json.dumps({"owner": "viewer"}))
    httpd, base = _start(root)
    try:
        status, body = _post(base + "/predict", {"run": "demo-run", "text": "parcel", "csrf": "tok123"}, origin=base)
        assert status == 400 and "may not classify" in body
        assert "classify" in (root / ".aistudio" / "audit.log").read_text()
    finally:
        httpd.shutdown()
