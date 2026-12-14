"""Phase 5: serving a team on the same network needs HTTPS and API keys."""
import json
import shutil
import socket
import ssl
import subprocess
import threading
import urllib.error
import urllib.request

import pytest

from aistudio import apikeys
from aistudio.registry import Registry
from aistudio.serve import check_network_bind, make_server
from tests.test_serve import _run

OPENSSL = shutil.which("openssl")
needs_openssl = pytest.mark.skipif(OPENSSL is None, reason="openssl not installed")


def _cert(tmp_path, name="srv"):
    cert, key = tmp_path / f"{name}.pem", tmp_path / f"{name}.key"
    done = subprocess.run([OPENSSL, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2",
                           "-subj", "/CN=127.0.0.1", "-addext", "subjectAltName=IP:127.0.0.1",
                           "-keyout", str(key), "-out", str(cert)],
                          capture_output=True)
    if done.returncode != 0:  # an older openssl or LibreSSL without -addext
        pytest.skip("this openssl cannot make a test certificate")
    return cert, key


def _keys(tmp_path):
    path = tmp_path / "api_keys.json"
    token = apikeys.issue(path, "team", ["classify"], days=1)
    return path, token


def test_network_bind_needs_tls_and_keys(tmp_path):
    with pytest.raises(ValueError, match="TLS certificate") as e:
        check_network_bind("0.0.0.0", tls_cert=None, tls_key=None, api_keys_file=None)
    assert "API key" in str(e.value) and "loopback" in str(e.value)
    keys, _ = _keys(tmp_path)
    with pytest.raises(ValueError, match="TLS certificate"):
        check_network_bind("192.168.1.20", tls_cert=None, tls_key=None, api_keys_file=str(keys))
    with pytest.raises(ValueError, match="API key"):
        check_network_bind("192.168.1.20", tls_cert="c.pem", tls_key="k.pem", api_keys_file=None)
    check_network_bind("127.0.0.1", tls_cert=None, tls_key=None, api_keys_file=None)  # loopback: fine
    check_network_bind("192.168.1.20", tls_cert="c.pem", tls_key="k.pem", api_keys_file=str(keys))


def test_revoked_keys_do_not_count(tmp_path):
    keys, _ = _keys(tmp_path)
    apikeys.revoke(keys, "team")
    with pytest.raises(ValueError, match="API key"):
        check_network_bind("10.0.0.5", tls_cert="c.pem", tls_key="k.pem", api_keys_file=str(keys))


def test_cert_and_key_go_together(tmp_path):
    reg = Registry(tmp_path / "reg")
    with pytest.raises(ValueError, match="both"):
        make_server(reg, [], host="127.0.0.1", port=0, tls_cert="only.pem")


@needs_openssl
def test_mismatched_cert_and_key_are_refused(tmp_path):
    cert, _ = _cert(tmp_path, "a")
    _, other_key = _cert(tmp_path, "b")
    with pytest.raises(ValueError, match="could not load"):
        make_server(Registry(tmp_path / "reg"), [], host="127.0.0.1", port=0,
                    tls_cert=str(cert), tls_key=str(other_key))


@pytest.fixture
def https_live(tmp_path):
    if OPENSSL is None:
        pytest.skip("openssl not installed")
    cert, key = _cert(tmp_path)
    keys, token = _keys(tmp_path)
    reg = Registry(tmp_path / "reg")
    reg.register("clf", _run(tmp_path, "r1"), license="Apache-2.0", author="me")
    reg.promote("clf", 1, actor="me")
    httpd, _ = make_server(reg, ["clf"], host="127.0.0.1", port=0, tls_cert=str(cert), tls_key=str(key),
                           api_keys_file=str(keys), rate_capacity=1000, rate_refill=1000)
    assert httpd.scheme == "https"
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    ctx = ssl.create_default_context(cafile=str(cert))
    yield f"https://127.0.0.1:{httpd.server_address[1]}", ctx, token, httpd
    httpd.shutdown()


def _post(base, ctx, token=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(base + "/predict", headers=headers,
                                 data=json.dumps({"text": "where is my parcel", "model": "clf"}).encode())
    try:
        with urllib.request.urlopen(req, timeout=10, context=ctx) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_https_predict_with_key(https_live):
    base, ctx, token, _ = https_live
    code, out = _post(base, ctx, token)
    assert code == 200 and out["label"] == "tracking"
    assert _post(base, ctx)[0] == 401


def test_plain_http_to_https_server_gets_nothing(https_live):
    base, ctx, token, httpd = https_live
    with pytest.raises((urllib.error.URLError, ConnectionError, OSError)):
        urllib.request.urlopen(base.replace("https", "http") + "/health", timeout=5)
    # A client that connects and stalls does not block anyone else: the handshake runs per thread.
    stall = socket.create_connection(("127.0.0.1", httpd.server_address[1]))
    try:
        assert _post(base, ctx, token)[0] == 200
    finally:
        stall.close()
