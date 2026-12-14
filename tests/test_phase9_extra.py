import ast
import re
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from aistudio import provider_http as P
from aistudio.providers import ProviderClient, BudgetExhausted

ROOT = Path(__file__).resolve().parents[1]


def test_mutating_handlers_all_check_permissions():
    src = (ROOT / "aistudio" / "cli_ops.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    mutating = {"cmd_registry", "cmd_sweep", "cmd_track", "cmd_jobs", "cmd_access"}
    found = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in mutating:
            body = ast.get_source_segment(src, node)
            found[node.name] = "_need(" in body
    missing = [n for n, ok in found.items() if not ok]
    assert not missing, f"mutating commands without a role check: {missing}"
    assert set(found) == mutating


def test_openapi_lists_every_served_route():
    serve_src = (ROOT / "aistudio" / "serve.py").read_text(encoding="utf-8")
    routes = set()
    for line in serve_src.splitlines():
        if "self.path" in line and ("==" in line or " in (" in line or "!=" in line or "not in (" in line):
            routes |= set(re.findall(r'"(/[a-z0-9_/]+)"', line))
    spec = (ROOT / "docs" / "openapi.yaml").read_text(encoding="utf-8")
    documented = set(re.findall(r"^  (/[a-z0-9_/]+):", spec, flags=re.M))
    assert routes and routes <= documented, f"undocumented routes: {routes - documented}"


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        assert self.headers["authorization"] == "Bearer test-key-123"
        self.rfile.read(int(self.headers["content-length"]))
        body = b'{"text": "billing", "usage": {"input_tokens": 12, "output_tokens": 3}}'
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def test_http_transport_round_trip_and_budget(tmp_path, monkeypatch):
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv("TEST_PROVIDER_KEY", "test-key-123")
        url = f"http://127.0.0.1:{server.server_port}/v1/messages"
        call = P.make_transport(url, model="m", key_env="TEST_PROVIDER_KEY", network_allowed=True)
        text, tin, tout = call("hello", 16)
        assert (text, tin, tout) == ("billing", 12, 3)
        client = ProviderClient("test", call, price_in_per_mtok=1, price_out_per_mtok=1,
                                monthly_token_budget=10, cache_dir=tmp_path / "c", usage_log=tmp_path / "usage.jsonl")
        with pytest.raises(BudgetExhausted):
            client.call("x" * 400, max_tokens=256)
    finally:
        server.shutdown()


def test_transport_refuses_plain_http_to_remote_host(monkeypatch):
    monkeypatch.setenv("TEST_PROVIDER_KEY", "k")
    with pytest.raises(P.TransportError, match="https"):
        P.make_transport("http://example.com/x", model="m", key_env="TEST_PROVIDER_KEY", network_allowed=True)


def test_transport_needs_key_in_environment(monkeypatch):
    monkeypatch.delenv("MISSING_KEY_VAR", raising=False)
    with pytest.raises(P.TransportError, match="MISSING_KEY_VAR"):
        P.make_transport("https://api.example.com/x", model="m", key_env="MISSING_KEY_VAR", network_allowed=True)
