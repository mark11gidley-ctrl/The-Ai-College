import ast
from pathlib import Path

import pytest

from aistudio import provider_http as P

ROOT = Path(__file__).resolve().parents[1] / "aistudio"
# Modules allowed to import network libraries. serve and webui listen on loopback only. provider_http and
# tracking.notify make outbound calls, and each refuses unless privacy.network_allowed is true.
# sourcing_net fetches only approved domains with robots.txt checks, and only when the CLI has checked privacy.network_allowed.
# chat/ollama talks only to the Ollama app on this computer and refuses any non-loopback address.
NETWORK_MODULES = {"provider_http.py", "serve.py", "webui.py", "tracking.py", "sourcing_net.py", "ollama.py"}


def test_provider_transport_refuses_when_network_is_off(monkeypatch):
    monkeypatch.setenv("TEST_KEY_X", "k")
    with pytest.raises(P.TransportError, match="network calls are off"):
        P.make_transport("https://api.example.com/v1", model="m", key_env="TEST_KEY_X")


def test_only_expected_modules_import_network_libraries():
    banned = {"urllib", "socket", "http.client", "requests", "httpx", "ssl"}
    offenders = []
    for path in ROOT.rglob("*.py"):
        if path.name in NETWORK_MODULES:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for n in names:
                if any(n == b or n.startswith(b + ".") for b in banned):
                    offenders.append(f"{path.relative_to(ROOT)}: {n}")
    assert not offenders, f"network libraries imported outside the gated modules: {offenders}"


def test_webhook_notify_refuses_by_default():
    from aistudio.tracking import notify
    with pytest.raises(PermissionError, match="network_allowed"):
        notify("https://hooks.example.com/x", {"event": "x"})
