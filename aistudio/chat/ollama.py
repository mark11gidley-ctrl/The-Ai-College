"""A small client for the Ollama app on this computer, and Modelfile generation.

Only loopback addresses are allowed (127.0.0.1, ::1, localhost), so a prompt never leaves the machine
through this client. The address comes from the `OLLAMA_HOST` environment variable when it is set,
the way Ollama itself reads it; 0.0.0.0 there means "this machine" and is read as 127.0.0.1.

A Modelfile tells Ollama how to build a model: which weights (a base model name or a GGUF file), an
optional LoRA adapter, a system prompt and sampling parameters. `ollama create <name> -f Modelfile`
then makes it available to `ollama run`, to the Studio's Chat page and to this client.
"""
from __future__ import annotations

import ipaddress
import json
import os
import re
import shutil
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

DEFAULT_HOST = "http://127.0.0.1:11434"
PARAMETERS = {"temperature": float, "top_p": float, "top_k": int, "num_ctx": int, "repeat_penalty": float,
              "seed": int, "num_predict": int}
MODEL_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}(:[a-z0-9._-]{1,32})?$")


class OllamaError(ValueError):
    """A user-fixable problem with Ollama: not running, not installed, or a bad model name."""
    pass


def host_from_env(env: dict | None = None) -> str:
    raw = (env if env is not None else os.environ).get("OLLAMA_HOST", "").strip()
    if not raw:
        return DEFAULT_HOST
    if "://" not in raw:
        raw = "http://" + raw
    u = urllib.parse.urlparse(raw)
    host = u.hostname or "127.0.0.1"
    if host == "0.0.0.0":
        host = "127.0.0.1"
    port = u.port or 11434
    return f"{u.scheme}://{'[' + host + ']' if ':' in host else host}:{port}"


def _check_loopback(url: str) -> None:
    host = urllib.parse.urlparse(url).hostname or ""
    if host == "localhost":
        return
    try:
        if ipaddress.ip_address(host).is_loopback:
            return
    except ValueError:
        pass
    raise OllamaError(f"{host or url} is not this computer; the Ollama client only talks to a local Ollama")


class Ollama:
    def __init__(self, host: str | None = None, *, timeout: float = 120.0,
                 opener: Callable[..., Any] = urllib.request.urlopen):
        self.host = (host or host_from_env()).rstrip("/")
        _check_loopback(self.host)
        self.timeout = timeout
        self.opener = opener

    def _call(self, path: str, body: dict | None = None, timeout: float | None = None) -> dict:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(self.host + path, data=data, method="POST" if body is not None else "GET",
                                     headers={"content-type": "application/json"})
        try:
            with self.opener(req, timeout=timeout or self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8") or "{}")
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = json.loads(exc.read().decode("utf-8")).get("error", "")
            except Exception:
                pass
            raise OllamaError(f"Ollama returned HTTP {exc.code}{': ' + detail if detail else ''}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            raise OllamaError(f"Ollama is not answering at {self.host}. Is the Ollama app running? "
                              f"({type(exc).__name__})") from None

    def available(self) -> bool:
        try:
            self._call("/api/version", timeout=3)
            return True
        except OllamaError:
            return False

    def models(self) -> list[str]:
        return sorted(m.get("name", "") for m in self._call("/api/tags").get("models", []) if m.get("name"))

    def model_size(self, model: str) -> int | None:
        """The model's size on disk in bytes, as Ollama lists it, or None when it isn't listed."""
        for m in self._call("/api/tags").get("models", []):
            if m.get("name") == model and isinstance(m.get("size"), int):
                return m["size"]
        return None

    def memory_in_use(self, model: str) -> int | None:
        """Bytes of memory the model takes while loaded, from Ollama's list of running models, or None when
        it isn't loaded or this Ollama doesn't say."""
        try:
            running = self._call("/api/ps").get("models", [])
        except OllamaError:
            return None
        for m in running:
            if m.get("name") == model and isinstance(m.get("size"), int):
                return m["size"]
        return None

    def chat(self, model: str, messages: list[dict], *, options: dict | None = None) -> str:
        body = {"model": model, "messages": messages, "stream": False}
        if options:
            body["options"] = options
        out = self._call("/api/chat", body)
        msg = out.get("message") or {}
        if "content" not in msg:
            raise OllamaError("Ollama's reply had no message content")
        return msg["content"]

    def ask(self, model: str, prompt: str, *, system: str = "", options: dict | None = None) -> str:
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        return self.chat(model, msgs, options=options)

    def generator(self, model: str, *, system: str = "", options: dict | None = None) -> Callable[[str], str]:
        """A prompt -> text callable, for the eval harness and the dataset builder's teacher."""
        return lambda prompt: self.ask(model, prompt, system=system, options=options)


# ---- Modelfile ----------------------------------------------------------------------------------
def _quote(text: str) -> str:
    if '"""' in text:
        raise OllamaError('the system prompt cannot contain three double quotes in a row')
    return f'"""{text}"""'


def _path_ok(p: str) -> str:
    if any(c in p for c in "\r\n"):
        raise OllamaError("paths in a Modelfile cannot contain line breaks")
    return p


def modelfile(*, base: str | None = None, gguf: str | Path | None = None, adapter: str | Path | None = None,
              system: str = "", parameters: dict | None = None, template: str | None = None) -> str:
    """Modelfile text. Give exactly one of base (an Ollama model name, such as llama3.2:3b) or gguf
    (a merged model file). An adapter (a LoRA in GGUF or safetensors form) needs a base, and must have
    been trained on that same base model."""
    if (base is None) == (gguf is None):
        raise OllamaError("give exactly one of a base model name or a GGUF file")
    if base is not None and not MODEL_NAME.match(base):
        raise OllamaError(f"{base!r} is not a valid Ollama model name")
    if adapter is not None and base is None:
        raise OllamaError("an adapter needs the base model it was trained on")
    lines = [f"FROM {base if base is not None else _path_ok(str(gguf))}"]
    if adapter is not None:
        lines.append(f"ADAPTER {_path_ok(str(adapter))}")
    for k, v in (parameters or {}).items():
        if k not in PARAMETERS:
            raise OllamaError(f"unknown parameter {k!r}; allowed: {', '.join(sorted(PARAMETERS))}")
        lines.append(f"PARAMETER {k} {PARAMETERS[k](v)}")
    if template:
        lines.append(f"TEMPLATE {_quote(template)}")
    if system:
        lines.append(f"SYSTEM {_quote(system)}")
    return "\n".join(lines) + "\n"


def create_command(name: str, modelfile_path: str | Path) -> list[str]:
    if not MODEL_NAME.match(name):
        raise OllamaError(f"{name!r} is not a valid Ollama model name (lower case letters, digits, . _ -)")
    return ["ollama", "create", name, "-f", str(modelfile_path)]


def create(name: str, modelfile_path: str | Path, *, run=subprocess.run, which=shutil.which) -> str:
    """Run `ollama create` on this computer. Needs the Ollama app installed."""
    if which("ollama") is None:
        raise OllamaError("the ollama command was not found; install Ollama from ollama.com, then try again")
    cmd = create_command(name, modelfile_path)
    proc = run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise OllamaError(f"ollama create failed: {(proc.stderr or proc.stdout or '').strip()[-500:]}")
    return name
