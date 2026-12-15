"""Client for The Ai College public API, version 1.

Standard library only: copy this one file into your project. Works with `aistudio serve`.

    from aicollege_client import Client
    c = Client("https://ai.example.org:8765", api_key="...")   # or set AICOLLEGE_API_KEY
    c.predict("where is my parcel")          # {"version": 1, "label": "tracking", "probs": {...}}
    c.predict_many(["a", "b"], model="clf")  # one result per text, in order

Plain http:// is allowed only for this computer (localhost), so an API key never crosses a network
unencrypted. Redirects are refused, so the key is never sent anywhere else.
"""
from __future__ import annotations

import ipaddress
import json
import os
import ssl
import urllib.error
import urllib.parse
import urllib.request

__all__ = ["APIError", "Client"]
__version__ = "1.0.0"


class APIError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(f"{status} {code}: {message}")
        self.status, self.code, self.message = status, code, message


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise APIError(code, "redirect_refused", f"the server redirected to {newurl}; not following it")


def _loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class Client:
    def __init__(self, base_url: str, api_key: str | None = None, *, timeout: float = 10.0,
                 cafile: str | None = None):
        u = urllib.parse.urlsplit(base_url)
        if u.scheme not in ("http", "https") or not u.hostname:
            raise ValueError("base_url must look like https://host:port")
        if u.scheme == "http" and not _loopback(u.hostname):
            raise ValueError("use https:// for any server other than this computer")
        if u.username or u.password or u.query or u.fragment:
            raise ValueError("base_url must not hold a user name, password, query or fragment")
        self.base = base_url.rstrip("/")
        self.key = api_key if api_key is not None else os.environ.get("AICOLLEGE_API_KEY")
        self.timeout = timeout
        handlers = [_NoRedirect()]
        if u.scheme == "https":
            handlers.append(urllib.request.HTTPSHandler(context=ssl.create_default_context(cafile=cafile)))
        self._opener = urllib.request.build_opener(*handlers)

    def _call(self, method: str, path: str, body: dict | None = None, request_id: str | None = None):
        headers = {"Accept": "application/json"}
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        if request_id:
            headers["X-Request-Id"] = request_id
        req = urllib.request.Request(self.base + path, data=data, headers=headers, method=method)
        try:
            with self._opener.open(req, timeout=self.timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            try:
                err = json.loads(e.read().decode("utf-8")).get("error", {})
            except ValueError:
                err = {}
            if isinstance(err, str):
                err = {"message": err}
            raise APIError(e.code, err.get("code", "error"), err.get("message", e.reason)) from None

    def health(self) -> dict:
        return self._call("GET", "/v1/health")

    def models(self) -> list[dict]:
        return self._call("GET", "/v1/models")["models"]

    def predict(self, text: str, model: str | None = None, request_id: str | None = None) -> dict:
        body = {"text": text} if model is None else {"text": text, "model": model}
        return self._call("POST", "/v1/predict", body, request_id)["results"][0]

    def predict_many(self, texts: list[str], model: str | None = None, request_id: str | None = None) -> list[dict]:
        body = {"texts": list(texts)} if model is None else {"texts": list(texts), "model": model}
        return self._call("POST", "/v1/predict", body, request_id)["results"]
