"""Stdlib HTTP transport for the ProviderClient. The API key is read from an environment variable
at call time and never stored, logged or printed. Plain http is allowed only to loopback addresses,
so a key cannot be sent in the clear to another host."""
from __future__ import annotations

import ipaddress
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Callable

from aistudio.providers import TransientError


class TransportError(RuntimeError):
    pass


def _check_url(url: str) -> None:
    u = urllib.parse.urlparse(url)
    if u.scheme == "https":
        return
    if u.scheme == "http" and u.hostname:
        try:
            if ipaddress.ip_address(u.hostname).is_loopback:
                return
        except ValueError:
            if u.hostname == "localhost":
                return
    raise TransportError("remote providers need https; plain http is allowed only to loopback")


def make_transport(url: str, *, model: str, key_env: str, timeout: float = 30.0,
                   opener=urllib.request.urlopen, network_allowed: bool = False) -> Callable[[str, int], tuple[str, int, int]]:
    """network_allowed mirrors the privacy.network_allowed setting, which is off by default. Without it no
    request is made and no data leaves the machine."""
    if not network_allowed:
        raise TransportError("network calls are off (privacy.network_allowed is false); nothing is sent")
    _check_url(url)
    if not os.environ.get(key_env):
        raise TransportError(f"set the {key_env} environment variable to use this provider")

    def call(prompt: str, max_tokens: int) -> tuple[str, int, int]:
        key = os.environ.get(key_env)  # read at call time; never kept on the object
        if not key:
            raise TransportError(f"{key_env} was removed from the environment")
        body = json.dumps({"model": model, "max_tokens": max_tokens,
                           "messages": [{"role": "user", "content": prompt}]}).encode("utf-8")
        req = urllib.request.Request(url, data=body, method="POST", headers={
            "content-type": "application/json", "authorization": f"Bearer {key}"})
        try:
            with opener(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504):
                raise TransientError(f"provider returned HTTP {exc.code}") from None
            raise TransportError(f"provider returned HTTP {exc.code}") from None
        except (urllib.error.URLError, TimeoutError) as exc:
            raise TransientError(f"network error: {type(exc).__name__}") from None
        usage = data.get("usage", {})
        return data["text"], int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))

    return call
