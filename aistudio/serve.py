"""Local serving: micro-batched predictions over HTTP, traffic splits, rate limits, metrics.

Standard library only (http.server). By default binding is restricted to loopback addresses,
because the app serves only its owner (see docs/serving.md). Serving a team on the same network
is allowed only with HTTPS (a TLS certificate and key) and an API key file with at least one live
key; without both, a non-loopback bind is refused rather than left open.

Not implemented: streaming responses with cancellation. The classifier returns one label per
request, so there is nothing to stream; that feature belongs with a generative model, which
needs torch and is not available here.
"""
from __future__ import annotations

import hashlib
import ipaddress
import json
import queue
import ssl
import threading
import time
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from aistudio.apikeys import RateLimiter
from pathlib import Path
from typing import Callable

import numpy as np

from aistudio.registry import Registry, read_safetensors
from aistudio.train.model import LogReg, featurize, softmax

MAX_BODY = 64 * 1024
DRAIN_CAP = 1024 * 1024
API_VERSION = "1"
MAX_BATCH = 32


def _is_loopback(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


def _check_loopback(host: str) -> None:
    if not _is_loopback(host):
        raise ValueError(f"refusing to bind {host!r}: serving is limited to loopback because it has no authentication")


def _keys_present(api_keys_file: str | None) -> bool:
    if not api_keys_file or not Path(api_keys_file).exists():
        return False
    try:
        data = json.loads(Path(api_keys_file).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    keys = data.get("keys", {}) if isinstance(data, dict) else {}
    return any(isinstance(k, dict) and not k.get("revoked") for k in keys.values())


def check_network_bind(host: str, *, tls_cert: str | None, tls_key: str | None, api_keys_file: str | None) -> None:
    """Serving beyond this computer (a team on the same network) is allowed only with HTTPS and API keys,
    so every request is encrypted and every caller is known and rate limited."""
    if _is_loopback(host):
        return
    missing = []
    if not (tls_cert and tls_key):
        missing.append("a TLS certificate and key (--tls-cert, --tls-key)")
    if not _keys_present(api_keys_file):
        missing.append("an API key file with at least one key (aistudio keys issue)")
    if missing:
        raise ValueError(f"refusing to bind {host!r} beyond this computer (not a loopback address) without "
                         + " and ".join(missing))


def tls_context(cert: str, key: str) -> ssl.SSLContext:
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    try:
        ctx.load_cert_chain(cert, key)
    except (OSError, ssl.SSLError) as exc:
        raise ValueError(f"could not load the TLS certificate and key: {exc}") from None
    return ctx


class TokenBucket:
    def __init__(self, capacity: float, refill_per_sec: float, clock: Callable[[], float] = time.monotonic):
        self.capacity, self.rate, self.clock = capacity, refill_per_sec, clock
        self.tokens, self.last = capacity, clock()
        self.lock = threading.Lock()

    def allow(self) -> bool:
        with self.lock:
            now = self.clock()
            self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.rate)
            self.last = now
            if self.tokens >= 1:
                self.tokens -= 1
                return True
            return False


class Batcher:
    """Groups concurrent requests into one model call of up to max_batch items, waiting at most max_wait."""

    def __init__(self, fn: Callable[[list], list], max_batch: int = 16, max_wait: float = 0.01):
        self.fn, self.max_batch, self.max_wait = fn, max_batch, max_wait
        self.q: queue.Queue = queue.Queue()
        self.batch_sizes: list[int] = []
        threading.Thread(target=self._loop, daemon=True).start()

    def submit(self, item) -> Future:
        fut: Future = Future()
        self.q.put((item, fut))
        return fut

    def _loop(self):
        while True:
            item, fut = self.q.get()
            batch = [(item, fut)]
            deadline = time.monotonic() + self.max_wait
            while len(batch) < self.max_batch:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    batch.append(self.q.get(timeout=remaining))
                except queue.Empty:
                    break
            self.batch_sizes.append(len(batch))
            try:
                outs = self.fn([b[0] for b in batch])
                for (_, f), out in zip(batch, outs):
                    f.set_result(out)
            except Exception as exc:  # propagate to every waiter rather than dying silently
                for _, f in batch:
                    f.set_exception(exc)


class ModelSlot:
    def __init__(self, name: str, version: int, entry: dict, weights_path: Path):
        self.name, self.version = name, version
        self.labels = entry["labels"]
        self.ngram_max, self.n_features = entry["ngram_max"], entry["n_features"]
        arrs, _ = read_safetensors(weights_path)
        self.model = LogReg(self.n_features, len(self.labels))
        self.model.load_arrays({k: arrs[k] for k in ("W", "b")} | {
            "mW": np.zeros_like(arrs["W"]), "vW": np.zeros_like(arrs["W"]),
            "mb": np.zeros_like(arrs["b"]), "vb": np.zeros_like(arrs["b"])}, 0)
        self.batcher = Batcher(self._predict_batch)

    def _predict_batch(self, texts: list[str]) -> list[dict]:
        ex = [featurize(t, self.ngram_max, self.n_features) for t in texts]
        probs = softmax(self.model.logits(ex).astype(np.float64))
        return [{"label": self.labels[int(p.argmax())],
                 "probs": {lab: round(float(v), 6) for lab, v in zip(self.labels, p)}} for p in probs]


class Server:
    def __init__(self, registry: Registry, names: list[str], *, split: dict[str, dict[int, float]] | None = None,
                 rate_capacity: float = 20, rate_refill: float = 10, api_keys_file: str | None = None,
                 key_rate_capacity: float = 10, key_rate_refill: float = 5, audit=None):
        self.metrics = {"requests": 0, "errors": 0, "rate_limited": 0, "by_version": {}, "latency_ms_sum": 0.0,
                        "auth_denied": 0, "key_rate_limited": 0}
        # API keys (Phase 7). When a keys file is given, /predict and /metrics need a key with the
        # `classify` scope, and each key has its own rate limit on top of the global one.
        self.api_keys_file = api_keys_file
        self.key_limiter = RateLimiter(int(key_rate_capacity), key_rate_refill) if api_keys_file else None
        self.audit = audit
        self.lock = threading.Lock()
        self.slots: dict[str, dict[int, ModelSlot]] = {}
        self.split: dict[str, dict[int, float]] = {}
        self.buckets: dict[str, TokenBucket] = {}
        for name in names:
            prod = registry.production_version(name)
            if prod is None:
                raise ValueError(f"{name} has no production version to serve")
            versions = {prod}
            weights = (split or {}).get(name, {prod: 1.0})
            versions |= {v for v in weights}
            self.slots[name] = {}
            for v in sorted(versions):
                entry = registry.get(name, v)
                if not registry.verify(name, v):
                    raise ValueError(f"{name} v{v} fails its checksum; refusing to serve it")
                path = registry.root / name / f"v{v}" / "model.safetensors"
                self.slots[name][v] = ModelSlot(name, v, entry, path)
            self.split[name] = weights
            self.buckets[name] = TokenBucket(rate_capacity, rate_refill)

    def authorise(self, header: str | None, scope: str) -> str | None:
        """Returns the key name when the request may proceed, None when no keys are configured.
        Raises KeyError_ with a reason when the key is missing, unknown, revoked, expired or lacks the scope."""
        if not self.api_keys_file:
            return None
        from aistudio import apikeys
        token = (header or "")[7:] if (header or "").startswith("Bearer ") else ""
        if not token:
            raise apikeys.KeyError_("missing API key (send Authorization: Bearer <key>)")
        return apikeys.verify(self.api_keys_file, token, scope)["name"]

    def _pick_version(self, name: str, request_id: str) -> int:
        weights = self.split[name]
        point = int(hashlib.sha256(request_id.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
        acc = 0.0
        for v, w in sorted(weights.items()):
            acc += w
            if point <= acc:
                return v
        return max(weights, key=weights.get)

    def predict(self, name: str, text: str, request_id: str) -> tuple[int, dict]:
        if name not in self.slots:
            raise KeyError(name)
        if not self.buckets[name].allow():
            with self.lock:
                self.metrics["rate_limited"] += 1
            raise PermissionError("rate limit exceeded")
        version = self._pick_version(name, request_id)
        t0 = time.monotonic()
        try:
            out = self.slots[name][version].batcher.submit(text).result(timeout=10)
        except Exception:
            with self.lock:
                self.metrics["errors"] += 1
            raise
        finally:
            elapsed = (time.monotonic() - t0) * 1000
            with self.lock:
                self.metrics["requests"] += 1
                self.metrics["latency_ms_sum"] += elapsed
                key = f"{name}@v{version}"
                self.metrics["by_version"][key] = self.metrics["by_version"].get(key, 0) + 1
        return version, out

    def models(self) -> list[dict]:
        """The public description of each served model: its versions, traffic split and labels."""
        out = []
        for name in sorted(self.slots):
            prod = max(self.split[name], key=self.split[name].get)
            slot = self.slots[name][prod]
            out.append({"name": name, "labels": list(slot.labels),
                        "versions": sorted(self.slots[name]),
                        "split": {str(v): w for v, w in sorted(self.split[name].items())}})
        return out

    def handler_class(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            def _drain(self):
                # Read an unread request body before an early answer (401, 429, 404). Closing a socket with
                # unread data makes the peer see a reset instead of the answer, which TLS clients do.
                if self.command != "POST" or getattr(self, "_body_read", False):
                    return
                self._body_read = True
                try:
                    length = int(self.headers.get("Content-Length", 0))
                except ValueError:
                    length = 0
                if 0 < length <= MAX_BODY:
                    self.rfile.read(length)
                elif length > MAX_BODY:
                    self.close_connection = True

            def _send(self, code, payload):
                self._drain()
                v1 = getattr(self, "_v1", False)
                if v1 and "error" in payload and isinstance(payload["error"], str):
                    kinds = {400: "bad_request", 401: "unauthorized", 403: "forbidden", 404: "not_found",
                             413: "too_large", 429: "rate_limited", 500: "internal"}
                    payload = {"error": {"code": kinds.get(code, "error"), "message": payload["error"]}}
                body = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                if v1:
                    self.send_header("X-API-Version", API_VERSION)
                self.end_headers()
                self.wfile.write(body)

            def _auth(self) -> tuple[bool, str | None]:
                from aistudio import apikeys
                try:
                    return True, server.authorise(self.headers.get("Authorization"), "classify")
                except apikeys.KeyError_ as exc:
                    with server.lock:
                        server.metrics["auth_denied"] += 1
                    if server.audit is not None:
                        server.audit.append("api", "denied", self.path, {"reason": str(exc)})
                    code = 403 if "scope" in str(exc) else 401
                    self._send(code, {"error": str(exc)})
                    return False, None

            def do_GET(self):
                self._v1 = self.path.startswith("/v1/")
                if self.path in ("/health", "/v1/health"):
                    self._send(200, {"status": "ok", "models": sorted(server.slots)})
                elif self.path in ("/metrics", "/v1/metrics"):
                    ok, _ = self._auth()
                    if not ok:
                        return
                    with server.lock:
                        m = dict(server.metrics)
                    n = max(m["requests"], 1)
                    m["latency_ms_mean"] = round(m.pop("latency_ms_sum") / n, 3)
                    self._send(200, m)
                elif self.path == "/v1/models":
                    ok, _ = self._auth()
                    if ok:
                        self._send(200, {"models": server.models()})
                else:
                    self._send(404, {"error": "not found"})

            def _read_json(self):
                """Returns the parsed body, or None after answering with an error."""
                try:
                    length = int(self.headers.get("Content-Length", 0))
                except ValueError:
                    length = -1
                if length < 0:
                    self.close_connection = True
                    self._body_read = True
                    return self._send(400, {"error": "invalid Content-Length"})
                if length > MAX_BODY:
                    # Read (and drop) the body before answering, up to a cap, so the client sees the 413
                    # instead of a connection reset; beyond the cap, close the connection after answering.
                    left = min(length, DRAIN_CAP)
                    while left > 0:
                        chunk = self.rfile.read(min(left, 65536))
                        if not chunk:
                            break
                        left -= len(chunk)
                    self._body_read = True
                    if length > DRAIN_CAP:
                        self.close_connection = True
                    return self._send(413, {"error": "body too large"})
                self._body_read = True
                try:
                    body = json.loads(self.rfile.read(length) or b"{}")
                except (json.JSONDecodeError, UnicodeDecodeError):
                    return self._send(400, {"error": "invalid JSON"})
                if not isinstance(body, dict):
                    return self._send(400, {"error": "the body must be a JSON object"})
                return body

            def do_POST(self):
                self._v1 = self.path == "/v1/predict"
                if self.path not in ("/predict", "/v1/predict"):
                    return self._send(404, {"error": "not found"})
                ok, key_name = self._auth()
                if not ok:
                    return
                if key_name is not None and not server.key_limiter.allow(key_name):
                    with server.lock:
                        server.metrics["key_rate_limited"] += 1
                    return self._send(429, {"error": "rate limit exceeded for this key"})
                body = self._read_json()
                if body is None:
                    return
                name = body.get("model")
                if self._v1 and "texts" in body:
                    texts = body.get("texts")
                    if "text" in body:
                        return self._send(400, {"error": "give 'text' or 'texts', not both"})
                    if (not isinstance(texts, list) or not 1 <= len(texts) <= MAX_BATCH
                            or not all(isinstance(t, str) and t.strip() for t in texts)):
                        return self._send(400, {"error": f"'texts' must be a list of 1 to {MAX_BATCH} "
                                                         "non-empty strings"})
                else:
                    texts = [body.get("text")]
                    if not isinstance(texts[0], str) or not texts[0].strip():
                        return self._send(400, {"error": "'text' must be a non-empty string"})
                if name is None and len(server.slots) == 1:
                    name = next(iter(server.slots))
                if name not in server.slots:
                    return self._send(404, {"error": f"unknown model {name!r}"})
                # A batch costs one token per text from the key's own limit.
                for _ in texts[1:]:
                    if key_name is not None and not server.key_limiter.allow(key_name):
                        with server.lock:
                            server.metrics["key_rate_limited"] += 1
                        return self._send(429, {"error": "rate limit exceeded for this key"})
                base = self.headers.get("X-Request-Id")
                results = []
                for i, text in enumerate(texts):
                    rid = (f"{base}:{i}" if len(texts) > 1 else base) if base else \
                        hashlib.sha256(text.encode()).hexdigest()
                    try:
                        version, out = server.predict(name, text, rid)
                    except PermissionError:
                        return self._send(429, {"error": "rate limit exceeded"})
                    except Exception as exc:
                        return self._send(500, {"error": type(exc).__name__})
                    results.append({"version": version, **out})
                if self._v1:
                    return self._send(200, {"model": name, "results": results})
                self._send(200, {"model": name, **results[0]})

            def log_message(self, *args):  # keep test and console output quiet
                pass

        return Handler


class TLSServer(ThreadingHTTPServer):
    """Does the TLS handshake in each request's own thread, so a slow or broken client cannot hold up
    the listening socket for everyone else."""
    ssl_context: ssl.SSLContext | None = None
    handshake_timeout = 10.0

    def finish_request(self, request, client_address):
        if self.ssl_context is None:
            return super().finish_request(request, client_address)
        request.settimeout(self.handshake_timeout)
        try:
            tls = self.ssl_context.wrap_socket(request, server_side=True)
        except (ssl.SSLError, OSError):
            return None  # not TLS, or a failed handshake: drop the connection
        try:
            tls.settimeout(None)
            super().finish_request(tls, client_address)
        finally:
            tls.close()


def make_server(registry: Registry, names: list[str], host: str = "127.0.0.1", port: int = 0, *,
                tls_cert: str | None = None, tls_key: str | None = None, **kw) -> tuple[ThreadingHTTPServer, Server]:
    """Loopback needs nothing more. Any other address needs TLS and API keys (see check_network_bind)."""
    if bool(tls_cert) != bool(tls_key):
        raise ValueError("give both --tls-cert and --tls-key, or neither")
    check_network_bind(host, tls_cert=tls_cert, tls_key=tls_key, api_keys_file=kw.get("api_keys_file"))
    ctx = tls_context(tls_cert, tls_key) if tls_cert else None
    srv = Server(registry, names, **kw)
    httpd = TLSServer((host, port), srv.handler_class())
    httpd.ssl_context = ctx
    httpd.scheme = "https" if ctx is not None else "http"
    return httpd, srv
