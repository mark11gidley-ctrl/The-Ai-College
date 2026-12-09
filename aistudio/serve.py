"""Local serving: micro-batched predictions over HTTP, traffic splits, rate limits, metrics.

Standard library only (http.server). Binding is restricted to loopback addresses in code,
because the app serves only its owner (see docs/serving.md). No authentication is implemented,
so a non-loopback bind is refused rather than left open.

Not implemented: streaming responses with cancellation. The classifier returns one label per
request, so there is nothing to stream; that feature belongs with a generative model, which
needs torch and is not available here.
"""
from __future__ import annotations

import hashlib
import ipaddress
import json
import queue
import threading
import time
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable

import numpy as np

from aistudio.registry import Registry, read_safetensors
from aistudio.train.model import LogReg, featurize, softmax

MAX_BODY = 64 * 1024


def _check_loopback(host: str) -> None:
    try:
        if ipaddress.ip_address(host).is_loopback:
            return
    except ValueError:
        if host == "localhost":
            return
    raise ValueError(f"refusing to bind {host!r}: serving is limited to loopback because it has no authentication")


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
                 rate_capacity: float = 20, rate_refill: float = 10):
        self.metrics = {"requests": 0, "errors": 0, "rate_limited": 0, "by_version": {}, "latency_ms_sum": 0.0}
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

    def handler_class(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            def _send(self, code, payload):
                body = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/health":
                    self._send(200, {"status": "ok", "models": sorted(server.slots)})
                elif self.path == "/metrics":
                    with server.lock:
                        m = dict(server.metrics)
                    n = max(m["requests"], 1)
                    m["latency_ms_mean"] = round(m.pop("latency_ms_sum") / n, 3)
                    self._send(200, m)
                else:
                    self._send(404, {"error": "not found"})

            def do_POST(self):
                if self.path != "/predict":
                    return self._send(404, {"error": "not found"})
                length = int(self.headers.get("Content-Length", 0))
                if length > MAX_BODY:
                    return self._send(413, {"error": "body too large"})
                try:
                    body = json.loads(self.rfile.read(length) or b"{}")
                except json.JSONDecodeError:
                    return self._send(400, {"error": "invalid JSON"})
                text = body.get("text")
                name = body.get("model")
                if not isinstance(text, str) or not text.strip():
                    return self._send(400, {"error": "'text' must be a non-empty string"})
                if name is None and len(server.slots) == 1:
                    name = next(iter(server.slots))
                if name not in server.slots:
                    return self._send(404, {"error": f"unknown model {name!r}"})
                rid = self.headers.get("X-Request-Id") or hashlib.sha256(text.encode()).hexdigest()
                try:
                    version, out = server.predict(name, text, rid)
                except PermissionError:
                    return self._send(429, {"error": "rate limit exceeded"})
                except Exception as exc:
                    return self._send(500, {"error": type(exc).__name__})
                self._send(200, {"model": name, "version": version, **out})

            def log_message(self, *args):  # keep test and console output quiet
                pass

        return Handler


def make_server(registry: Registry, names: list[str], host: str = "127.0.0.1", port: int = 0, **kw) -> tuple[ThreadingHTTPServer, Server]:
    _check_loopback(host)
    srv = Server(registry, names, **kw)
    httpd = ThreadingHTTPServer((host, port), srv.handler_class())
    return httpd, srv
