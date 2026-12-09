# Serving

Local only. `aistudio serve NAME [--port 8765]` binds to `127.0.0.1`. A non-loopback address is refused in code, because there is no authentication. Serving to other people would need auth, TLS, and audit changes first (Q10).

Endpoints:
- `GET /health` → `{"status": "ok", "models": [...]}`
- `POST /predict` with `{"text": "...", "model": "NAME"}` → label and probabilities. Header `X-Request-Id` makes traffic-split routing reproducible.
- `GET /metrics` → request, error, and rate-limit counts; per-version counts; mean latency.

Behaviour:
- Only production versions are served, and each one's checksum is verified at startup.
- Requests run in micro-batches (up to 16, waiting at most 10 ms).
- Per-model token bucket: 20 requests burst, 10 per second. Over the limit → HTTP 429.
- Bodies over 64 KB → HTTP 413.
- Streaming with cancellation is not implemented: the classifier returns one label, so there is nothing to stream.
