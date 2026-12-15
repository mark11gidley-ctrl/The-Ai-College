# Serving

By default `aistudio serve NAME [--port 8765]` binds to `127.0.0.1`, so only this computer can reach it.

## Serving a team on the same network

Any other address (for example `0.0.0.0` or your PC's own address on the office network) is refused unless
both of these are in place:

- **HTTPS:** `--tls-cert cert.pem --tls-key key.pem`. TLS 1.2 or newer only. The handshake runs in each
  request's own thread, so a slow or broken client can't hold up the others.
- **API keys:** a keys file with at least one key that isn't revoked (`aistudio keys issue NAME`). Every
  `/predict` and `/metrics` call then needs `Authorization: Bearer <key>`, and each key has its own rate limit.

```
python3 -m aistudio keys issue team-laptop --scope classify --days 30
python3 -m aistudio serve MODEL_NAME --host 0.0.0.0 --tls-cert cert.pem --tls-key key.pem
```

For a test, a self-signed certificate for your PC's address works (replace the address with yours):

```
openssl req -x509 -newkey rsa:2048 -nodes -days 365 -subj "/CN=192.168.1.20" \
  -addext "subjectAltName=IP:192.168.1.20" -keyout key.pem -out cert.pem
```

Each teammate then trusts `cert.pem` (for example `curl --cacert cert.pem`). For anything that lasts, use a
certificate from your company's own certificate authority. Your PC's firewall must also allow the port;
the app doesn't change firewall settings.

Not covered: serving on the public internet. That needs a proper certificate, a reverse proxy and
monitoring, and is out of scope here.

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
