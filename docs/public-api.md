# Public API

The serving API has a stable version 1 under `/v1`. Within version 1 the request and answer shapes do
not change; anything new is added beside them. Every answer carries `X-API-Version: 1`. The older routes
(`/predict`, `/health`, `/metrics`) still work as before. The full description is in `docs/openapi.yaml`.

## Start it

    python3 -m aistudio keys issue my-app --scope classify      # prints a key once
    python3 -m aistudio serve support-triage

That serves this computer only. To serve a team on your network, add `--host`, `--tls-cert`,
`--tls-key` and a keys file (see `docs/serving.md`).

## Routes

| Route | What it does | Key needed |
|---|---|---|
| `GET /v1/health` | is it up, and which models it serves | no |
| `GET /v1/models` | each model's labels, versions and traffic split | yes |
| `POST /v1/predict` | `{"text": ...}` or `{"texts": [...]}` (up to 32), with `"model"` when more than one is served | yes |
| `GET /v1/metrics` | request, error, latency and denial counts | yes |

"Key needed" applies when a keys file is in use. An answer to `/v1/predict` is
`{"model": "...", "results": [{"version", "label", "probs"}, ...]}`, one result per text, in order. A
batch counts one request per text against the key's rate limit.

Errors look like `{"error": {"code": "rate_limited", "message": "..."}}`. The codes are `bad_request`,
`unauthorized`, `forbidden`, `not_found`, `too_large`, `rate_limited` and `internal`.

## Clients

Two small clients with no dependencies live in `clients/`. Copy the one you need into your project.

Python (`clients/python/aicollege_client.py`):

    from aicollege_client import Client
    c = Client("https://ai.example.org:8765", api_key="...")   # or set AICOLLEGE_API_KEY
    c.predict("where is my parcel")["label"]
    c.predict_many(["first text", "second text"], model="support-triage")

JavaScript for Node 18+ or a browser (`clients/js/aicollege-client.mjs`):

    import { AiCollegeClient } from "./aicollege-client.mjs";
    const c = new AiCollegeClient("https://ai.example.org:8765", { apiKey: "..." });
    const { label } = await c.predict("where is my parcel");

Both refuse plain `http://` for anything except this computer, so a key never crosses a network
unencrypted, and both refuse redirects, so a key is never sent to another address. For a server with
your organisation's own certificate, the Python client takes `cafile=`. In a browser page, anyone who
can open the page can read its key, so use a key with only the `classify` scope and a short expiry.

## Not included

A hosted public endpoint on the internet, sign-up for outside developers, and billing. Those need a
server, an account and someone to run them.
