"""Run a text specialist anywhere: a single Python file (a Raspberry Pi, any computer with Python 3)
or a single JavaScript or HTML file (a browser, a phone, Node). No numpy, no install, no network.

The exported file holds the labels, the abstain threshold and only the weights the model actually uses,
and repeats the College's tokeniser and hashing exactly, so it gives the same answers as the College.
Only logistic-regression runs can be exported this way; encrypted runs are refused, because the export
would be a plain copy of the weights.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from aistudio.text import STOPWORDS

FORMAT = "aicollege-portable/1"
TARGETS = ("python", "js", "html")


class PortableError(ValueError):
    pass


def model_data(run: str | Path) -> dict:
    from aistudio.config import RunConfig
    from aistudio.families import family_of
    from aistudio.inference import get_threshold
    from aistudio.security.model_io import ENC, load_model_arrays
    run = Path(run)
    if not (run / "result.json").exists():
        raise PortableError(f"{run} is not a finished run")
    if family_of(run) != "logreg":
        raise PortableError(f"{run} is a {family_of(run)} model; only logreg runs can be exported this way")
    if (run / ENC).exists():
        raise PortableError(f"{run} is encrypted; exporting it would leave a plain copy of the weights")
    cfg = RunConfig.from_dict(json.loads((run / "config.json").read_text(encoding="utf-8"))["config"])
    labels = json.loads((run / "result.json").read_text(encoding="utf-8"))["labels"]
    arrs = load_model_arrays(run)
    W, b = arrs["W"].astype(np.float32), arrs["b"].astype(np.float32)
    used = np.flatnonzero(np.any(W != 0, axis=0))
    weights = {str(int(i)): [float(f"{x:.7g}") for x in W[:, i]] for i in used}
    return {"format": FORMAT, "labels": list(labels), "threshold": get_threshold(run),
            "n_max": int(cfg.train.ngram_max), "n_features": int(cfg.train.n_features),
            "stopwords": sorted(STOPWORDS), "bias": [float(f"{x:.7g}") for x in b], "weights": weights,
            "name": run.name}


def _json(data: dict) -> str:
    # Safe inside a <script> tag as well as in source code.
    return json.dumps(data, separators=(",", ":")).replace("</", "<\\/").replace(" ", "\\u2028") \
        .replace(" ", "\\u2029")


PY_TEMPLATE = '''#!/usr/bin/env python3
"""A text specialist exported from The Ai College. Needs only Python 3.8 or newer.

    python3 {name}.py "where is my parcel"
    echo "where is my parcel" | python3 {name}.py
    from {name} import predict
"""
import hashlib
import json
import math
import re
import sys

MODEL = json.loads(r"""__DATA__""")
_TOKEN = re.compile(r"[a-z0-9']+")
_STOP = frozenset(MODEL["stopwords"])


def _features(text):
    toks = [t for t in _TOKEN.findall(text.lower()) if t not in _STOP and len(t) > 1]
    grams = list(toks)
    if MODEL["n_max"] >= 2:
        grams += [a + "_" + b for a, b in zip(toks, toks[1:])]
    if MODEL["n_max"] >= 3:
        grams += [a + "_" + b + "_" + c for a, b, c in zip(toks, toks[1:], toks[2:])]
    counts = {{}}
    for g in grams:
        h = int.from_bytes(hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest(), "little") % MODEL["n_features"]
        counts[h] = counts.get(h, 0) + 1
    vals = {{i: 1.0 + math.log(c) for i, c in counts.items()}}
    norm = math.sqrt(sum(v * v for v in vals.values())) or 1.0
    return {{i: v / norm for i, v in vals.items()}}


def predict(text):
    z = list(MODEL["bias"])
    for i, v in _features(text).items():
        w = MODEL["weights"].get(str(i))
        if w:
            for c in range(len(z)):
                z[c] += w[c] * v
    top = max(z)
    e = [math.exp(x - top) for x in z]
    s = sum(e)
    p = [x / s for x in e]
    j = max(range(len(p)), key=p.__getitem__)
    unknown = p[j] < MODEL["threshold"]
    return {{"label": "unknown" if unknown else MODEL["labels"][j], "predicted": MODEL["labels"][j],
            "probability": round(p[j], 4), "unknown": unknown}}


if __name__ == "__main__":
    texts = sys.argv[1:] or [line.rstrip("\\n") for line in sys.stdin if line.strip()]
    for t in texts:
        print(json.dumps({{"text": t, **predict(t)}}))
'''

JS_CORE = r'''
const MODEL = __DATA__;
const M64 = (1n << 64n) - 1n;
const IV = [0x6a09e667f3bcc908n, 0xbb67ae8584caa73bn, 0x3c6ef372fe94f82bn, 0xa54ff53a5f1d36f1n,
  0x510e527fade682d1n, 0x9b05688c2b3e6c1fn, 0x1f83d9abfb41bd6bn, 0x5be0cd19137e2179n];
const SIGMA = [
  [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
  [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4], [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
  [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13], [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
  [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11], [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
  [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5], [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0]];
function rotr(x, n) { return ((x >> n) | (x << (64n - n))) & M64; }
function compress(h, block, t, last) {
  const m = [];
  for (let i = 0; i < 16; i++) {
    let w = 0n;
    for (let k = 7; k >= 0; k--) w = (w << 8n) | BigInt(block[i * 8 + k]);
    m.push(w);
  }
  const v = h.concat(IV);
  v[12] ^= BigInt(t);
  if (last) v[14] ^= M64;
  const G = (a, b, c, d, x, y) => {
    v[a] = (v[a] + v[b] + x) & M64; v[d] = rotr(v[d] ^ v[a], 32n);
    v[c] = (v[c] + v[d]) & M64; v[b] = rotr(v[b] ^ v[c], 24n);
    v[a] = (v[a] + v[b] + y) & M64; v[d] = rotr(v[d] ^ v[a], 16n);
    v[c] = (v[c] + v[d]) & M64; v[b] = rotr(v[b] ^ v[c], 63n);
  };
  for (let r = 0; r < 12; r++) {
    const s = SIGMA[r % 10];
    G(0, 4, 8, 12, m[s[0]], m[s[1]]); G(1, 5, 9, 13, m[s[2]], m[s[3]]);
    G(2, 6, 10, 14, m[s[4]], m[s[5]]); G(3, 7, 11, 15, m[s[6]], m[s[7]]);
    G(0, 5, 10, 15, m[s[8]], m[s[9]]); G(1, 6, 11, 12, m[s[10]], m[s[11]]);
    G(2, 7, 8, 13, m[s[12]], m[s[13]]); G(3, 4, 9, 14, m[s[14]], m[s[15]]);
  }
  for (let i = 0; i < 8; i++) h[i] ^= v[i] ^ v[i + 8];
}
// BLAKE2b with an 8-byte digest, read little-endian: the same number as the College's stable_hash.
function hash64(str) {
  const data = new TextEncoder().encode(str);
  const h = IV.slice();
  h[0] ^= 0x01010000n ^ 8n;
  let off = 0;
  while (data.length - off > 128) {
    compress(h, data.subarray(off, off + 128), off + 128, false);
    off += 128;
  }
  const last = new Uint8Array(128);
  last.set(data.subarray(off));
  compress(h, last, data.length, true);
  return h[0];
}
const STOP = new Set(MODEL.stopwords);
function features(text) {
  const toks = (text.toLowerCase().match(/[a-z0-9']+/g) || []).filter(t => !STOP.has(t) && t.length > 1);
  const grams = toks.slice();
  if (MODEL.n_max >= 2) for (let i = 0; i + 1 < toks.length; i++) grams.push(toks[i] + "_" + toks[i + 1]);
  if (MODEL.n_max >= 3) for (let i = 0; i + 2 < toks.length; i++) grams.push(toks[i] + "_" + toks[i + 1] + "_" + toks[i + 2]);
  const counts = new Map();
  const nf = BigInt(MODEL.n_features);
  for (const g of grams) {
    const k = Number(hash64(g) % nf);
    counts.set(k, (counts.get(k) || 0) + 1);
  }
  let norm = 0;
  const vals = new Map();
  for (const [k, c] of counts) { const v = 1 + Math.log(c); vals.set(k, v); norm += v * v; }
  norm = Math.sqrt(norm) || 1;
  for (const [k, v] of vals) vals.set(k, v / norm);
  return vals;
}
function predict(text) {
  const z = MODEL.bias.slice();
  for (const [k, v] of features(text)) {
    const w = MODEL.weights[String(k)];
    if (w) for (let c = 0; c < z.length; c++) z[c] += w[c] * v;
  }
  const top = Math.max(...z);
  const e = z.map(x => Math.exp(x - top));
  const s = e.reduce((a, x) => a + x, 0);
  const p = e.map(x => x / s);
  let j = 0;
  for (let i = 1; i < p.length; i++) if (p[i] > p[j]) j = i;
  const unknown = p[j] < MODEL.threshold;
  return { label: unknown ? "unknown" : MODEL.labels[j], predicted: MODEL.labels[j],
           probability: Math.round(p[j] * 10000) / 10000, unknown };
}
'''

JS_TEMPLATE = ('// A text specialist exported from The Ai College. Works in a browser or with Node 12+.\n'
               '//   node {name}.js "where is my parcel"\n' + JS_CORE + r'''
if (typeof module !== "undefined" && module.exports) module.exports = { predict };
if (typeof require !== "undefined" && typeof module !== "undefined" && require.main === module) {
  for (const t of process.argv.slice(2)) console.log(JSON.stringify(Object.assign({ text: t }, predict(t))));
}
''')

HTML_TEMPLATE = '''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>{title}</title>
<style>body{{font:16px system-ui,sans-serif;max-width:40rem;margin:2rem auto;padding:0 1rem}}
textarea{{width:100%;min-height:6rem;font:inherit}}#out{{font-size:1.4rem;margin-top:1rem}}small{{color:#666}}</style>
</head><body>
<h1>{title}</h1>
<p><small>Runs on this device only. Nothing you type leaves it.</small></p>
<label for="t">Text</label><textarea id="t"></textarea>
<div id="out" aria-live="polite"></div>
<script>{core}
const box = document.getElementById("t"), out = document.getElementById("out");
box.addEventListener("input", () => {{
  if (!box.value.trim()) {{ out.textContent = ""; return; }}
  const r = predict(box.value);
  out.textContent = r.unknown ? "Not sure (closest: " + r.predicted + ")" : r.label + " (" + Math.round(r.probability * 100) + "%)";
}});
</script></body></html>
'''


def export(run: str | Path, target: str, out: str | Path) -> dict:
    if target not in TARGETS:
        raise PortableError(f"target must be one of {TARGETS}")
    data = model_data(run)
    out = Path(out)
    name = out.stem if out.stem.isidentifier() else "specialist"
    payload = _json(data)
    if target == "python":
        if '"""' in payload:   # cannot happen with JSON, but never let data close the string
            raise PortableError("model data cannot be embedded safely")
        text = PY_TEMPLATE.format(name=name).replace("__DATA__", payload)
    elif target == "js":
        text = JS_TEMPLATE.replace("{name}", name).replace("__DATA__", payload)
    else:
        import html
        title = html.escape(f"{data['name']}: a College specialist")
        text = HTML_TEMPLATE.format(title=title, core=JS_CORE.replace("__DATA__", payload))
    out.write_text(text, encoding="utf-8")
    return {"file": str(out), "target": target, "labels": data["labels"], "weights_kept": len(data["weights"]),
            "bytes": out.stat().st_size}


def _cmd(a) -> int:
    from aistudio import exitcodes
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    gate("register", a.run)
    try:
        res = export(a.run, a.to, a.output)
    except PortableError as exc:
        print(str(exc))
        return exitcodes.VALIDATION
    record_action("model.portable", a.run, {"target": a.to, "file": a.output})
    print(json.dumps(res, indent=2))
    return exitcodes.OK


def add_portable_commands(sub) -> None:
    p = sub.add_parser("portable", help="export a text specialist as one Python, JavaScript or HTML file")
    p.add_argument("--run", required=True); p.add_argument("--to", required=True, choices=TARGETS)
    p.add_argument("-o", "--output", required=True)
    p.set_defaults(fn=_cmd)
