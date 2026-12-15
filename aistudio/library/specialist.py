"""Specialist files (.aicspec). One zip holding the model, its model card, a test set and a manifest with
a SHA-256 for every file. Packing refuses a missing or unknown licence and any test set or description
that holds personal details. Verifying re-scores the test set on this computer, so a listed score is one
the College checked itself, never just the author's word."""
from __future__ import annotations

import hashlib
import io
import json
import re
import shutil
import tempfile
import time
import zipfile
from collections import Counter
from pathlib import Path

from aistudio.bundle import _run_files

FORMAT = "aicollege-specialist/1"
MAX_BYTES = 200 * 1024 * 1024
MAX_FILES = 40
MIN_TEST = 20
TOLERANCE = 0.005
NAME = re.compile(r"^[a-z0-9][a-z0-9-]{1,59}$")
VERSION = re.compile(r"^\d+\.\d+\.\d+$")
# SPDX ids the library accepts. Anything else is refused rather than guessed at.
LICENCES = {
    "MIT": "", "Apache-2.0": "", "BSD-3-Clause": "", "CC0-1.0": "", "CC-BY-4.0": "",
    "CC-BY-SA-4.0": "derivatives must use the same licence",
    "CC-BY-NC-4.0": "no commercial use",
}
TEST_FILE, CARD_FILE = "holdout.jsonl", "MODEL_CARD.md"


class SpecialistError(ValueError):
    pass


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _read_jsonl(data: bytes) -> list[dict]:
    out = []
    for i, line in enumerate(data.decode("utf-8").splitlines(), 1):
        if line.strip():
            try:
                r = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SpecialistError(f"test set line {i} isn't valid JSON") from exc
            if not isinstance(r, dict) or not isinstance(r.get("text"), str) or not r.get("label"):
                raise SpecialistError(f"test set line {i} needs a text and a label")
            out.append({"text": r["text"], "label": str(r["label"])})
    return out


def privacy_problems(texts: list[str]) -> dict[str, int]:
    """Counts of personal details (emails, phone numbers, card numbers and the like) found in the texts."""
    from aistudio.data.schema import Record
    from aistudio.data.clean import redact
    _, counts = redact([Record(text=t, label="_", id=str(i)) for i, t in enumerate(texts)])
    return {k: v for k, v in counts.items() if v}


def check_licence(licence: str) -> str:
    if licence not in LICENCES:
        raise SpecialistError(f"licence {licence!r} isn't one the library accepts; use one of {sorted(LICENCES)}")
    return LICENCES[licence]


def score(run_dir: str | Path, test: list[dict]) -> dict:
    from aistudio.inference import predict_texts
    preds = predict_texts(run_dir, [r["text"] for r in test], threshold=0.0)
    right = sum(1 for r, p in zip(test, preds) if p["predicted"] == r["label"])
    base = Counter(r["label"] for r in test).most_common(1)[0][1]
    return {"accuracy": round(right / len(test), 4), "baseline": round(base / len(test), 4), "examples": len(test)}


def pack(run_dir: str | Path, test_file: str | Path, out: str | Path, *, name: str, version: str, licence: str,
         author: str, description: str, forked_from: str | None = None) -> dict:
    run = Path(run_dir)
    if not NAME.match(name):
        raise SpecialistError("name may use lower-case letters, digits and dashes (2 to 60)")
    if not VERSION.match(version):
        raise SpecialistError("version must look like 1.0.0")
    check_licence(licence)
    if not author.strip() or len(author) > 80 or not description.strip() or len(description) > 2000:
        raise SpecialistError("give an author (up to 80 characters) and a description (up to 2000)")
    lineage = run / "library.json"
    if lineage.exists():
        parent = json.loads(lineage.read_text(encoding="utf-8"))
        forked_from = forked_from or parent.get("forked_from") or parent.get("from_library")
        if parent.get("licence") == "CC-BY-SA-4.0" and licence != "CC-BY-SA-4.0":
            raise SpecialistError("this specialist comes from one shared under CC-BY-SA-4.0, so it must use that "
                                  "licence too")
    files = _run_files(run)
    if any(k.endswith(".enc") for k in files):
        raise SpecialistError("this run's weights are encrypted; a shared specialist must be readable by others")
    result = json.loads(files["result.json"])
    labels = sorted(result["labels"])
    test_bytes = Path(test_file).read_bytes()
    test = _read_jsonl(test_bytes)
    if len(test) < MIN_TEST:
        raise SpecialistError(f"the test set needs at least {MIN_TEST} examples; it has {len(test)}")
    extra = sorted({r["label"] for r in test} - set(labels))
    if extra:
        raise SpecialistError(f"the test set has labels the model doesn't know: {extra}")
    found = privacy_problems([r["text"] for r in test] + [description, author])
    if found:
        raise SpecialistError(f"personal details found ({', '.join(f'{k}: {v}' for k, v in sorted(found.items()))}); "
                              "remove or redact them before sharing (aistudio data clean)")
    claimed = score(run, test)
    from aistudio.eval.report import model_card
    files[CARD_FILE] = model_card(run).encode("utf-8")
    files[TEST_FILE] = test_bytes
    manifest = {"format": FORMAT, "name": name, "version": version, "licence": licence, "author": author.strip(),
                "description": description.strip(), "labels": labels, "claimed": claimed,
                "forked_from": forked_from, "packed_at": int(time.time()),
                "files": {n: _sha(b) for n, b in sorted(files.items())}}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("manifest.json", json.dumps(manifest, indent=2, sort_keys=True))
        for n, b in sorted(files.items()):
            z.writestr(n, b)
    blob = buf.getvalue()
    out_p = Path(out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_p.with_name(out_p.name + ".tmp")
    tmp.write_bytes(blob)
    tmp.replace(out_p)
    return {"file": str(out_p), "digest": _sha(blob), "name": name, "version": version, "claimed": claimed}


def open_spec(path: str | Path) -> tuple[dict, dict[str, bytes], str]:
    """Reads a specialist file and checks every name and checksum before anything is used."""
    p = Path(path)
    if p.stat().st_size > MAX_BYTES:
        raise SpecialistError("that file is larger than 200 MB")
    raw = p.read_bytes()
    try:
        z = zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile as exc:
        raise SpecialistError("that isn't a specialist file") from exc
    infos = z.infolist()
    if len(infos) > MAX_FILES or sum(i.file_size for i in infos) > MAX_BYTES:
        raise SpecialistError("that file holds too much to be a specialist")
    try:
        manifest = json.loads(z.read("manifest.json"))
    except (KeyError, json.JSONDecodeError) as exc:
        raise SpecialistError("the specialist file has no readable manifest") from exc
    if manifest.get("format") != FORMAT:
        raise SpecialistError(f"unsupported format {manifest.get('format')!r}; expected {FORMAT}")
    listed = manifest.get("files") or {}
    files = {}
    for info in infos:
        n = info.filename
        if n == "manifest.json":
            continue
        if "/" in n or "\\" in n or n.startswith(".") or n not in listed:
            raise SpecialistError(f"unexpected file {n!r} in the specialist; refusing it")
        files[n] = z.read(n)
    for n, digest in listed.items():
        if n not in files:
            raise SpecialistError(f"{n} is listed but missing")
        if _sha(files[n]) != digest:
            raise SpecialistError(f"checksum mismatch for {n}; the file is damaged or was changed")
    for need in ("config.json", "result.json", "model_state.npz", TEST_FILE):
        if need not in files:
            raise SpecialistError(f"the specialist has no {need}")
    if not NAME.match(str(manifest.get("name", ""))) or not VERSION.match(str(manifest.get("version", ""))):
        raise SpecialistError("the specialist's name or version is malformed")
    return manifest, files, _sha(raw)


def model_files(files: dict[str, bytes]) -> dict[str, bytes]:
    return {n: b for n, b in files.items() if n not in (TEST_FILE, CARD_FILE)}


def verify(path: str | Path) -> dict:
    """Checks the file, the licence and privacy, then scores the bundled test set here."""
    manifest, files, digest = open_spec(path)
    check_licence(manifest.get("licence", ""))
    test = _read_jsonl(files[TEST_FILE])
    if len(test) < MIN_TEST:
        raise SpecialistError(f"the test set needs at least {MIN_TEST} examples")
    found = privacy_problems([r["text"] for r in test] + [manifest.get("description", "")])
    if found:
        raise SpecialistError(f"personal details found in the shared test set or description: {sorted(found)}")
    tmp = Path(tempfile.mkdtemp(prefix="aicspec-"))
    try:
        for n, b in model_files(files).items():
            (tmp / n).write_bytes(b)
        got = score(tmp, test)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    claimed = (manifest.get("claimed") or {}).get("accuracy")
    matches = isinstance(claimed, (int, float)) and abs(got["accuracy"] - claimed) <= TOLERANCE
    return {"name": manifest["name"], "version": manifest["version"], "digest": digest,
            "licence": manifest["licence"], "licence_note": LICENCES[manifest["licence"]],
            "claimed": claimed, "verified": got, "matches_claim": matches,
            "beats_baseline": got["accuracy"] > got["baseline"] + 0.1, "manifest": manifest}
