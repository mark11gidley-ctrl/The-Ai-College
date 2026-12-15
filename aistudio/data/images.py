"""Image folders: scan root/<label>/*.png|jpg|..., detect corrupt files, perceptual hashes,
near-duplicate clusters, and a manifest.

Perceptual hash: 8x8 average hash (64 bits). Two images within Hamming distance 5 are
treated as near-duplicates. Pairwise comparison is O(n^2): fine up to a few thousand
images, not for millions (documented in docs/limitations.md).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from aistudio.data.schema import Record

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}
NEAR_DUP_DISTANCE = 5


def average_hash(img: Image.Image) -> int:
    small = img.convert("L").resize((8, 8), Image.Resampling.LANCZOS)
    pixels = small.tobytes()  # one byte per pixel in mode L; avoids the deprecated getdata()
    mean = sum(pixels) / len(pixels)
    bits = 0
    for p in pixels:
        bits = (bits << 1) | (1 if p >= mean else 0)
    return bits


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def scan_folder(root: str | Path) -> dict:
    root = Path(root)
    items, corrupt = [], []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue
        rel = path.relative_to(root)
        label = rel.parts[0] if len(rel.parts) > 1 else "unlabeled"
        try:
            with Image.open(path) as probe:
                probe.verify()  # detects truncated or damaged files without decoding everything
            with Image.open(path) as img:
                width, height, mode = img.size[0], img.size[1], img.mode
                ahash = average_hash(img)
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            corrupt.append({"path": rel.as_posix(), "problem": type(exc).__name__})
            continue
        items.append({"path": rel.as_posix(), "label": label,
                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                      "ahash": f"{ahash:016x}", "width": width, "height": height, "mode": mode})
    return {"items": items, "corrupt": corrupt}


def near_duplicate_clusters(items: list[dict], max_distance: int = NEAR_DUP_DISTANCE) -> list[list[str]]:
    parent = list(range(len(items)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    hashes = [int(it["ahash"], 16) for it in items]
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if hamming(hashes[i], hashes[j]) <= max_distance:
                parent[find(i)] = find(j)
    groups: dict[int, list[str]] = {}
    for i, it in enumerate(items):
        groups.setdefault(find(i), []).append(it["path"])
    return [g for g in groups.values() if len(g) > 1]


def exact_duplicates(items: list[dict]) -> list[list[str]]:
    by_hash: dict[str, list[str]] = {}
    for it in items:
        by_hash.setdefault(it["sha256"], []).append(it["path"])
    return [g for g in by_hash.values() if len(g) > 1]


def write_manifest(path: str | Path, items: list[dict]) -> int:
    with Path(path).open("w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, sort_keys=True) + "\n")
    return len(items)


def to_records(items: list[dict]) -> list[Record]:
    return [Record(text=f"image:{it['path']}", label=it["label"], id=it["sha256"][:16],
                   meta={"ahash": it["ahash"], "width": it["width"], "height": it["height"]})
            for it in items]
