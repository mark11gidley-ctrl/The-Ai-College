"""Featurizer cache: hashed n-gram features computed once per (dataset, featurizer settings).

Keyed by the dataset content hash, the n-gram range, the feature count, and FEATURIZER_VERSION.
Change the featurizer and bump the version; stale entries are then never read.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

FEATURIZER_VERSION = "1"

if TYPE_CHECKING:  # only for the type hint; a runtime import would cycle through aistudio.train
    from aistudio.train.model import Example


def cache_key(dataset_hash: str, ngram_max: int, n_features: int) -> str:
    raw = f"{dataset_hash}|{ngram_max}|{n_features}|{FEATURIZER_VERSION}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def featurize_cached(texts: list[str], dataset_hash: str, ngram_max: int, n_features: int,
                     cache_dir: str | Path) -> list["Example"]:
    """Cached features are stored as one directory of plain .npy files per key, so they are loaded
    with memory mapping (the OS pages them in on demand instead of copying them into RAM)."""
    # Imported here, not at module top: aistudio.train imports this module, so a top-level import cycles.
    from aistudio.train.model import Example, featurize
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    # The key must identify the exact texts, not just the caller's label for the dataset: the same
    # dataset hash with a different split (or ratio) would otherwise return the wrong features.
    content = hashlib.sha256("\x1f".join(texts).encode("utf-8")).hexdigest()
    entry = cache_dir / cache_key(f"{dataset_hash}|{content}", ngram_max, n_features)
    if entry.is_dir():
        idx = np.load(entry / "idx.npy", mmap_mode="r")
        val = np.load(entry / "val.npy", mmap_mode="r")
        offs = np.load(entry / "offs.npy", mmap_mode="r")
        return [Example(idx[offs[i]:offs[i + 1]], val[offs[i]:offs[i + 1]]) for i in range(len(offs) - 1)]
    ex = [featurize(t, ngram_max, n_features) for t in texts]
    offs = np.zeros(len(ex) + 1, dtype=np.int64)
    offs[1:] = np.cumsum([len(e.idx) for e in ex])
    idx = np.concatenate([e.idx for e in ex]) if ex else np.zeros(0, dtype=np.int64)
    val = np.concatenate([e.val for e in ex]) if ex else np.zeros(0, dtype=np.float32)
    # Write into a private temporary directory, then rename it into place. Parallel trials share a
    # key: whoever renames first wins, and the others discard their copy. Readers never see partial files.
    tmp = cache_dir / f".{entry.name}.{uuid.uuid4().hex}.tmp"
    tmp.mkdir()
    np.save(tmp / "idx.npy", idx)
    np.save(tmp / "val.npy", val)
    np.save(tmp / "offs.npy", offs)
    try:
        os.replace(tmp, entry)
    except OSError:
        shutil.rmtree(tmp, ignore_errors=True)  # another writer already published this key
    return ex
