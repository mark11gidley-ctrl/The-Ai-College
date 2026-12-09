import json
from pathlib import Path

import numpy as np
from PIL import Image

from aistudio.cache import featurize_cached
from aistudio.data import Record
from aistudio.data.images import exact_duplicates, near_duplicate_clusters, scan_folder, write_manifest
from aistudio.data.preview import render
from aistudio.train.model import featurize


def _entries(root):
    return [d for d in root.iterdir() if d.is_dir() and not d.name.startswith(".")]


def _img(path: Path, color: int, size=(32, 32)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", size, color=color).save(path)


def test_scan_finds_labels_corrupt_files_and_duplicates(tmp_path):
    root = tmp_path / "imgs"
    _img(root / "cat" / "a.png", 40)
    _img(root / "cat" / "a_copy.png", 40)          # exact duplicate of a.png
    _img(root / "dog" / "b.png", 200)
    (root / "dog" / "broken.png").write_bytes(b"not really a png")
    out = scan_folder(root)
    labels = {i["path"]: i["label"] for i in out["items"]}
    assert labels["cat/a.png"] == "cat" and labels["dog/b.png"] == "dog"
    assert [c["path"] for c in out["corrupt"]] == ["dog/broken.png"]
    dups = exact_duplicates(out["items"])
    assert sorted(dups[0]) == ["cat/a.png", "cat/a_copy.png"]


def test_near_duplicates_cluster_but_different_images_do_not(tmp_path):
    root = tmp_path / "imgs"
    base = np.tile(np.arange(32, dtype=np.uint8) * 8, (32, 1))
    (root / "x").mkdir(parents=True)
    Image.fromarray(base).save(root / "x" / "one.png")
    tweaked = base.copy()
    tweaked[0, 0] = 255 - tweaked[0, 0]          # one changed pixel: a near duplicate
    Image.fromarray(tweaked).save(root / "x" / "two.png")
    Image.fromarray(np.tile(np.arange(32, dtype=np.uint8)[::-1] * 8, (32, 1))).save(root / "x" / "three.png")
    out = scan_folder(root)
    clusters = near_duplicate_clusters(out["items"])
    assert any({"x/one.png", "x/two.png"} <= set(c) for c in clusters)
    assert not any("x/three.png" in c and "x/one.png" in c for c in clusters)


def test_manifest_is_jsonl(tmp_path):
    root = tmp_path / "imgs"
    _img(root / "a" / "1.png", 10)
    items = scan_folder(root)["items"]
    p = tmp_path / "manifest.jsonl"
    assert write_manifest(p, items) == 1
    assert json.loads(p.read_text().splitlines()[0])["label"] == "a"


def test_preview_escapes_record_text():
    recs = [Record(text="<script>alert(1)</script>", label="<b>x</b>")]
    page = render(recs)
    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;" in page and "&lt;b&gt;x&lt;/b&gt;" in page


def test_featurizer_cache_matches_direct_featurization(tmp_path):
    texts = ["where is my parcel", "refund this jacket please", "open on saturday"]
    direct = [featurize(t, 2, 2 ** 12) for t in texts]
    first = featurize_cached(texts, "h:train", 2, 2 ** 12, tmp_path)
    second = featurize_cached(texts, "h:train", 2, 2 ** 12, tmp_path)  # served from disk
    assert len(_entries(tmp_path)) == 1
    for a, b, c in zip(direct, first, second):
        assert np.array_equal(a.idx, b.idx) and np.array_equal(a.val, b.val)
        assert np.array_equal(a.idx, c.idx) and np.array_equal(a.val, c.val)


def test_cache_keys_split_train_and_val(tmp_path):
    texts = ["same text here"]
    featurize_cached(texts, "h:train", 2, 2 ** 12, tmp_path)
    featurize_cached(texts, "h:val", 2, 2 ** 12, tmp_path)
    assert len(_entries(tmp_path)) == 2


def test_concurrent_writers_of_the_same_key_do_not_collide(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    texts = [f"row number {i} with words" for i in range(50)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        outs = list(pool.map(lambda _: featurize_cached(texts, "h:c", 2, 2 ** 12, tmp_path), range(6)))
    assert all(len(o) == 50 for o in outs)
    assert len(_entries(tmp_path)) == 1
    assert not [d for d in tmp_path.iterdir() if d.name.startswith(".")]
