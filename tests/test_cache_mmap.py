import numpy as np

from aistudio.cache import featurize_cached
from aistudio.train.model import featurize


def test_cache_entries_are_memory_mapped_and_match_fresh_features(tmp_path):
    texts = [f"parcel number {i} is late" for i in range(20)]
    first = featurize_cached(texts, "h1", 2, 2 ** 10, tmp_path)
    entry = next(d for d in tmp_path.iterdir() if d.is_dir() and not d.name.startswith("."))
    assert (entry / "idx.npy").exists() and not list(tmp_path.glob("*.tmp"))
    second = featurize_cached(texts, "h1", 2, 2 ** 10, tmp_path)
    assert isinstance(second[0].idx, np.ndarray)
    assert np.load(entry / "idx.npy", mmap_mode="r").flags.writeable is False
    for a, b, t in zip(first, second, texts):
        fresh = featurize(t, 2, 2 ** 10)
        assert np.array_equal(b.idx, fresh.idx) and np.array_equal(b.val, fresh.val)
        assert np.array_equal(a.idx, fresh.idx)


def test_same_dataset_hash_with_different_texts_never_shares_an_entry(tmp_path):
    a = featurize_cached(["alpha beta", "gamma"], "same", 2, 2 ** 10, tmp_path)
    b = featurize_cached(["delta epsilon zeta", "eta", "theta"], "same", 2, 2 ** 10, tmp_path)
    assert len(a) == 2 and len(b) == 3  # a stale entry would have returned two rows here
