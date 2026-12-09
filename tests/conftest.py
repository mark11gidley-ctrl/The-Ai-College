import pytest


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    """Keep the featurizer cache out of the repository during tests."""
    monkeypatch.setenv("AISTUDIO_CACHE", str(tmp_path / "featcache"))
