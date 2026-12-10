import json
import os
import zipfile
from pathlib import Path

import pytest

from aistudio import bundle as B
from aistudio import maintenance as M


def _fake_run(root: Path) -> Path:
    run = root / "runs" / "r1"
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({"config": {"lr": 0.05}}))
    (run / "result.json").write_text(json.dumps({"status": "done", "steps": 3, "best_val_loss": 0.1,
                                                  "labels": ["a", "b"], "data_hash": "h", "config_hash": "c"}))
    (run / "model_state.npz").write_bytes(b"weights")
    return run


def test_bundle_roundtrip_and_checksums(tmp_path, monkeypatch):
    monkeypatch.delenv("AISTUDIO_KEY", raising=False)
    run = _fake_run(tmp_path)
    out = tmp_path / "r1.aisb"
    B.export_bundle(run, out)
    assert B.verify_bundle(out)["ok"]
    B.import_bundle(out, tmp_path / "imported")
    assert (tmp_path / "imported" / "model_state.npz").read_bytes() == b"weights"


def test_tampered_bundle_refused_before_writing(tmp_path, monkeypatch):
    monkeypatch.delenv("AISTUDIO_KEY", raising=False)
    run = _fake_run(tmp_path)
    out = tmp_path / "r1.aisb"
    B.export_bundle(run, out)
    # rewrite the weights entry with different bytes, keeping the manifest
    with zipfile.ZipFile(out) as z:
        items = {n: z.read(n) for n in z.namelist()}
    items["model_state.npz"] = b"tampered"
    with zipfile.ZipFile(out, "w") as z:
        for n, d in items.items():
            z.writestr(n, d)
    dest = tmp_path / "imported"
    with pytest.raises(B.BundleError, match="checksum mismatch"):
        B.import_bundle(out, dest)
    assert not dest.exists()


def test_import_refuses_non_empty_destination(tmp_path, monkeypatch):
    monkeypatch.delenv("AISTUDIO_KEY", raising=False)
    run = _fake_run(tmp_path)
    out = tmp_path / "r1.aisb"
    B.export_bundle(run, out)
    dest = tmp_path / "busy"
    dest.mkdir()
    (dest / "keep.txt").write_text("mine")
    with pytest.raises(B.BundleError, match="not empty"):
        B.import_bundle(out, dest)
    assert (dest / "keep.txt").read_text() == "mine"


def test_encrypted_bundle_needs_key(tmp_path, monkeypatch):
    from aistudio.security.crypto import generate_key
    monkeypatch.setenv("AISTUDIO_KEY", generate_key())
    run = _fake_run(tmp_path)
    out = tmp_path / "r1.aisb"
    B.export_bundle(run, out)
    assert out.read_bytes().startswith(b"AIS1")
    monkeypatch.delenv("AISTUDIO_KEY")
    with pytest.raises(B.BundleError, match="encrypted"):
        B.verify_bundle(out)


def test_cache_prune_requires_confirmation(tmp_path):
    cache = tmp_path / "cache"
    (cache / "entry1").mkdir(parents=True)
    (cache / "entry1" / "idx.npy").write_bytes(b"x")
    dry = M.cache_prune(cache, dry_run=True)
    assert dry["count"] == 1 and (cache / "entry1").exists()
    with pytest.raises(PermissionError):
        M.cache_prune(cache, dry_run=False, confirm=False)
    assert (cache / "entry1").exists()
    M.cache_prune(cache, dry_run=False, confirm=True)
    assert not (cache / "entry1").exists()


def test_completion_scripts_list_commands():
    from aistudio.cli import build_parser
    p = build_parser()
    for shell in ("bash", "zsh", "powershell"):
        script = M.completion_script(shell, p)
        assert "export" in script and "cache" in script
