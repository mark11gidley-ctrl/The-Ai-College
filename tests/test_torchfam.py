"""Phase 3: PyTorch families. The tokenizer and the missing-torch paths run everywhere; training,
prediction and export run only where torch (and, for export, onnx) is installed."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from aistudio import torchfam
from aistudio.cli import main

ANIMALS = ["dog", "fox", "owl", "hen", "cow", "pig", "rat", "eel"]
FILLER = ["", "today", "again", "quickly", "at noon", "in the yard", "near the barn", "twice"]


def order_rows():
    """Label depends only on word order: did the cat do the chasing, or was it chased?
    A bag of words sees the same tokens either way, so only an order-aware model can learn it."""
    rows = []
    for a in ANIMALS:
        for f in FILLER:
            rows.append({"text": f"the cat chased the {a} {f}".strip(), "label": "cat_chases"})
            rows.append({"text": f"the {a} chased the cat {f}".strip(), "label": "cat_chased"})
    return rows


def write(path: Path, rows) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


# ---- runs everywhere ----------------------------------------------------------------------------
def test_tokenizer_is_stable_and_bounded():
    ids, mask = torchfam.encode(["Hello, world!", ""], vocab=1000, max_len=4)
    assert ids.shape == (2, 4) and ids.dtype == np.int64
    assert ids[0, 0] == torchfam.CLS and mask[0].tolist() == [1, 1, 1, 1]  # CLS hello , world (cut at 4)
    assert ids[1].tolist() == [torchfam.CLS, 0, 0, 0] and mask[1].tolist() == [1, 0, 0, 0]
    assert all(torchfam.RESERVED <= int(i) < 1000 for i in ids[0, 1:])
    # same text, same ids, in any process: a fixed hash, not Python's salted hash()
    assert torchfam.token_id("hello", 1000) == torchfam.token_id("hello", 1000) == 2 + int.from_bytes(
        __import__("hashlib").blake2b(b"hello", digest_size=8).digest(), "little") % 998
    assert torchfam.encode(["HELLO"], 1000, 4)[0].tolist() == torchfam.encode(["hello"], 1000, 4)[0].tolist()
    with pytest.raises(ValueError):
        torchfam.encode(["x"], vocab=2, max_len=4)


def test_families_list_names_torch_families():
    from aistudio.families import family_names
    assert {"tinyformer", "embedhead"} <= set(family_names())


def test_missing_torch_is_a_clear_user_error(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(sys.modules, "torch", None)  # makes `import torch` fail
    data = write(tmp_path / "d.jsonl", order_rows())
    assert main(["family", "train-torch", "run", str(data)]) == 1
    assert 'pip install "aistudio[torch]"' in capsys.readouterr().err
    assert main(["family", "device"]) == 1
    assert not (tmp_path / "run").exists()


# ---- needs torch --------------------------------------------------------------------------------
try:
    import torch
except ImportError:  # the tests above still run
    torch = None
pytestmark_torch = pytest.mark.skipif(torch is None, reason="PyTorch is not installed")


@pytestmark_torch
def test_device_and_batch_pick():
    assert torchfam.pick_device("cpu") == "cpu"
    assert torchfam.pick_device("auto") in ("cpu", "cuda", "mps")
    with pytest.raises(ValueError):
        torchfam.pick_device("tpu")
    if not torch.cuda.is_available():
        with pytest.raises(ValueError, match="no CUDA"):
            torchfam.pick_device("cuda")
    assert torchfam.pick_batch_size("tinyformer", "cpu") == 16
    assert torchfam.pick_batch_size("embedhead", "cpu") == 32
    assert torchfam.pick_batch_size("tinyformer", "cuda", memory_gb=24) == 256
    assert torchfam.pick_batch_size("tinyformer", "cuda", memory_gb=8) == 64
    assert torchfam.pick_batch_size("embedhead", "cuda", memory_gb=8) == 64
    assert torchfam.pick_batch_size("tinyformer", "cuda", memory_gb=24, n_examples=10) == 10


@pytestmark_torch
def test_tinyformer_learns_word_order_that_a_bag_of_words_cannot(tmp_path):
    rows = order_rows()
    texts, labels = [r["text"] for r in rows], [r["label"] for r in rows]
    s = torchfam.train(tmp_path / "tf", "tinyformer", texts, labels, val_texts=texts, val_labels=labels,
                       epochs=40, device="cpu", seed=1)
    assert s["val_accuracy"] >= 0.95, s
    assert s["loss_per_epoch"][-1] < s["loss_per_epoch"][0]

    torchfam.train(tmp_path / "eh", "embedhead", texts, labels, epochs=5, device="cpu")
    probs, _ = torchfam.predict_probs(tmp_path / "eh", ["the cat chased the dog", "the dog chased the cat"])
    assert np.allclose(probs[0], probs[1])  # same words, so the same answer: it cannot see order


@pytestmark_torch
def test_runs_save_without_pickle_reload_and_repeat(tmp_path):
    from aistudio.families import family_of, predict_probs
    rows = order_rows()
    texts, labels = [r["text"] for r in rows], [r["label"] for r in rows]
    a = torchfam.train(tmp_path / "a", "tinyformer", texts, labels, epochs=3, device="cpu", seed=7)
    b = torchfam.train(tmp_path / "b", "tinyformer", texts, labels, epochs=3, device="cpu", seed=7)
    assert a["loss_per_epoch"] == b["loss_per_epoch"]  # same seed, same run
    run = tmp_path / "a"
    assert family_of(run) == "tinyformer"
    assert sorted(p.name for p in run.iterdir()) == ["family.json", "model_state.npz", "result.json"]
    meta = json.loads((run / "family.json").read_text(encoding="utf-8"))
    assert meta["tokenizer"]["name"] == torchfam.TOKENIZER and meta["params"] > 0
    p1, lab = predict_probs(run, texts[:4])
    p2, _ = predict_probs(tmp_path / "b", texts[:4])
    assert p1.shape == (4, 2) and np.allclose(p1.sum(axis=1), 1) and np.allclose(p1, p2)
    assert lab == sorted(set(labels))


@pytestmark_torch
def test_out_of_memory_halves_the_batch(tmp_path, monkeypatch):
    real_build = torchfam._build
    calls = {"oom": 0}

    def build(meta):
        model = real_build(meta)
        inner = model.forward

        def forward(ids, mask):
            if ids.shape[0] > 8:
                calls["oom"] += 1
                raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
            return inner(ids, mask)
        model.forward = forward
        return model

    monkeypatch.setattr(torchfam, "_build", build)
    rows = order_rows()
    s = torchfam.train(tmp_path / "r", "embedhead", [r["text"] for r in rows], [r["label"] for r in rows],
                       epochs=2, batch_size=32, device="cpu")
    assert s["batch_size"] == 8 and calls["oom"] == 2 and len(s["loss_per_epoch"]) == 2


@pytestmark_torch
def test_bad_training_input_is_refused(tmp_path):
    with pytest.raises(ValueError, match="two different labels"):
        torchfam.train(tmp_path / "r", "tinyformer", ["a", "b"], ["x", "x"], device="cpu")
    with pytest.raises(ValueError, match="multiple of heads"):
        torchfam.train(tmp_path / "r", "tinyformer", ["a", "b"], ["x", "y"], dim=30, heads=4, device="cpu")
    with pytest.raises(ValueError, match="unknown torch family"):
        torchfam.train(tmp_path / "r", "gpt", ["a", "b"], ["x", "y"], device="cpu")


@pytestmark_torch
def test_cli_train_predict_and_main_predict(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    rows = order_rows()
    data = write(tmp_path / "d.jsonl", rows)
    assert main(["family", "train-torch", "run", str(data), "--family", "embedhead", "--epochs", "3",
                 "--val", str(data), "--device", "cpu", "--batch", "16"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["family"] == "embedhead" and out["batch_size"] == 16 and "val_accuracy" in out
    assert main(["family", "predict", "run", "the cat chased the owl"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["label"] in ("cat_chases", "cat_chased")
    assert main(["predict", "text", "--run", "run", "--text", "the owl chased the cat"]) == 0  # the main command too
    assert json.loads(capsys.readouterr().out)["predicted"] in ("cat_chases", "cat_chased")
    assert main(["family", "device", "--device", "cpu"]) == 0
    assert json.loads(capsys.readouterr().out)["batch_size"] == 16
    assert main(["family", "train-torch", "bad", str(data), "--batch", "many"]) == 2


@pytestmark_torch
def test_export_onnx_needs_onnx_and_a_torch_run(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    rows = order_rows()
    torchfam.train(tmp_path / "run", "embedhead", [r["text"] for r in rows], [r["label"] for r in rows],
                   epochs=1, device="cpu")
    from aistudio.families import train_embedbag
    train_embedbag(tmp_path / "eb", [r["text"] for r in rows], [r["label"] for r in rows], epochs=1)
    assert main(["family", "export-onnx", "eb", "-o", "x.onnx"]) == 2
    monkeypatch.setattr("importlib.util.find_spec", lambda name, *a: None if name == "onnx" else object())
    assert main(["family", "export-onnx", "run", "-o", "x.onnx"]) == 1
    assert "aistudio[onnx]" in capsys.readouterr().err


@pytestmark_torch
def test_export_onnx_matches_torch(tmp_path):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    rows = order_rows()
    texts = [r["text"] for r in rows]
    torchfam.train(tmp_path / "run", "tinyformer", texts, [r["label"] for r in rows], epochs=2, device="cpu")
    info = torchfam.export_onnx(tmp_path / "run", tmp_path / "out" / "model.onnx")
    side = json.loads(Path(info["tokenizer"]).read_text(encoding="utf-8"))
    assert side["tokenizer"]["vocab"] == torchfam.DEFAULTS["tinyformer"]["vocab"]
    with pytest.raises(ValueError, match="already exists"):
        torchfam.export_onnx(tmp_path / "run", tmp_path / "out" / "model.onnx")
    ids, mask = torchfam.encode(texts[:5], side["tokenizer"]["vocab"], side["tokenizer"]["max_len"])
    sess = ort.InferenceSession(info["onnx"], providers=["CPUExecutionProvider"])
    got = sess.run(["probabilities"], {"input_ids": ids, "attention_mask": mask})[0]
    want, _ = torchfam.predict_probs(tmp_path / "run", texts[:5])
    assert np.allclose(got, want, atol=1e-4)
