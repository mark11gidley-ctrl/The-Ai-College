import json
import wave

import numpy as np
import pytest
from PIL import Image

from aistudio.cli import main
from aistudio.media.features import (
    MediaError, image_features, read_wav, sound_features, sound_features_from_samples,
)
from aistudio.media.model import MediaModel, find_examples, train
from aistudio.security.classify import write_meta


def _img(path, kind, rng):
    a = np.full((48, 48, 3), 235, np.uint8) + rng.integers(0, 20, (48, 48, 3)).astype(np.uint8)
    yy, xx = np.mgrid[:48, :48]
    cx, cy = rng.integers(16, 32, 2)
    if kind == "circle":
        a[(xx - cx) ** 2 + (yy - cy) ** 2 < 120] = (200, 30, 30)
    elif kind == "square":
        a[cy - 10:cy + 10, cx - 10:cx + 10] = (30, 30, 200)
    else:
        a[(xx // 4) % 2 == 0] = (30, 160, 30)
    Image.fromarray(a).save(path)


def _wav(path, kind, rng, rate=16000, width=2):
    t = np.arange(int(rate * 0.6)) / rate
    if kind == "low":
        x = np.sin(2 * np.pi * rng.uniform(180, 240) * t)
    elif kind == "high":
        x = np.sin(2 * np.pi * rng.uniform(2500, 3200) * t)
    else:
        x = rng.normal(0, 0.5, t.size)
    x = 0.6 * x / max(1e-9, np.abs(x).max()) + rng.normal(0, 0.01, t.size)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(width); w.setframerate(rate)
        if width == 2:
            w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
        else:
            w.writeframes(((np.clip(x, -1, 1) * 127) + 128).astype(np.uint8).tobytes())


def _image_set(root, n=10, seed=0):
    rng = np.random.default_rng(seed)
    for kind in ("circle", "square", "stripes"):
        (root / kind).mkdir(parents=True)
        for i in range(n):
            _img(root / kind / f"{i}.png", kind, rng)
    return root


def _sound_set(root, n=10, seed=0):
    rng = np.random.default_rng(seed)
    for kind in ("low", "high", "hiss"):
        (root / kind).mkdir(parents=True)
        for i in range(n):
            _wav(root / kind / f"{i}.wav", kind, rng)
    return root


def test_image_features_are_fixed_length_and_reject_non_pictures(tmp_path):
    rng = np.random.default_rng(1)
    _img(tmp_path / "a.png", "circle", rng)
    f = image_features(tmp_path / "a.png")
    assert f.shape == (408,) and np.isfinite(f).all()
    (tmp_path / "b.png").write_text("not a picture")
    with pytest.raises(MediaError, match="not a picture"):
        image_features(tmp_path / "b.png")


def test_sound_reader_handles_8_and_16_bit_and_rejects_other_files(tmp_path):
    rng = np.random.default_rng(2)
    _wav(tmp_path / "a.wav", "low", rng, width=2)
    _wav(tmp_path / "b.wav", "low", rng, width=1)
    x16, r = read_wav(tmp_path / "a.wav")
    x8, _ = read_wav(tmp_path / "b.wav")
    assert r == 16000 and abs(x16).max() <= 1 and abs(x8).max() <= 1
    assert sound_features(tmp_path / "a.wav").shape == (68,)
    (tmp_path / "c.wav").write_bytes(b"RIFF....nonsense")
    with pytest.raises(MediaError):
        read_wav(tmp_path / "c.wav")


def test_sound_features_tell_pitch_apart():
    rate = 16000
    t = np.arange(rate) / rate
    low = sound_features_from_samples(np.sin(2 * np.pi * 200 * t), rate)[:32]
    high = sound_features_from_samples(np.sin(2 * np.pi * 3000 * t), rate)[:32]
    assert low.argmax() < high.argmax()
    # very short clips are padded, not refused
    assert sound_features_from_samples(np.zeros(100), rate).shape == (68,)


def test_find_examples_needs_two_labels_with_enough_files(tmp_path):
    rng = np.random.default_rng(3)
    (tmp_path / "only").mkdir()
    for i in range(5):
        _img(tmp_path / "only" / f"{i}.png", "circle", rng)
    with pytest.raises(MediaError, match="at least two"):
        find_examples(tmp_path, "image")
    (tmp_path / "few").mkdir()
    _img(tmp_path / "few" / "0.png", "square", rng)
    with pytest.raises(MediaError, match="too few in: few"):
        find_examples(tmp_path, "image")


def test_image_specialist_learns_shapes_and_reloads(tmp_path):
    data = _image_set(tmp_path / "pics")
    model = train(data, "image", tmp_path / "run", seed=0)
    assert model.labels == ["circle", "square", "stripes"]
    assert model.metrics["accuracy"] >= 0.9 and model.metrics["useful"]
    again = MediaModel.load(tmp_path / "run")
    rng = np.random.default_rng(99)
    _img(tmp_path / "new.png", "square", rng)
    [out] = again.predict_files([tmp_path / "new.png"])
    assert out["predicted"] == "square" and 0 < out["confidence"] <= 1


def test_sound_specialist_learns_tones_and_hiss(tmp_path):
    data = _sound_set(tmp_path / "clips")
    model = train(data, "sound", tmp_path / "run", seed=0)
    assert model.metrics["accuracy"] >= 0.9
    rng = np.random.default_rng(7)
    _wav(tmp_path / "x.wav", "high", rng)
    assert model.predict_files([tmp_path / "x.wav"])[0]["predicted"] == "high"


def test_load_refuses_a_folder_that_is_not_a_media_run(tmp_path):
    with pytest.raises(MediaError, match="no media.json"):
        MediaModel.load(tmp_path)
    (tmp_path / "media.json").write_text(json.dumps({"format": "other"}))
    with pytest.raises(MediaError, match="different version"):
        MediaModel.load(tmp_path)


def test_cli_needs_a_classified_folder_then_trains_and_predicts(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    data = _image_set(tmp_path / "pics", n=6)
    assert main(["image", "train", "--data", "pics", "--run", "runs/shapes"]) == 2
    assert "unclassified" in capsys.readouterr().out
    write_meta(data, "original")
    assert main(["image", "train", "--data", "pics", "--run", "runs/shapes"]) == 0
    capsys.readouterr()
    assert main(["image", "predict", "--run", "runs/shapes", "pics/circle/0.png"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["predicted"] == "circle"
    # a picture specialist is not a sound specialist
    assert main(["sound", "predict", "--run", "runs/shapes", "pics/circle/0.png"]) == 2
    log = (tmp_path / ".aistudio" / "audit.log").read_text()
    assert "image.train" in log


def test_viewer_cannot_train(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = _sound_set(tmp_path / "clips", n=5)
    write_meta(data, "original")
    (tmp_path / ".aistudio").mkdir(exist_ok=True)
    (tmp_path / ".aistudio" / "roles.json").write_text(json.dumps({"owner": "viewer"}))
    assert main(["sound", "train", "--data", "clips", "--run", "runs/s"]) == 3
    assert not (tmp_path / "runs" / "s").exists()
