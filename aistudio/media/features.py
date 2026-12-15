"""Fixed feature extractors for pictures and sound clips.

Pictures (PIL + numpy), 408 numbers:
- a 16x16 greyscale thumbnail (256), so shape and layout count
- an 8-bin histogram per colour channel (24), so colour counts
- an 8-direction edge histogram in each cell of a 4x4 grid (128), so outlines and texture count

Sound (stdlib `wave` + numpy FFT), 68 numbers:
- the loudness in 32 frequency bands, spaced evenly in pitch (log scale), averaged over the clip,
  and how much each band varies over the clip (64)
- loudness and zero-crossing rate (how noisy or hissy it is), each averaged and varied (4)

These are deliberately simple and quick on any computer. Phase 3's neural models do better on hard
pictures and speech; these are for clear-cut jobs such as "is the part scratched", "which of five
products is this" or "was that a knock, a doorbell or a dog".
"""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp")
SOUND_EXTS = (".wav",)
FEATURE_VERSION = 1
MAX_FILE_BYTES = 50 * 1024 * 1024
MAX_PIXELS = 40_000_000
MAX_SECONDS = 30.0
FRAME = 1024
HOP = 512
BANDS = 32


class MediaError(ValueError):
    pass


def _check_size(path: Path) -> None:
    if not path.is_file():
        raise MediaError(f"{path} is not a file")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise MediaError(f"{path.name} is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB")


# ---- pictures ----------------------------------------------------------------------------------------

def image_features(path: str | Path) -> np.ndarray:
    from PIL import Image, UnidentifiedImageError
    path = Path(path)
    _check_size(path)
    try:
        with Image.open(path) as im:
            w, h = im.size
            if w * h > MAX_PIXELS:
                raise MediaError(f"{path.name} is {w}x{h}, more than {MAX_PIXELS:,} pixels")
            im.seek(0)  # first frame of an animation
            rgb = np.asarray(im.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    except UnidentifiedImageError as exc:
        raise MediaError(f"{path.name} is not a picture this tool can read") from exc
    except OSError as exc:
        raise MediaError(f"{path.name} could not be read: {exc}") from exc
    return image_features_from_array(rgb)


def image_features_from_array(rgb: np.ndarray) -> np.ndarray:
    """rgb: 32x32x3 floats in 0..1."""
    grey = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    thumb = grey.reshape(16, 2, 16, 2).mean(axis=(1, 3)).ravel()
    thumb = thumb - thumb.mean()
    colour = np.concatenate([np.histogram(rgb[..., c], bins=8, range=(0.0, 1.0))[0] for c in range(3)])
    colour = colour.astype(np.float32) / (32 * 32)
    gy, gx = np.gradient(grey)
    mag = np.hypot(gx, gy)
    ang = (np.arctan2(gy, gx) + np.pi) / (2 * np.pi)             # 0..1
    bins = np.minimum((ang * 8).astype(int), 7)
    edges = np.zeros((4, 4, 8), dtype=np.float32)
    for cy in range(4):
        for cx in range(4):
            sl = (slice(cy * 8, cy * 8 + 8), slice(cx * 8, cx * 8 + 8))
            edges[cy, cx] = np.bincount(bins[sl].ravel(), weights=mag[sl].ravel(), minlength=8)
    edges = edges.ravel()
    edges /= np.linalg.norm(edges) or 1.0
    return np.concatenate([thumb, colour, edges]).astype(np.float32)


# ---- sound -------------------------------------------------------------------------------------------

def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Mono float samples in -1..1 and the sample rate. Keeps at most MAX_SECONDS."""
    path = Path(path)
    _check_size(path)
    try:
        with wave.open(str(path), "rb") as w:
            rate, ch, width, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
            if rate < 4000 or rate > 192000:
                raise MediaError(f"{path.name} has an unusual sample rate ({rate} Hz)")
            n = min(n, int(MAX_SECONDS * rate))
            raw = w.readframes(n)
    except (wave.Error, EOFError) as exc:
        raise MediaError(f"{path.name} is not a plain WAV file this tool can read: {exc}") from exc
    if width == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8)
        b = b[: len(b) // 3 * 3].reshape(-1, 3)
        v = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        v = np.where(v & 0x800000, v - 0x1000000, v)
        x = v.astype(np.float32) / 8388608.0
    elif width == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise MediaError(f"{path.name} uses {width}-byte samples, which this tool does not read")
    x = x[: len(x) // ch * ch].reshape(-1, ch).mean(axis=1)
    if x.size == 0:
        raise MediaError(f"{path.name} has no sound in it")
    return x, rate


def _band_edges(rate: int) -> np.ndarray:
    freqs = np.fft.rfftfreq(FRAME, 1.0 / rate)
    lo, hi = 60.0, min(8000.0, rate / 2)
    edges = np.geomspace(lo, hi, BANDS + 1)
    return np.searchsorted(freqs, edges)


def sound_features(path: str | Path) -> np.ndarray:
    x, rate = read_wav(path)
    return sound_features_from_samples(x, rate)


def sound_features_from_samples(x: np.ndarray, rate: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if len(x) < FRAME:
        x = np.pad(x, (0, FRAME - len(x)))
    n_frames = 1 + (len(x) - FRAME) // HOP
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(n_frames)[:, None]
    frames = x[idx] * np.hanning(FRAME).astype(np.float32)
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    e = _band_edges(rate)
    bands = np.stack([power[:, e[i]:max(e[i + 1], e[i] + 1)].sum(axis=1) for i in range(BANDS)], axis=1)
    logb = np.log10(bands + 1e-10)
    rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-12)
    zcr = (np.abs(np.diff(np.sign(frames), axis=1)) > 0).mean(axis=1)
    # Drop near-silent frames so a quiet gap does not wash out the sound; keep all if everything is quiet.
    loud = rms > 0.1 * rms.max()
    if loud.sum() >= 1:
        logb, rms, zcr = logb[loud], rms[loud], zcr[loud]
    lrms = np.log10(rms)
    return np.concatenate([logb.mean(axis=0), logb.std(axis=0),
                           [lrms.mean(), lrms.std(), zcr.mean(), zcr.std()]]).astype(np.float32)


KINDS = {
    "image": (IMAGE_EXTS, image_features),
    "sound": (SOUND_EXTS, sound_features),
}
