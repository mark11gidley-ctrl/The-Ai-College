"""PyTorch model families (roadmap Phase 3). Needs the `torch` extra: pip install "aistudio[torch]".

Two families, both trained from scratch on your own data, so nothing is downloaded:
- tinyformer: a small transformer encoder (default 2 layers, 4 heads, 64 wide) with mean pooling and a
  softmax head. Reads word order, which the n-gram families only see through short n-grams.
- embedhead: a learned sentence embedding (mean of word vectors) with a small two-layer head. Fast on CPU.

Text becomes token ids through a fixed hashing tokenizer (words and punctuation, lower-cased, hashed with
BLAKE2b into `vocab` buckets), so there is no vocabulary file to ship and any runtime can repeat it. The
tokenizer is plain numpy so it works, and is tested, without torch.

Weights are saved through security.model_io (an .npz of arrays, encrypted when the workspace uses a key),
never with torch.save, because loading a pickle can run code.

Device and batch size are picked for you: CUDA, then Apple MPS, then CPU, with a starting batch from
hardware.recommend_batch_size. A CUDA out-of-memory error halves the batch and repeats the epoch.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

TORCH_FAMILIES = ("tinyformer", "embedhead")
PAD, CLS = 0, 1
RESERVED = 2
TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
TOKENIZER = "aicollege-hash/1"
DEFAULTS: dict[str, dict[str, Any]] = {
    "tinyformer": {"dim": 64, "layers": 2, "heads": 4, "max_len": 128, "vocab": 2 ** 14, "epochs": 8, "lr": 1e-3},
    "embedhead": {"dim": 64, "layers": 0, "heads": 0, "max_len": 256, "vocab": 2 ** 15, "epochs": 15, "lr": 3e-3},
}
INSTALL_HINT = ('PyTorch is not installed. Install it with: aistudio setup torch '
                '(or pip install "aistudio[torch]" in a source checkout)')


class TorchMissing(ValueError):
    """torch (or onnx, for export) is not installed. Exit code 1: the fix is an install, not new input."""


def have_torch() -> bool:
    import importlib.util
    return importlib.util.find_spec("torch") is not None


def _torch():
    try:
        import torch
    except ImportError:
        raise TorchMissing(INSTALL_HINT) from None
    return torch


# ---- tokenizer (numpy only) ---------------------------------------------------------------------
def token_id(token: str, vocab: int) -> int:
    h = int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest(), "little")
    return RESERVED + h % (vocab - RESERVED)


def encode(texts: list[str], vocab: int, max_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ids (n x max_len, int64) and mask (n x max_len, int64; 1 = real token). Position 0 is CLS."""
    if vocab <= RESERVED or max_len < 2:
        raise ValueError("vocab must be above 2 and max_len at least 2")
    ids = np.zeros((len(texts), max_len), dtype=np.int64)
    mask = np.zeros((len(texts), max_len), dtype=np.int64)
    for i, t in enumerate(texts):
        toks = [token_id(w, vocab) for w in TOKEN_RE.findall(t.lower())][: max_len - 1]
        row = [CLS, *toks]
        ids[i, : len(row)] = row
        mask[i, : len(row)] = 1
    return ids, mask


def tokenizer_spec(vocab: int, max_len: int) -> dict[str, Any]:
    return {"name": TOKENIZER, "lowercase": True, "pattern": TOKEN_RE.pattern, "hash": "blake2b-64-little",
            "id": "2 + hash % (vocab - 2)", "pad": PAD, "cls_first": CLS, "vocab": vocab, "max_len": max_len}


# ---- device and batch size ----------------------------------------------------------------------
def pick_device(prefer: str = "auto") -> str:
    torch = _torch()
    cuda = torch.cuda.is_available()
    mps = bool(getattr(torch.backends, "mps", None)) and torch.backends.mps.is_available()
    if prefer == "auto":
        return "cuda" if cuda else "mps" if mps else "cpu"
    if prefer not in ("cpu", "cuda", "mps"):
        raise ValueError("device must be auto, cpu, cuda or mps")
    if (prefer == "cuda" and not cuda) or (prefer == "mps" and not mps):
        raise ValueError(f"{prefer} was asked for but this machine has no {prefer.upper()} device that torch can use")
    return prefer


def gpu_memory_gb(device: str) -> float:
    if device != "cuda":
        return 0.0
    torch = _torch()
    return round(torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 1)


def pick_batch_size(family: str, device: str, *, memory_gb: float | None = None, n_examples: int | None = None) -> int:
    """Starting batch: GPU memory tiers from hardware.recommend_batch_size; CPU stays small."""
    from aistudio.hardware import recommend_batch_size
    tier = "transformer-finetune" if family == "tinyformer" else "embedding-head"
    mem = gpu_memory_gb(device) if memory_gb is None else memory_gb
    # tinyformer is far smaller than the DistilBERT the tier assumes, so it gets four times the batch
    batch = recommend_batch_size(mem, tier) * (4 if family == "tinyformer" and device != "cpu" else 1)
    if device == "cpu":
        batch = 16 if family == "tinyformer" else 32
    if n_examples:
        batch = min(batch, max(1, n_examples))
    return batch


def plan(family: str, *, device: str = "auto", n_examples: int | None = None) -> dict[str, Any]:
    if family not in TORCH_FAMILIES:
        raise ValueError(f"unknown torch family {family!r}; choose from {', '.join(TORCH_FAMILIES)}")
    torch = _torch()
    dev = pick_device(device)
    return {"family": family, "device": dev, "batch_size": pick_batch_size(family, dev, n_examples=n_examples),
            "gpu_memory_gb": gpu_memory_gb(dev) or None, "torch": torch.__version__, "defaults": DEFAULTS[family]}


# ---- models -------------------------------------------------------------------------------------
def _build(meta: dict[str, Any]):
    torch = _torch()
    nn = torch.nn

    def pool(x, mask):
        m = mask.unsqueeze(-1).to(x.dtype)
        return (x * m).sum(1) / m.sum(1).clamp(min=1.0)

    class TinyFormer(nn.Module):
        def __init__(self, vocab, max_len, dim, layers, heads, n_classes, dropout=0.1):
            super().__init__()
            self.tok = nn.Embedding(vocab, dim, padding_idx=PAD)
            self.pos = nn.Embedding(max_len, dim)
            layer = nn.TransformerEncoderLayer(dim, heads, dim_feedforward=dim * 2, dropout=dropout,
                                               batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(dim)
            self.head = nn.Linear(dim, n_classes)

        def forward(self, ids, mask):
            pos = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
            x = self.tok(ids) + self.pos(pos)
            x = self.enc(x, src_key_padding_mask=mask == 0)
            return self.head(self.norm(pool(x, mask)))

    class EmbedHead(nn.Module):
        def __init__(self, vocab, dim, n_classes, dropout=0.1):
            super().__init__()
            self.tok = nn.Embedding(vocab, dim, padding_idx=PAD)
            self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.ReLU(), nn.Dropout(dropout),
                                     nn.Linear(dim * 2, n_classes))

        def forward(self, ids, mask):
            return self.mlp(pool(self.tok(ids), mask))

    if meta["family"] == "tinyformer":
        if meta["dim"] % meta["heads"]:
            raise ValueError("dim must be a multiple of heads")
        return TinyFormer(meta["vocab"], meta["max_len"], meta["dim"], meta["layers"], meta["heads"], meta["n_classes"])
    if meta["family"] == "embedhead":
        return EmbedHead(meta["vocab"], meta["dim"], meta["n_classes"])
    raise ValueError(f"unknown torch family {meta['family']!r}")


def _is_oom(exc: BaseException) -> bool:
    return "out of memory" in str(exc).lower()


def train(run_dir: str | Path, family: str, texts: list[str], labels: list[str], *,
          val_texts: list[str] | None = None, val_labels: list[str] | None = None,
          epochs: int | None = None, lr: float | None = None, dim: int | None = None, layers: int | None = None,
          heads: int | None = None, max_len: int | None = None, vocab: int | None = None,
          batch_size: int | None = None, device: str = "auto", seed: int = 0) -> dict[str, Any]:
    """Train a torch family into run_dir. Returns a summary with loss per epoch and validation accuracy."""
    from aistudio.security.model_io import save_model_arrays
    torch = _torch()
    if family not in TORCH_FAMILIES:
        raise ValueError(f"unknown torch family {family!r}; choose from {', '.join(TORCH_FAMILIES)}")
    if len(texts) != len(labels) or not texts:
        raise ValueError("training data must have at least one row, with one label per text")
    label_list = sorted(set(labels))
    if len(label_list) < 2:
        raise ValueError("training data needs at least two different labels")
    d = DEFAULTS[family]
    meta: dict[str, Any] = {
        "family": family, "vocab": vocab or d["vocab"], "max_len": max_len or d["max_len"], "dim": dim or d["dim"],
        "layers": d["layers"] if layers is None else layers, "heads": d["heads"] if heads is None else heads,
        "n_classes": len(label_list), "epochs": epochs or d["epochs"], "lr": lr or d["lr"], "seed": seed,
        "tokenizer": tokenizer_spec(vocab or d["vocab"], max_len or d["max_len"]), "torch": torch.__version__}
    for k in ("vocab", "max_len", "dim", "epochs"):
        if not isinstance(meta[k], int) or meta[k] < 1:
            raise ValueError(f"{k} must be a positive whole number")
    dev = pick_device(device)
    bs = batch_size or pick_batch_size(family, dev, n_examples=len(texts))
    if bs < 1:
        raise ValueError("batch size must be at least 1")

    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = _build(meta).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=meta["lr"], weight_decay=0.01)
    ids_np, mask_np = encode(texts, meta["vocab"], meta["max_len"])
    ids, mask = torch.from_numpy(ids_np), torch.from_numpy(mask_np)
    lid = {lab: i for i, lab in enumerate(label_list)}
    y = torch.tensor([lid[lab] for lab in labels], dtype=torch.long)
    loss_fn = torch.nn.CrossEntropyLoss()
    history: list[float] = []
    started = time.time()
    epoch = 0
    while epoch < meta["epochs"]:
        model.train()
        order = torch.randperm(len(texts), generator=gen)
        total, seen = 0.0, 0
        try:
            for s in range(0, len(texts), bs):
                b = order[s:s + bs]
                opt.zero_grad(set_to_none=True)
                logits = model(ids[b].to(dev), mask[b].to(dev))
                loss = loss_fn(logits, y[b].to(dev))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                total += float(loss.detach()) * len(b)
                seen += len(b)
        except RuntimeError as exc:
            if not _is_oom(exc) or bs == 1:
                raise
            bs = max(1, bs // 2)  # out of graphics memory: halve the batch and repeat this epoch
            if dev == "cuda":
                torch.cuda.empty_cache()
            continue
        history.append(round(total / max(seen, 1), 5))
        epoch += 1

    model = model.cpu().eval()
    run = Path(run_dir)
    run.mkdir(parents=True, exist_ok=True)
    save_model_arrays(run, {k: v.detach().numpy() for k, v in model.state_dict().items()})
    meta.update({"device": dev, "batch_size": bs, "seconds": round(time.time() - started, 2),
                 "n_train": len(texts), "params": int(sum(p.numel() for p in model.parameters()))})
    (run / "family.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    summary: dict[str, Any] = {"run": str(run), "family": family, "device": dev, "batch_size": bs,
                               "loss_per_epoch": history, "params": meta["params"], "seconds": meta["seconds"]}
    if val_texts:
        probs = _probs(model, meta, val_texts)
        pred = [label_list[int(i)] for i in probs.argmax(axis=1)]
        summary["val_accuracy"] = round(float(np.mean([p == t for p, t in zip(pred, val_labels or [])])), 4)
        summary["val_n"] = len(val_texts)
    (run / "result.json").write_text(json.dumps({"labels": label_list, "train": summary}, indent=2), encoding="utf-8")
    return summary


def load(run_dir: str | Path):
    from aistudio.security.model_io import load_model_arrays
    torch = _torch()
    run = Path(run_dir)
    meta = json.loads((run / "family.json").read_text(encoding="utf-8"))
    labels = json.loads((run / "result.json").read_text(encoding="utf-8"))["labels"]
    model = _build(meta)
    arrays = load_model_arrays(run)
    model.load_state_dict({k: torch.from_numpy(np.asarray(v)) for k, v in arrays.items()}, strict=True)
    return model.eval(), labels, meta


def _probs(model, meta: dict[str, Any], texts: list[str], batch: int = 64) -> np.ndarray:
    torch = _torch()
    if not texts:
        return np.zeros((0, meta["n_classes"]))
    ids, mask = encode(texts, meta["vocab"], meta["max_len"])
    out = []
    with torch.no_grad():
        for s in range(0, len(texts), batch):
            logits = model(torch.from_numpy(ids[s:s + batch]), torch.from_numpy(mask[s:s + batch]))
            out.append(torch.softmax(logits.double(), dim=-1).numpy())
    return np.concatenate(out)


def predict_probs(run_dir: str | Path, texts: list[str]) -> tuple[np.ndarray, list[str]]:
    model, labels, meta = load(run_dir)
    return _probs(model, meta, texts), labels


# ---- ONNX export --------------------------------------------------------------------------------
def export_onnx(run_dir: str | Path, out: str | Path, *, force: bool = False) -> dict[str, Any]:
    """Write model.onnx (inputs input_ids and attention_mask, int64 [batch, max_len]; output probabilities)
    and a tokenizer JSON beside it, so ONNX Runtime or any other runtime can repeat the tokenizer."""
    torch = _torch()
    import importlib.util
    if importlib.util.find_spec("onnx") is None:  # torch's exporter needs it
        raise TorchMissing('ONNX export needs the onnx package. Install it with: pip install "aistudio[onnx]"')
    out = Path(out)
    side = out.with_suffix(".tokenizer.json")
    for p in (out, side):
        if p.exists() and not force:
            raise ValueError(f"{p} already exists; pass --force to replace it")
    model, labels, meta = load(run_dir)

    class WithSoftmax(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, input_ids, attention_mask):
            return torch.softmax(self.inner(input_ids, attention_mask), dim=-1)

    ids, mask = encode(["example text"], meta["vocab"], meta["max_len"])
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(WithSoftmax(model).eval(), (torch.from_numpy(ids), torch.from_numpy(mask)), str(out),
                      dynamo=False, input_names=["input_ids", "attention_mask"], output_names=["probabilities"],
                      dynamic_axes={"input_ids": {0: "batch"}, "attention_mask": {0: "batch"},
                                    "probabilities": {0: "batch"}}, opset_version=17)
    side.write_text(json.dumps({"labels": labels, "tokenizer": meta["tokenizer"], "family": meta["family"]},
                               indent=2), encoding="utf-8")
    return {"onnx": str(out), "tokenizer": str(side), "labels": labels, "bytes": out.stat().st_size}
