"""Training loop: gradient accumulation and clipping, schedules, spike pause,
early stopping, top-K checkpoints, and exact resume.

Determinism contract
--------------------
Given the same config, data and seed, two runs produce bit-identical weights,
including a run that crashes and resumes. This holds because:
  * the epoch permutation is drawn from a seeded Generator whose state is saved,
  * the permutation itself is saved, so a mid-epoch resume reuses it,
  * checkpoints are written only at optimiser-step boundaries, where the
    gradient-accumulation buffer is empty, so nothing is lost mid-step,
  * optimiser moments, the Adam step counter and the spike detector are saved.
"""
from __future__ import annotations

import json
import os
import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..config import RunConfig
from ..data.split import Splits
from .checkpoint import CheckpointError, CheckpointStore, LAST
from .model import Example, LogReg, featurize_all, softmax
from ..cache import featurize_cached
from .optim import SpikeDetector, lr_at


class SimulatedCrash(RuntimeError):
    """Raised by fault injection in tests to emulate a process dying mid-run."""


_PREEMPT = threading.Event()


def _checkpoint_key() -> bytes | None:
    """Encrypt checkpoints when AISTUDIO_KEY is set; an invalid key is an error, not a silent downgrade."""
    if not os.environ.get("AISTUDIO_KEY"):
        return None
    from aistudio.security.crypto import load_key
    return load_key()


def request_preempt() -> None:
    """Ask a running training loop to checkpoint and stop at the next step boundary."""
    _PREEMPT.set()


def clear_preempt() -> None:
    _PREEMPT.clear()


def install_sigterm_handler() -> None:
    """Route SIGTERM to request_preempt. Only valid in the main thread of a process."""
    import signal
    signal.signal(signal.SIGTERM, lambda signum, frame: request_preempt())


class TrainingPaused(RuntimeError):
    def __init__(self, reason: str, step: int):
        super().__init__(f"paused at step {step}: {reason}")
        self.reason = reason
        self.step = step


class BudgetExceeded(TrainingPaused):
    pass


@dataclass
class TrainResult:
    status: str
    steps: int
    epochs_completed: int
    best_val_loss: float | None
    best_checkpoint: str | None
    history: list[dict] = field(default_factory=list)
    spike_events: list[dict] = field(default_factory=list)
    tokens_per_sec: float = 0.0
    elapsed_seconds: float = 0.0
    cost: float = 0.0
    labels: list[str] = field(default_factory=list)
    config_hash: str = ""
    data_hash: str = ""

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def _evaluate(model: LogReg, ex: list[Example], y: np.ndarray, precision: str) -> tuple[float, float]:
    if not ex:
        return float("nan"), float("nan")
    logits = model.logits(ex, precision).astype(np.float64)
    p = softmax(logits)
    loss = float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-12)).mean())
    acc = float((p.argmax(axis=1) == y).mean())
    return loss, acc


def _apply_warm_start(model: LogReg, source: Path, labels: list[str], t) -> None:
    """Start from another run's weights, but only if the label set and featurizer match exactly."""
    from aistudio.security.model_io import load_model_arrays
    src_result = json.loads((source / "result.json").read_text(encoding="utf-8"))
    src_cfg = json.loads((source / "config.json").read_text(encoding="utf-8"))["config"]["train"]
    if src_result["labels"] != labels:
        raise CheckpointError(f"warm start refused: label set differs ({src_result['labels']} vs {labels})")
    if src_cfg["ngram_max"] != t.ngram_max or src_cfg["n_features"] != t.n_features:
        raise CheckpointError("warm start refused: featurizer differs (ngram_max or n_features); "
                              "the hashed features would mean different things")
    arrs = load_model_arrays(source)
    if arrs["W"].shape != model.W.shape:
        raise CheckpointError(f"warm start refused: weight shape {arrs['W'].shape} != {model.W.shape}")
    model.W[:] = arrs["W"]
    model.b[:] = arrs["b"]


def _merge_sparse(parts, n_classes):
    """Sum sparse (uidx, gWu) gradient parts from several micro-batches into one sparse gradient."""
    if not parts:
        return np.zeros(0, np.int64), np.zeros((n_classes, 0), np.float32)
    uidx = np.unique(np.concatenate([p[0] for p in parts]))
    out = np.zeros((n_classes, uidx.size), dtype=np.float32)
    for u, g in parts:
        if u.size:
            out[:, np.searchsorted(uidx, u)] += g
    return uidx, out


def _class_weights(y: np.ndarray, n_classes: int, mode: str) -> np.ndarray:
    """Per-example weights. 'balanced' gives each class the same total weight: N / (C * n_c)."""
    if mode == "none" or y.size == 0:
        return np.ones(y.shape[0], dtype=np.float64)
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    per_class = np.where(counts > 0, y.size / (n_classes * np.maximum(counts, 1)), 0.0)
    return per_class[y]


def train(
    cfg: RunConfig,
    splits: Splits,
    run_dir: str | Path,
    *,
    data_hash: str,
    resume: bool = True,
    fault_at_step: int | None = None,
    log: Callable[[dict], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
    warm_start: str | Path | None = None,
) -> TrainResult:
    t = cfg.train
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    _PREEMPT.clear()  # a stale request from an earlier run must not stop this one
    log = log or (lambda e: None)
    config_hash = cfg.config_hash()
    # Everything needed to reproduce this run, written beside its outputs. No timestamps, so a
    # resumed run rewrites the same bytes.
    from aistudio.env import capture as _capture, git_commit as _git_commit
    (run_dir / "config.json").write_text(json.dumps({
        "config": cfg.to_dict(), "config_hash": config_hash, "data_hash": data_hash,
        "environment": _capture(), "code_commit": _git_commit(),
    }, indent=2, sort_keys=True, default=str), encoding="utf-8")

    labels = sorted({r.label for part in (splits.train, splits.val, splits.test) for r in part})
    lid = {lab: i for i, lab in enumerate(labels)}
    if len({r.label for r in splits.train}) < 2:
        raise ValueError("training needs at least two labels in the training split")

    cache_dir = os.environ.get("AISTUDIO_CACHE", ".aistudio/cache")
    train_ex = featurize_cached([r.text for r in splits.train], f"{data_hash}:train",
                                t.ngram_max, t.n_features, cache_dir)
    y_tr = np.array([lid[r.label] for r in splits.train], dtype=np.int64)
    val_ex = featurize_cached([r.text for r in splits.val], f"{data_hash}:val",
                              t.ngram_max, t.n_features, cache_dir)
    y_va = np.array([lid[r.label] for r in splits.val], dtype=np.int64)
    w_tr = _class_weights(y_tr, len(labels), t.class_weight)

    N = len(train_ex)
    nb = math.ceil(N / t.batch_size)
    steps_per_epoch = math.ceil(nb / t.grad_accum)
    total_steps = steps_per_epoch * t.epochs

    model = LogReg(t.n_features, len(labels))
    store = CheckpointStore(run_dir / "checkpoints", keep_top_k=t.keep_top_k, key=_checkpoint_key())
    if warm_start is not None and not (resume and store.has_last()):
        _apply_warm_start(model, Path(warm_start), labels, t)

    st: dict[str, Any] = dict(step=0, epoch=0, s_in_epoch=0, perm=None, best_val=float("inf"), bad=0,
                              history=[], tokens=0, elapsed=0.0, adam_t=0)
    rng = np.random.Generator(np.random.PCG64(t.seed))
    spike = SpikeDetector(factor=t.spike_factor, sustain=3)

    if resume and store.has_last():
        arrays, meta = store.load(LAST)
        if meta["config_hash"] != config_hash:
            raise CheckpointError("config changed since the checkpoint was written; start a new run or resume with the original config")
        if meta["data_hash"] != data_hash:
            raise CheckpointError("dataset changed since the checkpoint was written; resuming would mix two datasets")
        if meta["labels"] != labels:
            raise CheckpointError("label set changed since the checkpoint was written")
        model.load_arrays(arrays, meta["adam_t"])
        perm_arr = arrays["perm"]
        st.update(step=meta["step"], epoch=meta["epoch"], s_in_epoch=meta["s_in_epoch"],
                  perm=perm_arr.copy() if meta["has_perm"] else None, best_val=meta["best_val"],
                  bad=meta["bad"], history=meta["history"], tokens=meta["tokens"],
                  elapsed=meta["elapsed"], adam_t=meta["adam_t"])
        rng.bit_generator.state = meta["rng_state"]
        spike.load(meta["spike"])
        log({"event": "resumed", "step": st["step"], "epoch": st["epoch"]})
    elif not resume:
        for f in (run_dir / "checkpoints").glob("*"):
            if f.is_file():
                f.unlink()

    def state_arrays() -> dict[str, np.ndarray]:
        arrs = model.state_arrays()
        arrs["perm"] = st["perm"].astype(np.int64) if st["perm"] is not None else np.zeros(0, dtype=np.int64)
        return arrs

    def state_meta(start_clock: float) -> dict[str, Any]:
        return {
            "step": st["step"], "epoch": st["epoch"], "s_in_epoch": st["s_in_epoch"],
            "has_perm": st["perm"] is not None, "best_val": st["best_val"], "bad": st["bad"],
            "history": st["history"], "tokens": st["tokens"], "elapsed": st["elapsed"] + (clock() - start_clock),
            "adam_t": model.t, "rng_state": rng.bit_generator.state, "spike": spike.state(),
            "config_hash": config_hash, "data_hash": data_hash, "labels": labels,
        }

    t0 = clock()
    status = "completed"
    best_file = None
    budget_warned = False

    def save_last():
        store.save(LAST, state_arrays(), state_meta(t0))

    try:
        while st["step"] < total_steps:
            if st["perm"] is None:
                st["perm"] = rng.permutation(N)
            perm = st["perm"]
            mb_lo = st["s_in_epoch"] * t.grad_accum
            mb_hi = min(nb, mb_lo + t.grad_accum)

            loss_sum, count, tokens = 0.0, 0.0, 0
            if t.optimizer == "lazy_adamw":
                parts = []
                gb = np.zeros_like(model.b)
                for k in range(mb_lo, mb_hi):
                    ids = perm[k * t.batch_size:(k + 1) * t.batch_size]
                    batch = [train_ex[i] for i in ids]
                    loss, uidx, gWu, bb = model.sparse_loss_and_grads(batch, y_tr[ids], t.precision,
                                                                      sample_w=w_tr[ids], smoothing=t.label_smoothing)
                    parts.append((uidx, gWu))
                    gb += bb
                    loss_sum += loss
                    count += float(w_tr[ids].sum())
                    tokens += sum(len(ex.idx) for ex in batch)
                uidx_all, gWu_all = _merge_sparse(parts, model.n_classes)
                gWu_all /= count
                gb /= count
                loss_mean = loss_sum / count
                gnorm = float(np.sqrt((gWu_all * gWu_all).sum() + (gb * gb).sum()))
                gW = None
            else:
                gW = np.zeros_like(model.W)
                gb = np.zeros_like(model.b)
                for k in range(mb_lo, mb_hi):
                    ids = perm[k * t.batch_size:(k + 1) * t.batch_size]
                    batch = [train_ex[i] for i in ids]
                    loss, bW, bb = model.loss_and_grads(batch, y_tr[ids], t.precision,
                                                        sample_w=w_tr[ids], smoothing=t.label_smoothing)
                    gW += bW
                    gb += bb
                    loss_sum += loss
                    count += float(w_tr[ids].sum())
                    tokens += sum(len(ex.idx) for ex in batch)
                gW /= count
                gb /= count
                loss_mean = loss_sum / count
                gnorm = float(np.sqrt((gW * gW).sum() + (gb * gb).sum()))

            reason = spike.check(st["step"], loss_mean, gnorm)
            if reason:
                save_last()
                log({"event": "spike", "step": st["step"], "reason": reason})
                raise TrainingPaused(reason, st["step"])

            if t.grad_clip and gnorm > t.grad_clip:
                scale = np.float32(t.grad_clip / (gnorm + 1e-12))
                if gW is None:
                    gWu_all *= scale
                else:
                    gW *= scale
                gb *= scale

            lr = lr_at(st["step"], total_steps, t.lr, t.warmup_steps, t.scheduler)
            if gW is None:
                model.adamw_step_lazy(uidx_all, gWu_all, gb, lr, t.weight_decay)
            else:
                model.adamw_step(gW, gb, lr, t.weight_decay)
            st["tokens"] += tokens
            st["step"] += 1
            st["s_in_epoch"] += 1
            log({"event": "step", "step": st["step"], "loss": loss_mean, "grad_norm": gnorm, "lr": lr})

            if _PREEMPT.is_set():
                # Preemption (e.g. SIGTERM on a cloud instance): checkpoint at this step
                # boundary so a new process can resume exactly where this one stopped.
                save_last()
                log({"event": "preempted", "step": st["step"]})
                raise TrainingPaused("preempted", st["step"])

            if fault_at_step is not None and st["step"] == fault_at_step:
                raise SimulatedCrash(f"injected crash after step {st['step']}")

            epoch_end = st["s_in_epoch"] >= steps_per_epoch
            if t.checkpoint_every_steps and st["step"] % t.checkpoint_every_steps == 0 and not epoch_end:
                save_last()

            if epoch_end:
                val_loss, val_acc = _evaluate(model, val_ex, y_va, t.precision)
                elapsed = st["elapsed"] + (clock() - t0)
                entry = {"epoch": st["epoch"] + 1, "step": st["step"], "train_loss": loss_mean,
                         "val_loss": val_loss, "val_accuracy": val_acc, "lr": lr}
                st["history"].append(entry)
                log({"event": "epoch", **entry})
                st["epoch"] += 1
                st["s_in_epoch"] = 0
                st["perm"] = None
                if val_loss < st["best_val"] - 1e-9:
                    st["best_val"] = val_loss
                    st["bad"] = 0
                else:
                    st["bad"] += 1
                best_file = store.save(f"epoch_{st['epoch']:04d}.npz", state_arrays(), state_meta(t0),
                                       epoch_metric=val_loss)
                save_last()

                cost = elapsed / 3600.0 * cfg.hardware.gpu_hourly_rate
                limit = cfg.hardware.budget_limit
                if limit is not None and cost >= limit:
                    log({"event": "budget_exceeded", "cost": cost, "limit": limit})
                    raise BudgetExceeded(f"cost {cost:.4f} reached the budget limit {limit}", st["step"])
                if limit is not None and not budget_warned and cost >= 0.8 * limit:
                    budget_warned = True
                    log({"event": "budget_warning", "cost": cost, "limit": limit})

                if st["bad"] > t.patience:
                    status = "early_stopped"
                    log({"event": "early_stop", "epoch": st["epoch"]})
                    break
    except TrainingPaused as exc:
        status = "budget_exceeded" if isinstance(exc, BudgetExceeded) else "paused"
        log({"event": "paused", "reason": exc.reason, "step": exc.step})
    elapsed_total = st["elapsed"] + (clock() - t0)
    if status == "completed" and st["step"] < total_steps:
        status = "incomplete"

    best = store._manifest().get("best")
    if t.restore_best and best and status != "budget_exceeded":
        # Save the weights from the best validation-loss epoch, not from the last epoch trained.
        best_arrays, _ = store.load(best)
        model.W[...] = best_arrays["W"]
        model.b[...] = best_arrays["b"]
    tokens_per_sec = st["tokens"] / elapsed_total if elapsed_total > 0 else 0.0
    cost = elapsed_total / 3600.0 * cfg.hardware.gpu_hourly_rate
    result = TrainResult(
        status=status, steps=st["step"], epochs_completed=st["epoch"],
        best_val_loss=None if st["best_val"] == float("inf") else st["best_val"],
        best_checkpoint=best, history=st["history"], spike_events=spike.events,
        tokens_per_sec=round(tokens_per_sec, 2), elapsed_seconds=round(elapsed_total, 4),
        cost=round(cost, 6), labels=labels, config_hash=config_hash, data_hash=data_hash,
    )
    (run_dir / "history.json").write_text(json.dumps(st["history"], indent=2), encoding="utf-8")
    (run_dir / "result.json").write_text(json.dumps(result.to_dict(), indent=2, default=str), encoding="utf-8")
    from aistudio.security.model_io import save_model_arrays
    save_model_arrays(run_dir, model.state_arrays(), key=_checkpoint_key())
    return result
