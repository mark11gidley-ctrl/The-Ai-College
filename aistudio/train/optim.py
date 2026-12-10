"""Learning-rate schedules, learning-rate finder, and loss/grad-norm spike detection."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .model import LogReg, Example


def lr_at(step: int, total_steps: int, base: float, warmup: int, kind: str) -> float:
    """Linear warmup, then constant, linear decay or cosine decay to zero."""
    if warmup and step < warmup:
        return base * (step + 1) / warmup
    if kind == "constant":
        return base
    span = max(1, total_steps - warmup)
    prog = min(1.0, max(0.0, (step - warmup) / span))
    if kind == "linear":
        return base * (1.0 - prog)
    if kind == "cosine":
        return base * 0.5 * (1.0 + math.cos(math.pi * prog))
    raise ValueError(f"unknown scheduler {kind!r}")


@dataclass
class SpikeDetector:
    """Flags a step whose loss or gradient norm jumps far above its recent average."""
    factor: float = 4.0
    warmup: int = 5
    decay: float = 0.9
    # A single noisy minibatch is normal (label noise, rare words). A spike must persist for
    # `sustain` consecutive steps before it counts. Non-finite values always count at once.
    sustain: int = 1
    loss_ema: float | None = None
    grad_ema: float | None = None
    seen: int = 0
    streak: int = 0
    events: list[dict] = field(default_factory=list)

    def check(self, step: int, loss: float, grad_norm: float) -> str | None:
        self.seen += 1
        reason = None
        if not (math.isfinite(loss) and math.isfinite(grad_norm)):
            reason = "non-finite loss or gradient"
        elif self.seen > self.warmup and self.loss_ema is not None:
            if loss > self.factor * self.loss_ema:
                reason = f"loss {loss:.4f} is more than {self.factor}x its average {self.loss_ema:.4f}"
            elif grad_norm > self.factor * self.grad_ema:
                reason = f"gradient norm {grad_norm:.4f} is more than {self.factor}x its average {self.grad_ema:.4f}"
        if reason and math.isfinite(loss) and math.isfinite(grad_norm):
            self.streak += 1
            if self.streak < self.sustain:
                return None          # one bad batch: keep training, do not update the averages
            self.streak = 0
        elif reason:
            self.streak = 0
        else:
            self.streak = 0
        if reason:
            self.events.append({"step": step, "reason": reason})
            return reason
        if math.isfinite(loss):
            self.loss_ema = loss if self.loss_ema is None else self.decay * self.loss_ema + (1 - self.decay) * loss
            self.grad_ema = grad_norm if self.grad_ema is None else self.decay * self.grad_ema + (1 - self.decay) * grad_norm
        return None

    def state(self) -> dict:
        return {"loss_ema": self.loss_ema, "grad_ema": self.grad_ema, "seen": self.seen,
                "streak": self.streak, "events": self.events}

    def load(self, s: dict) -> None:
        self.loss_ema, self.grad_ema = s["loss_ema"], s["grad_ema"]
        self.seen, self.events = s["seen"], list(s["events"])
        self.streak = int(s.get("streak", 0))


def lr_finder(
    examples: list[Example], y: np.ndarray, n_features: int, n_classes: int,
    lo: float = 1e-5, hi: float = 1.0, steps: int = 40, batch_size: int = 16, seed: int = 0,
) -> dict:
    """Exponential learning-rate sweep on a scratch model.

    Suggestion: the learning rate with the steepest fall in smoothed loss (against log lr), taken only
    before the loss first rises above 4x its minimum. Falls back to minimum / 10 if there is no fall.
    """
    model = LogReg(n_features, n_classes)
    rng = np.random.default_rng(seed)
    lrs = np.geomspace(lo, hi, steps)
    losses = []
    n = len(examples)
    for lr in lrs:
        idx = rng.choice(n, size=min(batch_size, n), replace=False)
        batch = [examples[i] for i in idx]
        loss, gW, gb = model.loss_and_grads(batch, y[idx])
        model.adamw_step(gW / len(batch), gb / len(batch), float(lr), 0.0)
        losses.append(loss / len(batch))
    losses_arr = np.array(losses)
    smooth = np.convolve(losses_arr, np.ones(3) / 3, mode="same")
    m = int(np.argmin(smooth))
    diverged_idx = np.where(smooth > 4 * smooth[m])[0]
    diverged = bool(np.any(diverged_idx > m))
    stop = int(diverged_idx[diverged_idx > m][0]) if diverged else len(smooth)
    slopes = np.gradient(smooth, np.log(lrs))
    window = slopes[:max(stop, 2)]
    best = int(np.argmin(window))
    if not diverged:
        # The loss never rose within the range, so the steepest point is the top of the range and
        # not a safe choice. Report that and suggest a tenth of it instead.
        suggested = float(lrs[best] / 10)
        method = "no_divergence_in_range_extend_hi"
    else:
        suggested = float(lrs[best])
        method = "steepest_descent"
    return {
        "lrs": [float(x) for x in lrs],
        "losses": [float(x) for x in losses_arr],
        "smoothed": [float(x) for x in smooth],
        "suggested_lr": suggested,
        "method": method,
        "diverged_in_range": diverged,
    }
