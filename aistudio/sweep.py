"""Hyperparameter search: grid, random, and successive halving, run in parallel.

Search spaces use dotted keys, e.g. {"train.lr": [0.1, 0.3], "train.batch_size": [8, 16]}.
Successive halving trains many trials briefly, keeps the best 1/eta, and trains those longer.
A simplified discrete TPE (tpe_search) is included. Gaussian-process search and an Optuna backend are not built.
"""
from __future__ import annotations

import copy
import itertools
import os
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from aistudio.config import RunConfig, default_config
from aistudio.train import train


def grid(space: dict[str, list]) -> list[dict]:
    keys = sorted(space)
    return [dict(zip(keys, combo)) for combo in itertools.product(*(space[k] for k in keys))]


def random_search(space: dict[str, list], n: int, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    keys = sorted(space)
    seen, out = set(), []
    attempts = 0
    while len(out) < n and attempts < n * 50:
        attempts += 1
        pick = {k: rng.choice(space[k]) for k in keys}
        sig = tuple(pick[k] for k in keys)
        if sig not in seen:
            seen.add(sig)
            out.append(pick)
    return out


def _apply(base: dict, overrides: dict) -> dict:
    out = copy.deepcopy(base)
    for dotted, value in overrides.items():
        node = out
        parts = dotted.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
    return out


def build_config(name: str, base: dict, overrides: dict) -> RunConfig:
    raw = _apply(base, overrides)
    raw["name"] = name
    return RunConfig.from_dict(raw)


def run_trials(trials: list[dict], splits, root: str | Path, *, base: dict | None = None,
               workers: int | None = None, epochs: int | None = None) -> list[dict]:
    base = base or {}
    root = Path(root)
    workers = workers or max(1, os.cpu_count() or 1)

    def one(i_overrides):
        i, overrides = i_overrides
        ov = dict(overrides)
        if epochs is not None:
            ov["train.epochs"] = epochs
        cfg = build_config(f"trial-{i:03d}", base, ov)
        run_dir = root / f"trial-{i:03d}"
        res = train(cfg, splits, run_dir, data_hash="sweep")
        return {"trial": f"trial-{i:03d}", "overrides": overrides, "status": res.status,
                "best_val_loss": res.best_val_loss, "steps": res.steps, "run_dir": str(run_dir)}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(one, enumerate(trials)))
    results.sort(key=lambda r: (r["best_val_loss"] is None, r["best_val_loss"] or 0.0))
    return results


def successive_halving(configs: list[dict], splits, root: str | Path, *, base: dict | None = None,
                       eta: int = 3, min_epochs: int = 2, rounds: int = 2, workers: int | None = None) -> list[dict]:
    """Returns the final round's results, best first. Each round multiplies epochs by eta."""
    survivors = list(configs)
    epochs = min_epochs
    history = []
    for r in range(rounds):
        results = run_trials(survivors, splits, Path(root) / f"round-{r}", base=base,
                             workers=workers, epochs=epochs)
        history.append(results)
        keep = max(1, len(survivors) // eta)
        survivors = [res["overrides"] for res in results[:keep]]
        epochs *= eta
        if len(survivors) == 1 and r < rounds - 1:
            break
    return history[-1]


def markdown_table(results: list[dict]) -> str:
    lines = ["| trial | status | best val loss | steps | overrides |", "|---|---|---|---|---|"]
    for r in results:
        loss = "" if r["best_val_loss"] is None else f"{r['best_val_loss']:.4f}"
        lines.append(f"| {r['trial']} | {r['status']} | {loss} | {r['steps']} | `{r['overrides']}` |")
    return "\n".join(lines) + "\n"


def tpe_search(space: dict[str, list], objective, n: int, *, seed: int = 0, n_startup: int = 5,
               gamma: float = 0.25, n_candidates: int = 24) -> list[dict]:
    """Tree-structured Parzen estimator over discrete choices (a simplified TPE, not a library port).

    After n_startup random trials, each step draws candidates and keeps the one that maximises
    l(x)/g(x): l is the smoothed frequency of each value among the best `gamma` fraction of trials,
    g among the rest. objective(overrides) -> loss (lower is better). Returns all trials in order.
    """
    rng = random.Random(seed)
    keys = sorted(space)
    trials: list[tuple[dict, float]] = []

    def density(values_seen: list, value, options: list) -> float:
        # Laplace-smoothed frequency, so unseen values keep a non-zero probability.
        return (values_seen.count(value) + 1.0) / (len(values_seen) + len(options))

    for i in range(n):
        if len(trials) < n_startup:
            pick = {k: rng.choice(space[k]) for k in keys}
        else:
            ordered = sorted(trials, key=lambda t: t[1])
            cut = max(1, int(len(ordered) * gamma))
            good, bad = ordered[:cut], ordered[cut:] or ordered[:cut]
            best, best_score = None, -1.0
            for _ in range(n_candidates):
                cand = {k: rng.choice(space[k]) for k in keys}
                score = 1.0
                for k in keys:
                    opts = space[k]
                    lg = density([t[0][k] for t in good], cand[k], opts)
                    bg = density([t[0][k] for t in bad], cand[k], opts)
                    score *= lg / bg
                if score > best_score:
                    best, best_score = cand, score
            pick = best
        trials.append((pick, objective(pick)))
    return [{"overrides": o, "loss": loss} for o, loss in trials]
