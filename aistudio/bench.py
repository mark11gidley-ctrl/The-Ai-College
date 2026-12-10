"""Benchmark a profile over several seeds. Reports mean and spread, not single runs.

Each seed changes both the data split and the model's training seed. Selection uses validation
accuracy only. Test accuracy is computed only when `report_test` is set, and should be reported
once, at the end.
"""
from __future__ import annotations

import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any

from aistudio.data import read_records, stratified_split
from aistudio.eval import evaluate_run
from aistudio.profiles import get_profile, resolve
from aistudio.train import train

DEFAULT_SEEDS = (0, 1, 2)


def _mean_sd(xs: list[float]) -> tuple[float, float]:
    n = len(xs)
    m = sum(xs) / n
    if n < 2:
        return m, 0.0
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    return m, math.sqrt(var)


def bench_profile(profile: str, data_path: str | Path, seeds: tuple[int, ...] = DEFAULT_SEEDS,
                  *, report_test: bool = False, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """overrides replace profile values for a sweep; the summary records them so runs stay traceable."""
    p = get_profile(profile)
    recs = read_records(data_path)
    if not recs:
        raise ValueError(f"{data_path}: no records")
    data_hash = _content_hash(data_path)
    rows = []
    for seed in seeds:
        splits = stratified_split(recs, val=p.split_val, test=p.split_test, seed=seed)
        cfg = resolve(profile, {**(overrides or {}), "seed": seed})
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            t0 = time.time()
            res = train(cfg, splits, run, data_hash=f"{data_hash}:bench:{seed}")
            val = evaluate_run(run, splits.val, use_cache=False)
            row = {"seed": seed, "steps": res.steps, "status": res.status,
                   "seconds": round(time.time() - t0, 2),
                   "val_accuracy": round(val["metrics"]["accuracy"], 4)}
            if report_test:
                test = evaluate_run(run, splits.test, use_cache=False)
                row["test_accuracy"] = round(test["metrics"]["accuracy"], 4)
        rows.append(row)
    val_m, val_sd = _mean_sd([r["val_accuracy"] for r in rows])
    summary = {"profile": profile, "profile_version": p.version, "data_hash": data_hash,
               "seeds": list(seeds), "val_accuracy_mean": round(val_m, 4), "val_accuracy_sd": round(val_sd, 4),
               "runs": rows, "test_reported": report_test, "overrides": overrides or {}}
    if report_test:
        t_m, t_sd = _mean_sd([r["test_accuracy"] for r in rows])
        summary.update(test_accuracy_mean=round(t_m, 4), test_accuracy_sd=round(t_sd, 4))
    return summary


def _content_hash(path: str | Path) -> str:
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def add_commands(sub) -> None:
    b = sub.add_parser("bench", help="benchmark a profile over seeds: mean and spread")
    b.add_argument("--profile", required=True)
    b.add_argument("--data", required=True)
    b.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    b.add_argument("--report-test", action="store_true", help="also report test accuracy (use once, at the end)")
    b.add_argument("--json", action="store_true")
    b.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override a training value for this benchmark, e.g. --set optimizer=lazy_adamw")
    b.set_defaults(fn=_cmd_bench)


def parse_overrides(pairs: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"--set expects KEY=VALUE, got {pair!r}")
        k, v = pair.split("=", 1)
        for cast in (int, float):
            try:
                out[k.strip()] = cast(v)
                break
            except ValueError:
                out[k.strip()] = v
    return out


def _cmd_bench(args) -> int:
    if len(args.seeds) < 3:
        print("bench: use at least 3 seeds; single-seed differences are within noise")
        return 1
    try:
        overrides = parse_overrides(args.set)
    except ValueError as exc:
        print(f"bench: {exc}")
        return 2
    out = bench_profile(args.profile, args.data, tuple(args.seeds), report_test=args.report_test,
                        overrides=overrides or None)
    if args.json:
        print(json.dumps(out, indent=2))
        return 0
    print(f"profile {out['profile']} v{out['profile_version']}  seeds {out['seeds']}")
    print(f"validation accuracy: {out['val_accuracy_mean']:.4f} ± {out['val_accuracy_sd']:.4f} (sd)")
    if out["test_reported"]:
        print(f"test accuracy:       {out['test_accuracy_mean']:.4f} ± {out['test_accuracy_sd']:.4f} (sd)")
    return 0
