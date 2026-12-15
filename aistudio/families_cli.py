"""CLI for model families, multi-label runs and calibration. Each command reads the same data formats
as the rest of the CLI (JSONL with text and label; multi-label rows carry `labels` as a list)."""
from __future__ import annotations

import json
from pathlib import Path

from aistudio import exitcodes


def _records(path, a):
    from aistudio.cli import _read
    return _read(Path(path), a, "read_for_family")[0]


def _families_list(a) -> int:
    from aistudio.families import family_names
    from aistudio.torchfam import TORCH_FAMILIES, have_torch
    print(json.dumps({"families": family_names(), "need_torch": list(TORCH_FAMILIES), "torch_installed": have_torch()},
                     indent=2))
    return exitcodes.OK


def _families_train_torch(a) -> int:
    from aistudio import torchfam
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    gate("train", a.run_dir)
    recs = _records(a.data, a)
    val = _records(a.val, a) if a.val else []
    batch = None if a.batch == "auto" else int(a.batch)
    summary = torchfam.train(a.run_dir, a.family, [r.text for r in recs], [r.label for r in recs],
                             val_texts=[r.text for r in val] or None, val_labels=[r.label for r in val] or None,
                             epochs=a.epochs, lr=a.lr, dim=a.dim, layers=a.layers, heads=a.heads, max_len=a.max_len,
                             vocab=a.vocab, batch_size=batch, device=a.device, seed=a.seed)
    record_action("family.train", summary["run"], {"family": a.family, "n": len(recs), "device": summary["device"]})
    print(json.dumps(summary, indent=2))
    return exitcodes.OK


def _families_device(a) -> int:
    from aistudio import torchfam
    print(json.dumps(torchfam.plan(a.family, device=a.device), indent=2))
    return exitcodes.OK


def _families_export_onnx(a) -> int:
    from aistudio import torchfam
    from aistudio.families import family_of
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    gate("register", a.run_dir)
    if family_of(a.run_dir) not in torchfam.TORCH_FAMILIES:
        raise ValueError("ONNX export is for tinyformer and embedhead runs; use `aistudio portable` for the others")
    info = torchfam.export_onnx(a.run_dir, a.out, force=a.force)
    record_action("family.export_onnx", str(a.run_dir), {"out": info["onnx"]})
    print(json.dumps(info, indent=2))
    return exitcodes.OK


def _families_train(a) -> int:
    from aistudio.families import train_embedbag
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    gate("train", a.run_dir)
    recs = _records(a.data, a)
    run = train_embedbag(a.run_dir, [r.text for r in recs], [r.label for r in recs], epochs=a.epochs, dim=a.dim,
                         seed=a.seed)
    record_action("family.train", str(run), {"family": "embedbag", "n": len(recs)})
    print(json.dumps({"family": "embedbag", "run": str(run), "n": len(recs)}, indent=2))
    return exitcodes.OK


def _families_predict(a) -> int:
    from aistudio.families import predict_probs
    from aistudio.security.gate import gate
    gate("classify", a.run_dir)
    probs, labels = predict_probs(a.run_dir, a.texts)
    out = [{"text": t, "label": labels[int(p.argmax())], "probability": round(float(p.max()), 4)}
           for t, p in zip(a.texts, probs)]
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return exitcodes.OK


def _families_bench(a) -> int:
    """Same split, same seed: logreg (the existing trainer) against embedbag. Reports test accuracy."""
    import tempfile
    import numpy as np
    from aistudio.config import default_config
    from aistudio.data import stratified_split
    from aistudio.families import predict_probs, train_embedbag
    from aistudio.security.gate import gate
    from aistudio.train import train
    gate("eval", "families bench")
    recs = _records(a.data, a)
    splits = stratified_split(recs, val=0.2, test=0.2, seed=a.seed)
    test = splits.test
    with tempfile.TemporaryDirectory() as tmp:
        cfg = default_config(name="bench-lr", train={"epochs": a.epochs, "batch_size": 8, "n_features": 2 ** 12})
        lr_run = Path(tmp) / "logreg"
        train(cfg, splits, lr_run, data_hash="bench")
        eb_run = Path(tmp) / "embedbag"
        train_embedbag(eb_run, [r.text for r in splits.train], [r.label for r in splits.train],
                       epochs=a.epochs, seed=a.seed)
        runs = [("logreg", lr_run), ("embedbag", eb_run)]
        if getattr(a, "torch", False):
            from aistudio import torchfam
            for fam in torchfam.TORCH_FAMILIES:
                torchfam.train(Path(tmp) / fam, fam, [r.text for r in splits.train], [r.label for r in splits.train],
                               seed=a.seed, device="cpu")
                runs.append((fam, Path(tmp) / fam))
        results = {}
        for name, run in runs:
            probs, labels = predict_probs(run, [r.text for r in test])
            pred = [labels[int(i)] for i in np.argmax(probs, axis=1)] if len(test) else []
            results[name] = round(float(np.mean([p == r.label for p, r in zip(pred, test)])), 4) if len(test) else None
    print(json.dumps({"test_accuracy": results, "test_n": len(test), "seed": a.seed,
                      "note": "one split, one seed; not a significance test"}, indent=2))
    return exitcodes.OK


def _ml_train(a) -> int:
    from aistudio.multilabel import train_multilabel
    from aistudio.security.gate import gate
    gate("train", a.run_dir)
    tr, va = _records(a.train, a), _records(a.val, a)
    run = train_multilabel(a.run_dir, [r.text for r in tr], [r.meta["labels"] for r in tr],
                           [r.text for r in va], [r.meta["labels"] for r in va], epochs=a.epochs, seed=a.seed)
    print(json.dumps({"run": str(run), "train_n": len(tr), "val_n": len(va)}, indent=2))
    return exitcodes.OK


def _ml_predict(a) -> int:
    from aistudio.multilabel import predict_multilabel
    from aistudio.security.gate import gate
    gate("classify", a.run_dir)
    print(json.dumps(predict_multilabel(a.run_dir, a.texts), indent=2, ensure_ascii=False))
    return exitcodes.OK


def _cal_fit(a) -> int:
    import numpy as np
    from aistudio.calibration import IsotonicScaler, PlattScaler, ece
    from aistudio.families import predict_probs
    from aistudio.security.gate import gate
    gate("eval", a.run_dir)
    recs = _records(a.data, a)
    probs, labels = predict_probs(a.run_dir, [r.text for r in recs])
    conf = probs.max(axis=1)
    correct = np.array([labels[int(i)] == r.label for i, r in zip(probs.argmax(axis=1), recs)], dtype=float)
    if a.method == "platt":
        sc = PlattScaler().fit(conf, correct)
        params = {"method": "platt", "a": sc.a, "b": sc.b}
    else:
        sc = IsotonicScaler().fit(conf, correct)
        params = {"method": "isotonic", "xs": sc.xs.tolist(), "ys": sc.ys.tolist()}
    Path(a.out).write_text(json.dumps(params, indent=2), encoding="utf-8")
    print(json.dumps({"scaler": a.out, "method": a.method, "fitted_on": len(recs),
                      "ece_before_in_sample": round(ece(conf, correct), 4)}, indent=2))
    return exitcodes.OK


def _cal_apply(a) -> int:
    import numpy as np
    from aistudio.calibration import IsotonicScaler, PlattScaler, ece, reliability_markdown, reliability_table
    from aistudio.families import predict_probs
    from aistudio.security.gate import gate
    gate("eval", a.run_dir)
    recs = _records(a.data, a)
    params = json.loads(Path(a.scaler).read_text(encoding="utf-8"))
    probs, labels = predict_probs(a.run_dir, [r.text for r in recs])
    conf = probs.max(axis=1)
    correct = np.array([labels[int(i)] == r.label for i, r in zip(probs.argmax(axis=1), recs)], dtype=float)
    if params["method"] == "platt":
        sc = PlattScaler()
        sc.a, sc.b = params["a"], params["b"]
    else:
        sc = IsotonicScaler()
        sc.xs, sc.ys = np.array(params["xs"]), np.array(params["ys"])
    after = sc.predict(conf)
    print(json.dumps({"ece_before": round(ece(conf, correct), 4), "ece_after": round(ece(after, correct), 4),
                      "reliability_after": reliability_table(after, correct),
                      "reliability_markdown": reliability_markdown(reliability_table(after, correct))}, indent=2))
    return exitcodes.OK


def add_family_commands(sub) -> None:
    fa = sub.add_parser("family", help="model families").add_subparsers(dest="action", required=True)
    fl = fa.add_parser("list"); fl.set_defaults(fn=_families_list)
    ft = fa.add_parser("train-embedbag"); ft.add_argument("run_dir"); ft.add_argument("data")
    ft.add_argument("--epochs", type=int, default=30); ft.add_argument("--dim", type=int, default=32)
    ft.add_argument("--seed", type=int, default=0); ft.set_defaults(fn=_families_train)
    tt = fa.add_parser("train-torch", help="train a PyTorch family (needs the torch extra)")
    tt.add_argument("run_dir"); tt.add_argument("data")
    tt.add_argument("--family", choices=["tinyformer", "embedhead"], default="tinyformer")
    tt.add_argument("--val", help="validation JSONL; its accuracy is reported")
    for flag in ("--epochs", "--dim", "--layers", "--heads", "--max-len", "--vocab"):
        tt.add_argument(flag, type=int, default=None, help="default depends on the family")
    tt.add_argument("--lr", type=float, default=None)
    tt.add_argument("--batch", default="auto", help="auto, or a whole number")
    tt.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    tt.add_argument("--seed", type=int, default=0); tt.set_defaults(fn=_families_train_torch)
    fd = fa.add_parser("device", help="which device and batch size a PyTorch family would use here")
    fd.add_argument("--family", choices=["tinyformer", "embedhead"], default="tinyformer")
    fd.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"]); fd.set_defaults(fn=_families_device)
    fo = fa.add_parser("export-onnx", help="write a PyTorch family run as ONNX (needs the onnx extra)")
    fo.add_argument("run_dir"); fo.add_argument("-o", "--out", required=True)
    fo.add_argument("--force", action="store_true"); fo.set_defaults(fn=_families_export_onnx)
    fp = fa.add_parser("predict"); fp.add_argument("run_dir"); fp.add_argument("texts", nargs="+")
    fp.set_defaults(fn=_families_predict)
    fb = fa.add_parser("bench", help="logreg vs embedbag on one split"); fb.add_argument("data")
    fb.add_argument("--torch", action="store_true", help="also train tinyformer and embedhead (needs torch)")
    fb.add_argument("--epochs", type=int, default=20); fb.add_argument("--seed", type=int, default=0)
    fb.set_defaults(fn=_families_bench)

    ml = sub.add_parser("multilabel", help="multi-label runs").add_subparsers(dest="action", required=True)
    mt = ml.add_parser("train"); mt.add_argument("run_dir"); mt.add_argument("--train", required=True)
    mt.add_argument("--val", required=True); mt.add_argument("--epochs", type=int, default=20)
    mt.add_argument("--seed", type=int, default=0); mt.set_defaults(fn=_ml_train)
    mp = ml.add_parser("predict"); mp.add_argument("run_dir"); mp.add_argument("texts", nargs="+")
    mp.set_defaults(fn=_ml_predict)

    cal = sub.add_parser("calibration", help="Platt and isotonic calibration").add_subparsers(dest="action", required=True)
    cf = cal.add_parser("fit"); cf.add_argument("run_dir"); cf.add_argument("data")
    cf.add_argument("--method", choices=["platt", "isotonic"], required=True); cf.add_argument("-o", "--out", required=True)
    cf.set_defaults(fn=_cal_fit)
    ca = cal.add_parser("apply"); ca.add_argument("run_dir"); ca.add_argument("data"); ca.add_argument("--scaler", required=True)
    ca.set_defaults(fn=_cal_apply)
