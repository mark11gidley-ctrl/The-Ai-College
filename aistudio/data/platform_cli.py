"""CLI for the data platform: importers, cards, streaming dedupe, synthetic data, hash diff,
labelling agreement and adjudication, Label Studio export, and active-learning batches.
Every command that writes a new file leaves its output beside the input and never edits the input."""
from __future__ import annotations

import json
from pathlib import Path

from aistudio import exitcodes


def _write_records(recs, out: str | Path) -> int:
    from aistudio.data.io import write_records
    return write_records(recs, out)


def _import_tsv(a) -> int:
    from aistudio.data.importers import read_tsv
    from aistudio.security.gate import gate
    gate("read", a.file)
    recs = read_tsv(a.file, text_col=a.text, label_col=a.label, id_col=a.id_col)
    n = _write_records(recs, a.out)
    print(json.dumps({"imported": n, "out": a.out}, indent=2))
    return exitcodes.OK


def _import_xlsx(a) -> int:
    from aistudio.data.importers import MissingExtra, read_excel
    from aistudio.security.gate import gate
    gate("read", a.file)
    try:
        recs = read_excel(a.file, sheet=a.sheet, text_col=a.text, label_col=a.label, id_col=a.id_col)
    except MissingExtra as exc:
        print(str(exc))
        return exitcodes.USER_ERROR
    n = _write_records(recs, a.out)
    print(json.dumps({"imported": n, "out": a.out}, indent=2))
    return exitcodes.OK


def _import_manifest(a) -> int:
    from aistudio.data.importers import read_image_manifest
    from aistudio.security.gate import gate
    gate("read", a.file)
    recs = read_image_manifest(a.file, root=a.root)
    n = _write_records(recs, a.out)
    print(json.dumps({"imported": n, "out": a.out}, indent=2))
    return exitcodes.OK


def _card(a) -> int:
    from aistudio.data.card import build_card, write_card
    from aistudio.security.gate import gate
    from aistudio.data.io import read_records
    gate("read", a.file)
    recs = read_records(a.file)
    card = build_card(recs, name=a.name, source=a.source, license_name=a.license,
                      transforms=a.transform or [], parent_hash=a.parent)
    jp, mp = write_card(card, a.out)
    print(json.dumps({"card": str(jp), "markdown": str(mp), "warnings": card["license_warnings"]}, indent=2))
    return exitcodes.OK


def _dedupe_stream(a) -> int:
    from aistudio.data.io import read_records
    from aistudio.data.lsh import dedupe
    from aistudio.security.gate import gate
    gate("read", a.file)
    kept, dropped = dedupe(read_records(a.file), threshold=a.threshold, num_perm=a.num_perm, bands=a.bands)
    _write_records(kept, a.out)
    Path(a.report).write_text(json.dumps({"dropped": dropped, "kept": len(kept)}, indent=2), encoding="utf-8")
    print(json.dumps({"kept": len(kept), "dropped": len(dropped), "out": a.out, "report": a.report}, indent=2))
    return exitcodes.OK


def _synth(a) -> int:
    from aistudio.data.synth import GENERATORS
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    gate("train", a.out)
    spec = json.loads(Path(a.spec).read_text(encoding="utf-8"))
    gen = GENERATORS.get(spec.get("generator", "template"))
    if gen is None:
        print(f"unknown generator {spec.get('generator')!r}")
        return exitcodes.USER_ERROR
    recs = gen(label=spec["label"], templates=spec["templates"], slots=spec["slots"], n=a.n, seed=a.seed,
               generator=spec.get("generator", "template"))
    _write_records(recs, a.out)
    record_action("data.synth", a.out, {"n": len(recs), "generator": spec.get("generator", "template")})
    print(json.dumps({"generated": len(recs), "out": a.out, "excluded_from_holdout": True}, indent=2))
    return exitcodes.OK


def _diff_hash(a) -> int:
    from aistudio.data.diff import diff_records
    from aistudio.data.io import read_records
    from aistudio.security.gate import gate
    gate("read", a.a)
    print(json.dumps(diff_records(read_records(a.a), read_records(a.b)), indent=2))
    return exitcodes.OK


def _agreement(a) -> int:
    from aistudio.data.agreement import cohen_kappa, krippendorff_alpha, read_annotations
    from aistudio.security.gate import gate
    gate("read", a.file)
    ann = read_annotations(a.file)
    annotators = sorted({w for votes in ann.values() for w in votes})
    result = {"items": len(ann), "annotators": annotators,
              "krippendorff_alpha": round(krippendorff_alpha({i: [v.get(w) for w in annotators]
                                                              for i, v in ann.items()}), 4)}
    if len(annotators) == 2:
        both = [i for i, v in ann.items() if set(v) >= set(annotators)]
        result["cohen_kappa"] = round(cohen_kappa([ann[i][annotators[0]] for i in both],
                                                  [ann[i][annotators[1]] for i in both]), 4)
    print(json.dumps(result, indent=2))
    return exitcodes.OK


def _adjudicate(a) -> int:
    from aistudio.data.agreement import adjudicate, read_annotations
    from aistudio.security.gate import gate
    gate("read", a.file)
    result = adjudicate(read_annotations(a.file))
    Path(a.output).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    pending = sum(v["status"] == "needs_adjudication" for v in result.values())
    print(json.dumps({"items": len(result), "needs_adjudication": pending, "out": a.output}, indent=2))
    return exitcodes.OK


def _export_ls(a) -> int:
    from aistudio.data.agreement import to_label_studio
    from aistudio.data.io import read_records
    from aistudio.security.gate import gate
    gate("read", a.file)
    n = to_label_studio(read_records(a.file), a.output)
    print(json.dumps({"tasks": n, "out": a.output}, indent=2))
    return exitcodes.OK


def _active_rank(a) -> int:
    from aistudio.data.active import export_batch, rank
    from aistudio.data.io import read_records
    from aistudio.security.gate import gate
    gate("read", a.data)
    batch = rank(a.run_dir, read_records(a.data), method=a.method, n=a.n)
    n = export_batch(batch, a.output)
    print(json.dumps({"batch": n, "method": a.method, "out": a.output}, indent=2))
    return exitcodes.OK


def add_platform_data_commands(d) -> None:
    t = d.add_parser("import-tsv"); t.add_argument("file"); t.add_argument("--text", default="text")
    t.add_argument("--label", default="label"); t.add_argument("--id", dest="id_col"); t.add_argument("-o", "--out", required=True)
    t.set_defaults(fn=_import_tsv)
    x = d.add_parser("import-xlsx"); x.add_argument("file"); x.add_argument("--sheet"); x.add_argument("--text", default="text")
    x.add_argument("--label", default="label"); x.add_argument("--id", dest="id_col"); x.add_argument("-o", "--out", required=True)
    x.set_defaults(fn=_import_xlsx)
    m = d.add_parser("import-manifest", help="image manifest CSV (file,label[,caption])")
    m.add_argument("file"); m.add_argument("--root"); m.add_argument("-o", "--out", required=True)
    m.set_defaults(fn=_import_manifest)
    c = d.add_parser("card", help="write a dataset card (JSON and markdown)")
    c.add_argument("file"); c.add_argument("--name", required=True); c.add_argument("--source", required=True)
    c.add_argument("--license"); c.add_argument("--transform", action="append"); c.add_argument("--parent")
    c.add_argument("-o", "--out", required=True); c.set_defaults(fn=_card)
    s = d.add_parser("dedupe-stream", help="streaming near-duplicate removal to a new file")
    s.add_argument("file"); s.add_argument("-o", "--out", required=True); s.add_argument("--report", required=True)
    s.add_argument("--threshold", type=float, default=0.85); s.add_argument("--num-perm", type=int, default=64)
    s.add_argument("--bands", type=int, default=16); s.set_defaults(fn=_dedupe_stream)
    sy = d.add_parser("synth", help="generate training-only synthetic records from a JSON spec")
    sy.add_argument("spec"); sy.add_argument("-n", type=int, required=True); sy.add_argument("--seed", type=int, default=0)
    sy.add_argument("-o", "--out", required=True); sy.set_defaults(fn=_synth)
    dh = d.add_parser("diff-hash", help="record diff by content hash")
    dh.add_argument("a"); dh.add_argument("b"); dh.set_defaults(fn=_diff_hash)


def add_label_active_commands(sub) -> None:
    lab = sub.add_parser("label", help="labelling tools").add_subparsers(dest="action", required=True)
    ag = lab.add_parser("agreement", help="inter-annotator agreement from item_id,annotator,label CSV")
    ag.add_argument("file"); ag.set_defaults(fn=_agreement)
    ad = lab.add_parser("adjudicate"); ad.add_argument("file"); ad.add_argument("-o", "--output", required=True)
    ad.set_defaults(fn=_adjudicate)
    ls = lab.add_parser("export-ls", help="Label Studio task JSON"); ls.add_argument("file")
    ls.add_argument("-o", "--output", required=True); ls.set_defaults(fn=_export_ls)
    act = sub.add_parser("active", help="active learning").add_subparsers(dest="action", required=True)
    rk = act.add_parser("rank"); rk.add_argument("run_dir"); rk.add_argument("data")
    rk.add_argument("--method", default="entropy", choices=["entropy", "margin", "least_confidence"])
    rk.add_argument("-n", type=int, default=50); rk.add_argument("-o", "--output", required=True)
    rk.set_defaults(fn=_active_rank)


STORE_ROOT = Path(".aistudio") / "datasets"


def _store(a):
    from aistudio.data.versioning import DatasetStore
    return DatasetStore(STORE_ROOT)


def _ds_save(a) -> int:
    from aistudio.data.io import read_records
    from aistudio.security.gate import gate
    gate("register", a.name)
    from aistudio.security.audit import record_action
    digest = _store(a).save(a.name, read_records(a.file), source=a.source, transforms=a.transform or [],
                            author=a.author, parent=a.parent)
    record_action("dataset.save", a.name, {"hash": digest, "source": a.source})
    print(json.dumps({"name": a.name, "hash": digest}, indent=2))
    return exitcodes.OK


def _ds_list(a) -> int:
    from aistudio.security.gate import gate
    gate("read", a.name)
    print(json.dumps(_store(a).list(a.name), indent=2, default=str))
    return exitcodes.OK


def _ds_checkout(a) -> int:
    from aistudio.data.io import write_records
    from aistudio.security.gate import gate
    gate("read", a.name)
    recs, meta = _store(a).load(a.name, a.hash, verify=True)
    write_records(recs, a.out)
    print(json.dumps({"name": a.name, "hash": a.hash, "records": len(recs), "out": a.out,
                      "source": meta.get("source")}, indent=2, default=str))
    return exitcodes.OK


def _ds_verify(a) -> int:
    from aistudio.security.gate import gate
    gate("read", a.name)
    ok = _store(a).verify(a.name, a.hash)
    print(json.dumps({"name": a.name, "hash": a.hash, "intact": ok}, indent=2))
    return exitcodes.OK if ok else exitcodes.VALIDATION


def _ds_lineage(a) -> int:
    from aistudio.security.gate import gate
    gate("read", a.name)
    print(json.dumps(_store(a).lineage(a.name, a.hash), indent=2, default=str))
    return exitcodes.OK


def add_dataset_store_commands(sub) -> None:
    ds = sub.add_parser("dataset", help="versioned dataset store").add_subparsers(dest="action", required=True)
    sv = ds.add_parser("save"); sv.add_argument("name"); sv.add_argument("file"); sv.add_argument("--source", required=True)
    sv.add_argument("--transform", action="append"); sv.add_argument("--author", default="owner")
    sv.add_argument("--parent"); sv.set_defaults(fn=_ds_save)
    ls = ds.add_parser("list"); ls.add_argument("name"); ls.set_defaults(fn=_ds_list)
    co = ds.add_parser("checkout", help="write one past version to a new file"); co.add_argument("name")
    co.add_argument("hash"); co.add_argument("-o", "--out", required=True); co.set_defaults(fn=_ds_checkout)
    vf = ds.add_parser("verify"); vf.add_argument("name"); vf.add_argument("hash"); vf.set_defaults(fn=_ds_verify)
    lg = ds.add_parser("lineage"); lg.add_argument("name"); lg.add_argument("hash"); lg.set_defaults(fn=_ds_lineage)
