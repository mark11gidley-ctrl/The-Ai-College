"""CLI for data sourcing: approve domains, fetch from approved domains (needs network allowed), list
sources, takedown, and license warnings. Approval changes need `configure`."""
from __future__ import annotations

import json
from pathlib import Path

from aistudio import exitcodes

LEDGER = Path(".aistudio") / "sources.json"
TAINTS = Path(".aistudio") / "taints.json"
RUNS = Path("runs")


def _approve(a) -> int:
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    from aistudio.sourcing import approve_domain
    gate("configure", f"source:{a.domain}")
    try:
        data = approve_domain(LEDGER, a.domain)
    except ValueError as exc:
        print(str(exc))
        return exitcodes.USER_ERROR
    record_action("source.approve", a.domain, {})
    print(json.dumps({"approved_domains": data["approved_domains"]}, indent=2))
    return exitcodes.OK


def _fetch(a) -> int:
    from aistudio import settings
    from aistudio.data.schema import Record
    from aistudio.data.io import write_records
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    from aistudio.sourcing import SourceRecord, SourceRefused, add_source, load_approvals, paragraphs
    from aistudio.sourcing_net import fetch, open_url
    gate("train", a.url)
    values, _ = settings.resolve(".")
    if not values.get("privacy.network_allowed"):
        print("network calls are off (privacy.network_allowed is false); nothing was fetched")
        return exitcodes.BLOCKED

    try:
        got = fetch(a.url, approved=load_approvals(LEDGER)["approved_domains"], opener=open_url)
    except SourceRefused as exc:
        print(str(exc))
        return exitcodes.BLOCKED
    from aistudio.sourcing_net import host_of
    domain = host_of(a.url)
    recs = [Record(text=t, label=a.label, id=f"{a.source_id}-{i}",
                   meta={"source_id": a.source_id, "url": a.url, "license": a.license})
            for i, t in enumerate(paragraphs(got.body))]
    write_records(recs, a.out)
    add_source(LEDGER, SourceRecord(source_id=a.source_id, url=a.url, domain=domain, fetched_at=got.fetched_at,
                                    sha256=got.sha256, license=a.license, record_ids=[r.id for r in recs]))
    record_action("source.fetch", a.source_id, {"records": len(recs), "sha256": got.sha256})
    print(json.dumps({"source_id": a.source_id, "records": len(recs), "license": a.license, "out": a.out}, indent=2))
    return exitcodes.OK


def _list(a) -> int:
    from aistudio.security.gate import gate
    from aistudio.sourcing import load_approvals
    gate("read", "sources")
    print(json.dumps(load_approvals(LEDGER), indent=2))
    return exitcodes.OK


def _takedown(a) -> int:
    from aistudio.security.audit import AuditLog
    from aistudio.security.gate import gate
    from aistudio.sourcing import takedown
    gate("delete", a.source_id)
    res = takedown(LEDGER, a.source_id, a.data, runs_root=RUNS, taint_path=TAINTS,
                   audit=AuditLog(Path(".aistudio") / "audit.log"))
    print(json.dumps(res, indent=2))
    return exitcodes.OK


def _licenses(a) -> int:
    from aistudio.security.gate import gate
    from aistudio.sourcing import license_check
    gate("read", "licenses")
    issues = license_check(LEDGER)
    print(json.dumps({"warnings": issues}, indent=2))
    return exitcodes.VALIDATION if issues else exitcodes.OK


def add_sourcing_commands(sub) -> None:
    src = sub.add_parser("source", help="approved-only data sourcing").add_subparsers(dest="action", required=True)
    ap = src.add_parser("approve", help="approve a domain (default: none)"); ap.add_argument("domain")
    ap.set_defaults(fn=_approve)
    fe = src.add_parser("fetch", help="fetch one approved page into a new dataset file (needs network allowed)")
    fe.add_argument("url"); fe.add_argument("--source-id", required=True); fe.add_argument("--license", required=True)
    fe.add_argument("--label", required=True); fe.add_argument("-o", "--out", required=True); fe.set_defaults(fn=_fetch)
    ls = src.add_parser("list"); ls.set_defaults(fn=_list)
    td = src.add_parser("takedown", help="remove a source's records and taint dependent runs")
    td.add_argument("source_id"); td.add_argument("data", nargs="+"); td.set_defaults(fn=_takedown)
    lc = src.add_parser("licenses", help="warn on unknown or restrictive licences"); lc.set_defaults(fn=_licenses)
