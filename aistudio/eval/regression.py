"""Regression sets per project. A project keeps a list of fixed inputs. Each model version is
snapshotted against that list, and two snapshots are diffed with the golden-file format
(changed, added, removed). Snapshots are files; nothing is overwritten unless asked."""
from __future__ import annotations

import json
from pathlib import Path

from aistudio.eval.compare import diff_golden, save_golden

ROOT = Path(".aistudio") / "regression"


def _set_file(project: str, root: Path) -> Path:
    if not project or "/" in project or project.startswith("."):
        raise ValueError("project names may not contain '/' or start with '.'")
    return root / f"{project}.jsonl"


def add_case(project: str, case_id: str, text: str, root: Path = ROOT) -> int:
    f = _set_file(project, root)
    f.parent.mkdir(parents=True, exist_ok=True)
    existing = load_cases(project, root)
    if any(c["id"] == case_id for c in existing):
        raise ValueError(f"case '{case_id}' already exists in {project}")
    with f.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"id": case_id, "text": text}, ensure_ascii=False) + "\n")
    return len(existing) + 1


def load_cases(project: str, root: Path = ROOT) -> list[dict]:
    f = _set_file(project, root)
    if not f.exists():
        return []
    return [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]


def snapshot(project: str, version: str, run_dir, root: Path = ROOT) -> Path:
    from aistudio.eval.run import predict_labels
    from aistudio.data.schema import Record
    cases = load_cases(project, root)
    if not cases:
        raise ValueError(f"regression set '{project}' is empty")
    recs = [Record(text=c["text"], label="_", id=c["id"]) for c in cases]
    labels = predict_labels(run_dir, recs)
    out = root / project / f"{version}.json"
    if out.exists():
        raise FileExistsError(f"snapshot {version} already exists for {project}; pick a new version name")
    out.parent.mkdir(parents=True, exist_ok=True)
    save_golden(out, [c["id"] for c in cases], [str(x) for x in labels])
    return out


def diff_versions(project: str, version_a: str, version_b: str, root: Path = ROOT) -> dict:
    a = root / project / f"{version_a}.json"
    b = root / project / f"{version_b}.json"
    for f in (a, b):
        if not f.exists():
            raise FileNotFoundError(f"no snapshot at {f}")
    g = json.loads(b.read_text(encoding="utf-8"))
    d = diff_golden(a, g["ids"], g["outputs"])
    return {"project": project, "from": version_a, "to": version_b,
            "changed": d["changed"], "added": d["added"], "removed": d["removed"],
            "unchanged": len(g["ids"]) - len(d["changed"]) - len(d["added"])}
