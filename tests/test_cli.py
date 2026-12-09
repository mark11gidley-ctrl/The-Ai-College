import json
from pathlib import Path

import yaml

from aistudio.cli import main


def write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def good_rows(n=20):
    rows = []
    for i in range(n):
        rows.append({"text": f"where is parcel {i} please", "label": "tracking"})
        rows.append({"text": f"return jacket number {i} now", "label": "returns"})
    return rows


def train_config(tmp_path, **hw):
    cfg = {"name": "cli", "train": {"epochs": 2, "batch_size": 4, "lr": 0.2, "n_features": 2 ** 12,
                                    "seed": 1},
           "split": {"val": 0.2, "test": 0.2, "seed": 1},
           "hardware": hw}
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return p


def test_validate_names_file_line_and_field(tmp_path, capsys):
    p = tmp_path / "bad.jsonl"
    write_jsonl(p, [{"text": "ok one", "label": "a"}, {"text": "", "label": "a"}, {"label": "b"}])
    rc = main(["data", "validate", str(p)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "bad.jsonl: line 2: field 'text'" in out
    assert "line 3" in out


def test_clean_then_stats(tmp_path, capsys):
    src = tmp_path / "in.jsonl"
    dst = tmp_path / "out.jsonl"
    write_jsonl(src, good_rows() + [{"text": "where is parcel 0 please", "label": "tracking"}])
    assert main(["data", "clean", str(src), "-o", str(dst)]) == 0
    assert dst.exists()
    capsys.readouterr()
    assert main(["data", "stats", str(dst)]) == 0
    stats = json.loads(capsys.readouterr().out)
    assert isinstance(stats, dict) and stats


def test_train_refuses_unclassified_data(tmp_path, capsys):
    data = tmp_path / "d.jsonl"
    write_jsonl(data, good_rows())
    rc = main(["train", str(train_config(tmp_path)), str(data), str(tmp_path / "r"),
               "--ledger", str(tmp_path / "s.json"), "--audit", str(tmp_path / "a.log")])
    assert rc == 4
    assert "unclassified" in capsys.readouterr().err


def test_train_writes_run_and_records_cost(tmp_path, capsys):
    data = tmp_path / "d.jsonl"
    write_jsonl(data, good_rows())
    assert main(["data", "classify", str(data), "--as", "original", "--audit", str(tmp_path / "a.log")]) == 0
    cfg = train_config(tmp_path)
    run = tmp_path / "runs" / "r1"
    ledger = tmp_path / "spend.json"
    assert main(["train", str(cfg), str(data), str(run), "--ledger", str(ledger),
                 "--audit", str(tmp_path / "a.log")]) == 0
    result = json.loads((run / "result.json").read_text())
    assert result["status"] == "completed"
    assert "checkpoint_every_steps not set" in capsys.readouterr().out


def test_train_refused_when_paid_estimate_breaks_cap(tmp_path):
    data = tmp_path / "d.jsonl"
    write_jsonl(data, good_rows())
    main(["data", "classify", str(data), "--as", "original", "--audit", str(tmp_path / "a.log")])
    cfg = train_config(tmp_path, gpu_hourly_rate=50.0)
    rc = main(["train", str(cfg), str(data), str(tmp_path / "r"), "--ledger", str(tmp_path / "s.json"),
               "--estimate-hours", "2", "--audit", str(tmp_path / "a.log")])
    assert rc == 3
    assert not (tmp_path / "r").exists()


def test_runs_list_and_spend_estimate(tmp_path, capsys):
    run = tmp_path / "runs" / "x"
    run.mkdir(parents=True)
    (run / "result.json").write_text(json.dumps({
        "status": "completed", "steps": 5, "best_val_loss": 0.1, "data_hash": "abcdef0123456789"}))
    assert main(["runs", "list", str(tmp_path / "runs")]) == 0
    assert "completed" in capsys.readouterr().out
    assert main(["spend", "estimate", "--hours", "1", "--rate", "2",
                 "--ledger", str(tmp_path / "s.json")]) == 0
    assert '"total": 2.0' in capsys.readouterr().out


def test_doctor_passes_with_required_modules(capsys):
    assert main(["doctor"]) == 0
    assert "module numpy" in capsys.readouterr().out
