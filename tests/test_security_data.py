import datetime as dt
import json

import pytest

from aistudio.data import Record, read_records, write_records
from aistudio.data.versioning import content_hash
from aistudio.security.audit import AuditLog
from aistudio.security.classify import (
    PolicyError, check_remote, check_training, is_expired, read_meta, write_meta,
)
from aistudio.security.deletion import delete_records, find_expired, purge_expired, runs_using

NOW = dt.datetime(2026, 12, 7, tzinfo=dt.timezone.utc)


def make_file(tmp_path, name="people.jsonl", n=3):
    p = tmp_path / name
    write_records([Record(text=f"note {i} about a customer", label="a", id=f"id{i}") for i in range(n)], p)
    return p


def test_sensitive_defaults_are_restrictive(tmp_path):
    p = make_file(tmp_path)
    meta = write_meta(p, "sensitive", now=NOW)
    assert meta["retention_days"] == 90
    assert meta["allow_training"] is False and meta["allow_remote"] is False
    with pytest.raises(PolicyError, match="allow_training is false"):
        check_training(meta)
    check_training(meta, allow_sensitive_flag=True)  # explicit per-run opt-in
    with pytest.raises(PolicyError, match="hosted APIs"):
        check_remote(meta)


def test_unclassified_dataset_is_refused(tmp_path):
    p = make_file(tmp_path)
    with pytest.raises(PolicyError, match="unclassified"):
        check_training(read_meta(p))


def test_public_dataset_allows_training_and_remote(tmp_path):
    p = make_file(tmp_path)
    meta = write_meta(p, "public", now=NOW)
    check_training(meta)
    check_remote(meta)


def test_retention_expiry_is_by_classification_date(tmp_path):
    p = make_file(tmp_path)
    meta = write_meta(p, "sensitive", now=NOW - dt.timedelta(days=91))
    assert is_expired(meta, NOW)
    fresh = write_meta(p, "sensitive", now=NOW - dt.timedelta(days=10))
    assert not is_expired(fresh, NOW)


def test_delete_records_rewrites_taints_runs_and_audits_without_text(tmp_path):
    p = make_file(tmp_path)
    runs = tmp_path / "runs"
    (runs / "r1").mkdir(parents=True)
    old = content_hash(read_records(p))
    (runs / "r1" / "result.json").write_text(json.dumps({"data_hash": old, "status": "completed"}))
    audit = AuditLog(tmp_path / "audit.log")
    out = delete_records(p, ["id1"], audit=audit, runs_root=runs, taint_path=tmp_path / "taint.json")
    assert out["removed"] == 1 and out["tainted_runs"] == ["r1"]
    assert "about a customer" not in (tmp_path / "audit.log").read_text()
    assert json.loads((tmp_path / "taint.json").read_text())[0]["run"] == "r1"
    assert audit.verify() == (True, None)


def test_delete_unknown_id_changes_nothing(tmp_path):
    p = make_file(tmp_path)
    before = p.read_text()
    with pytest.raises(ValueError):
        delete_records(p, ["nope"], audit=AuditLog(tmp_path / "a.log"), runs_root=tmp_path,
                       taint_path=tmp_path / "t.json")
    assert p.read_text() == before


def test_purge_lists_until_confirmed(tmp_path):
    p = make_file(tmp_path)
    write_meta(p, "sensitive", now=NOW - dt.timedelta(days=200))
    audit = AuditLog(tmp_path / "a.log")
    assert purge_expired(tmp_path, audit=audit, confirm=False, now=NOW) == [str(p)]
    assert p.exists()  # nothing deleted without confirmation
    assert purge_expired(tmp_path, audit=audit, confirm=True, now=NOW) == [str(p)]
    assert not p.exists() and not (tmp_path / "people.jsonl.meta.json").exists()


def test_delete_also_purges_the_encrypted_copy(tmp_path):
    from aistudio.security.crypto import decrypt_file, encrypt_file, generate_key, load_key
    key = load_key({"AISTUDIO_KEY": generate_key()})
    p = make_file(tmp_path)
    enc = encrypt_file(p, key)
    out = delete_records(p, ["id1"], audit=AuditLog(tmp_path / "a.log"), runs_root=tmp_path,
                         taint_path=tmp_path / "t.json", key=key)
    assert out["encrypted_copy_rewritten"] is True
    plain = decrypt_file(enc, key)
    assert b"note 1 about" not in plain and b"note 0 about" in plain


def test_delete_refuses_before_touching_anything_when_copy_cannot_be_purged(tmp_path):
    from aistudio.security.crypto import encrypt_file, generate_key, load_key
    key = load_key({"AISTUDIO_KEY": generate_key()})
    p = make_file(tmp_path)
    encrypt_file(p, key)
    before = p.read_text()
    with pytest.raises(PermissionError, match="AISTUDIO_KEY"):
        delete_records(p, ["id1"], audit=AuditLog(tmp_path / "a.log"), runs_root=tmp_path,
                       taint_path=tmp_path / "t.json")
    assert p.read_text() == before  # refusal leaves the plaintext untouched
