"""Workstream 6: local accounts, keychain, key rotation, encrypted backups, detector interface,
and the data-subject export."""
import base64
import io
import json
import tarfile

import pytest

from aistudio.cli import main
from aistudio.data.io import write_records
from aistudio.data.schema import Record
from aistudio.privacy import detect, subject
from aistudio.security import accounts, backup, keychain, rotation
from aistudio.security.crypto import CryptoError, decrypt_bytes, encrypt_bytes, encrypt_file, generate_key

PW = "correct horse battery"


# ---- local accounts ---------------------------------------------------------------------
def test_login_and_wrong_password(tmp_path):
    f = tmp_path / "accounts.json"
    accounts.add_user(f, "ana", PW, "trainer")
    token = accounts.login(f, "ana", PW)
    assert token and accounts.session_user(f, token) == "ana"
    assert accounts.login(f, "ana", "wrong password here") is None


def test_password_is_never_stored_in_clear(tmp_path):
    f = tmp_path / "accounts.json"
    accounts.add_user(f, "ana", PW)
    assert PW not in f.read_text()


def test_short_password_and_duplicate_user_refused(tmp_path):
    f = tmp_path / "accounts.json"
    with pytest.raises(accounts.AccountError):
        accounts.add_user(f, "ana", "short")
    accounts.add_user(f, "ana", PW)
    with pytest.raises(accounts.AccountError):
        accounts.add_user(f, "ana", PW)


def test_bad_role_refused(tmp_path):
    with pytest.raises(accounts.AccountError):
        accounts.add_user(tmp_path / "a.json", "ana", PW, role="owner")


def test_lockout_after_repeated_failures_then_unlocks(tmp_path):
    f = tmp_path / "accounts.json"
    accounts.add_user(f, "ana", PW)
    t0 = 1_000_000.0
    for _ in range(accounts.MAX_FAILURES):
        assert accounts.login(f, "ana", "nope nope nope", now=t0) is None
    # Locked: even the right password fails until the lock passes.
    assert accounts.login(f, "ana", PW, now=t0 + 1) is None
    assert accounts.login(f, "ana", PW, now=t0 + accounts.LOCK_SECONDS + 1) is not None


def test_sessions_expire(tmp_path):
    f = tmp_path / "accounts.json"
    accounts.add_user(f, "ana", PW)
    t0 = 2_000_000.0
    token = accounts.login(f, "ana", PW, now=t0)
    assert accounts.session_user(f, token, now=t0 + 10) == "ana"
    assert accounts.session_user(f, token, now=t0 + accounts.SESSION_SECONDS + 1) is None


def test_disabling_a_user_ends_sessions_and_blocks_login(tmp_path):
    f = tmp_path / "accounts.json"
    accounts.add_user(f, "ana", PW)
    token = accounts.login(f, "ana", PW)
    accounts.set_disabled(f, "ana", True)
    assert accounts.session_user(f, token) is None
    assert accounts.login(f, "ana", PW) is None
    accounts.set_disabled(f, "ana", False)
    assert accounts.login(f, "ana", PW) is not None


def test_reset_password_revokes_sessions(tmp_path):
    f = tmp_path / "accounts.json"
    accounts.add_user(f, "ana", PW)
    token = accounts.login(f, "ana", PW)
    accounts.reset_password(f, "ana", "a brand new passphrase")
    assert accounts.session_user(f, token) is None
    assert accounts.login(f, "ana", "a brand new passphrase") is not None


def test_csrf_token_binds_to_session(tmp_path):
    t1, t2 = "session-one", "session-two"
    csrf = accounts.csrf_token(t1)
    assert accounts.verify_csrf(t1, csrf)
    assert not accounts.verify_csrf(t2, csrf)
    assert not accounts.verify_csrf(t1, "")


def test_logout_removes_session(tmp_path):
    f = tmp_path / "accounts.json"
    accounts.add_user(f, "ana", PW)
    token = accounts.login(f, "ana", PW)
    accounts.logout(f, token)
    assert accounts.session_user(f, token) is None


# ---- keychain -------------------------------------------------------------------------------
class FakeKeyring:
    def __init__(self, value):
        self.value = value

    def get_password(self, service, user):
        return self.value


def test_environment_key_wins_over_keychain():
    key = generate_key()
    got = keychain.load_key_any({"AISTUDIO_KEY": key}, keyring_module=FakeKeyring("unused"))
    assert len(got) == 32


def test_keychain_used_when_no_environment_key():
    key = generate_key()
    assert len(keychain.load_key_any({}, keyring_module=FakeKeyring(key))) == 32


def test_missing_keychain_entry_is_explained():
    with pytest.raises(CryptoError):
        keychain.load_key_any({}, keyring_module=FakeKeyring(None))


def test_no_key_and_no_extra_says_so(monkeypatch):
    import builtins
    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "keyring":
            raise ImportError("missing")
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(keychain.KeychainUnavailable, match="keychain"):
        keychain.load_key_any({})


# ---- key rotation -----------------------------------------------------------------------------
def _root_with_files(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    old = base64.b64decode(generate_key())
    (root / "a.jsonl").write_bytes(b"alpha\n")
    encrypt_file(root / "a.jsonl", old)
    (root / "a.jsonl").unlink()
    sub = root / "runs"
    sub.mkdir()
    (sub / "b.bin").write_text("beta")
    encrypt_file(sub / "b.bin", old)
    (sub / "b.bin").unlink()
    return root, old


def test_rotation_reencrypts_and_old_key_stops_working(tmp_path):
    root, old = _root_with_files(tmp_path)
    new = base64.b64decode(generate_key())
    res = rotation.rotate(root, old, new, tmp_path / "rb")
    assert res["rotated"] == 2
    with pytest.raises(CryptoError):
        decrypt_bytes((root / "a.jsonl.enc").read_bytes(), old, aad=b"a.jsonl")
    assert decrypt_bytes((root / "a.jsonl.enc").read_bytes(), new, aad=b"a.jsonl") == b"alpha\n"


def test_rotation_dry_run_changes_nothing(tmp_path):
    root, old = _root_with_files(tmp_path)
    before = (root / "a.jsonl.enc").read_bytes()
    res = rotation.rotate(root, old, base64.b64decode(generate_key()), tmp_path / "rb", dry_run=True)
    assert res["dry_run"] and (root / "a.jsonl.enc").read_bytes() == before


def test_rollback_restores_the_old_files(tmp_path):
    root, old = _root_with_files(tmp_path)
    before = (root / "a.jsonl.enc").read_bytes()
    rb = tmp_path / "rb"
    rotation.rotate(root, old, base64.b64decode(generate_key()), rb)
    assert rotation.rollback(root, rb) == 2
    assert (root / "a.jsonl.enc").read_bytes() == before


def test_rotation_fails_before_touching_anything_with_wrong_old_key(tmp_path):
    root, old = _root_with_files(tmp_path)
    before = (root / "a.jsonl.enc").read_bytes()
    with pytest.raises(CryptoError):
        rotation.rotate(root, base64.b64decode(generate_key()), base64.b64decode(generate_key()), tmp_path / "rb")
    assert (root / "a.jsonl.enc").read_bytes() == before


def test_rollback_folder_inside_root_is_not_rotated(tmp_path):
    root, old = _root_with_files(tmp_path)
    rb = root / "backups"
    res = rotation.rotate(root, old, base64.b64decode(generate_key()), rb)
    assert res["rotated"] == 2
    assert all("backups" not in f for f in res["files"])


# ---- encrypted backups --------------------------------------------------------------------------
def _workspace(tmp_path):
    ws = tmp_path / "ws"
    (ws / "data").mkdir(parents=True)
    (ws / "data" / "a.txt").write_text("hello")
    (ws / "data" / "nested").mkdir()
    (ws / "data" / "nested" / "b.txt").write_text("world")
    return ws


def test_backup_round_trip(tmp_path):
    ws = _workspace(tmp_path)
    key = base64.b64decode(generate_key())
    archive = tmp_path / "ws.aisb.bak"
    res = backup.create([ws / "data"], archive, key)
    assert res["files"] == 2
    assert backup.verify(archive, key)["ok"]
    dest = tmp_path / "restored"
    out = backup.restore(archive, key, dest)
    assert out["restored"] == 2
    found = sorted(p.name for p in dest.rglob("*.txt"))
    assert found == ["a.txt", "b.txt"]


def test_tampered_archive_is_refused(tmp_path):
    ws = _workspace(tmp_path)
    key = base64.b64decode(generate_key())
    archive = tmp_path / "ws.bak"
    backup.create([ws / "data"], archive, key)
    blob = bytearray(archive.read_bytes())
    blob[-5] ^= 0xFF
    archive.write_bytes(bytes(blob))
    with pytest.raises(CryptoError):
        backup.verify(archive, key)


def test_wrong_key_cannot_open_archive(tmp_path):
    ws = _workspace(tmp_path)
    archive = tmp_path / "ws.bak"
    backup.create([ws / "data"], archive, base64.b64decode(generate_key()))
    with pytest.raises(CryptoError):
        backup.verify(archive, base64.b64decode(generate_key()))


def test_restore_refuses_path_traversal(tmp_path):
    key = base64.b64decode(generate_key())
    payload = b"evil"
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        info = tarfile.TarInfo("../escape.txt")
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))
        manifest = json.dumps({"members": {"../escape.txt": __import__("hashlib").sha256(payload).hexdigest()}}).encode()
        mi = tarfile.TarInfo(backup.MANIFEST)
        mi.size = len(manifest)
        tar.addfile(mi, io.BytesIO(manifest))
    archive = tmp_path / "evil.bak"
    archive.write_bytes(encrypt_bytes(buf.getvalue(), key, aad=backup.AAD))
    with pytest.raises(backup.BackupError, match="outside"):
        backup.restore(archive, key, tmp_path / "dest")
    assert not (tmp_path / "escape.txt").exists()


# ---- detector interface ---------------------------------------------------------------------
def test_test_double_spans_are_redacted():
    text = "Ana called from Berlin"
    d = detect.TestDouble([detect.Span(0, 3, "name"), detect.Span(16, 22, "name")])
    spans = d.detect_text(text)
    assert detect.redact(text, spans) == "[redacted] called from [redacted]"


def test_out_of_range_spans_are_dropped():
    d = detect.TestDouble([detect.Span(0, 999, "name")])
    assert d.detect_text("short") == []


def test_real_detectors_say_they_are_not_installed():
    with pytest.raises(detect.DetectorUnavailable):
        detect.get("ner-model")
    with pytest.raises(ValueError):
        detect.get("unknown")


# ---- data-subject export ---------------------------------------------------------------------
def test_subject_export_finds_matches_by_meta_and_id(tmp_path):
    f = tmp_path / "d.jsonl"
    write_records([Record(text="a", label="x", id="s-1", meta={"subject_id": "p9"}),
                   Record(text="b", label="x", id="p9"),
                   Record(text="c", label="x", id="other")], f)
    out = tmp_path / "export.json"
    res = subject.export_subject([f], "p9", out)
    assert res["records"] == 2
    payload = json.loads(out.read_text())
    assert "p9" not in json.dumps(payload["subject_digest"]) and len(payload["subject_digest"]) == 64


# ---- CLI ---------------------------------------------------------------------------------------
def test_cli_users_add_list_and_disable(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.stdin", io.StringIO(PW + "\n"))
    assert main(["users", "add", "ana", "--role", "trainer", "--password-stdin"]) == 0
    capsys.readouterr()
    assert main(["users", "list"]) == 0
    assert "ana" in capsys.readouterr().out
    assert main(["users", "disable", "ana"]) == 0


def test_cli_backup_and_rotation_round_trip(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    key = generate_key()
    monkeypatch.setenv("AISTUDIO_KEY", key)
    ws = _workspace(tmp_path)
    archive = tmp_path / "ws.bak"
    assert main(["backup", "create", str(ws / "data"), "-o", str(archive)]) == 0
    capsys.readouterr()
    assert main(["backup", "verify", str(archive)]) == 0
    newkey = tmp_path / "newkey.txt"
    newkey.write_text(generate_key())
    assert main(["rotate-key", str(ws), "--new-key-file", str(newkey), "--dry-run"]) == 0


def test_cli_subject_export(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "d.jsonl"
    write_records([Record(text="a", label="x", id="p1")], f)
    assert main(["privacy", "export-subject", "p1", str(f), "-o", str(tmp_path / "e.json")]) == 0
    assert json.loads((tmp_path / "e.json").read_text())["records"][0]["id"] == "p1"
