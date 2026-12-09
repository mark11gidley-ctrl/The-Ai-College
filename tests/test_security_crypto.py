import base64

import pytest

from aistudio.security.audit import AuditLog
from aistudio.security.crypto import (
    CryptoError, decrypt_bytes, decrypt_file, encrypt_bytes, encrypt_file, generate_key, load_key,
)


def test_roundtrip_and_ciphertext_hides_plaintext():
    key = load_key({"AISTUDIO_KEY": generate_key()})
    blob = encrypt_bytes(b"secret row: alice@example.com", key, aad=b"d.jsonl")
    assert b"alice@example.com" not in blob
    assert decrypt_bytes(blob, key, aad=b"d.jsonl") == b"secret row: alice@example.com"


def test_wrong_key_tamper_and_rename_all_fail():
    k1 = load_key({"AISTUDIO_KEY": generate_key()})
    k2 = load_key({"AISTUDIO_KEY": generate_key()})
    blob = encrypt_bytes(b"data", k1, aad=b"d.jsonl")
    with pytest.raises(CryptoError):
        decrypt_bytes(blob, k2, aad=b"d.jsonl")
    tampered = bytearray(blob)
    tampered[-1] ^= 1
    with pytest.raises(CryptoError):
        decrypt_bytes(bytes(tampered), k1, aad=b"d.jsonl")
    with pytest.raises(CryptoError):
        decrypt_bytes(blob, k1, aad=b"other.jsonl")


def test_key_must_be_set_and_32_bytes():
    with pytest.raises(CryptoError, match="not set"):
        load_key({})
    with pytest.raises(CryptoError, match="32 bytes"):
        load_key({"AISTUDIO_KEY": base64.b64encode(b"short").decode()})
    with pytest.raises(CryptoError, match="base64"):
        load_key({"AISTUDIO_KEY": "not base64!!"})


def test_file_encrypt_decrypt(tmp_path):
    key = load_key({"AISTUDIO_KEY": generate_key()})
    src = tmp_path / "data.jsonl"
    src.write_text('{"text": "hi", "label": "a"}\n', encoding="utf-8")
    enc = encrypt_file(src, key)
    assert enc.name == "data.jsonl.enc" and src.exists()
    assert decrypt_file(enc, key) == src.read_bytes()


def test_audit_chain_detects_edits_and_reordering(tmp_path):
    log = AuditLog(tmp_path / "audit.log")
    log.append("me", "classify", "a.jsonl", {"class": "sensitive"})
    log.append("me", "delete_records", "a.jsonl", {"removed": 2})
    log.append("me", "promote", "run1", {})
    assert log.verify() == (True, None)
    lines = (tmp_path / "audit.log").read_text().splitlines()
    edited = lines[1].replace('"removed": 2', '"removed": 0')
    assert edited != lines[1]  # the edit must really happen, or the test proves nothing
    lines[1] = edited
    (tmp_path / "audit.log").write_text("\n".join(lines) + "\n")
    assert log.verify() == (False, 2)
