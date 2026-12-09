"""AES-256-GCM encryption at rest.

The key comes only from the AISTUDIO_KEY environment variable (base64 of 32 random bytes).
It is never read from a config file. The OS keychain is not available in this environment,
so the environment variable is the supported source; see docs/privacy-and-retention.md.

File format: MAGIC (4 bytes) | nonce (12 bytes) | AES-GCM ciphertext+tag.
The file's name is bound as associated data, so renaming an encrypted file makes it fail
to decrypt. That stops a file being silently swapped for another dataset.
"""
from __future__ import annotations

import base64
import os
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

MAGIC = b"AIS1"
KEY_ENV = "AISTUDIO_KEY"
NONCE_LEN = 12


class CryptoError(RuntimeError):
    pass


def generate_key() -> str:
    return base64.b64encode(os.urandom(32)).decode("ascii")


def load_key(environ=None) -> bytes:
    env = os.environ if environ is None else environ
    raw = env.get(KEY_ENV)
    if not raw:
        raise CryptoError(f"{KEY_ENV} is not set; generate a key with `aistudio keygen` and export it")
    try:
        key = base64.b64decode(raw, validate=True)
    except ValueError as exc:
        raise CryptoError(f"{KEY_ENV} is not valid base64") from exc
    if len(key) != 32:
        raise CryptoError(f"{KEY_ENV} must decode to 32 bytes, got {len(key)}")
    return key


def encrypt_bytes(data: bytes, key: bytes, aad: bytes) -> bytes:
    nonce = os.urandom(NONCE_LEN)
    return MAGIC + nonce + AESGCM(key).encrypt(nonce, data, aad)


def decrypt_bytes(blob: bytes, key: bytes, aad: bytes) -> bytes:
    if not blob.startswith(MAGIC):
        raise CryptoError("not an encrypted aistudio file (bad header)")
    nonce = blob[len(MAGIC):len(MAGIC) + NONCE_LEN]
    body = blob[len(MAGIC) + NONCE_LEN:]
    try:
        return AESGCM(key).decrypt(nonce, body, aad)
    except InvalidTag as exc:
        raise CryptoError("decryption failed: wrong key, or the file was modified or renamed") from exc


def encrypt_file(src: str | Path, key: bytes, dst: str | Path | None = None) -> Path:
    """Write an encrypted copy. The source is left in place; removing it needs an explicit choice."""
    src = Path(src)
    dst = Path(dst) if dst else src.with_name(src.name + ".enc")
    blob = encrypt_bytes(src.read_bytes(), key, aad=src.name.encode("utf-8"))
    tmp = dst.with_name(dst.name + ".tmp")
    tmp.write_bytes(blob)
    os.replace(tmp, dst)
    return dst


def decrypt_file(src: str | Path, key: bytes) -> bytes:
    """AAD is the name without the trailing .enc, which is the name the plaintext had."""
    src = Path(src)
    original_name = src.name[:-4] if src.name.endswith(".enc") else src.name
    return decrypt_bytes(src.read_bytes(), key, aad=original_name.encode("utf-8"))
