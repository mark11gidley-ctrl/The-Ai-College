"""Key source from the OS keychain through `keyring`, behind the `keychain` extra. Environment
variables still work and are tried first. Without the extra, asking for the keychain says so."""
from __future__ import annotations

import os

from aistudio.security.crypto import KEY_ENV, CryptoError, load_key

SERVICE = "aistudio"


class KeychainUnavailable(RuntimeError):
    pass


def load_key_any(environ=None, *, keyring_module=None, service: str = SERVICE, user: str = "AISTUDIO_KEY") -> bytes:
    env = os.environ if environ is None else environ
    if env.get(KEY_ENV):
        return load_key(env)
    kr = keyring_module
    if kr is None:
        try:
            import keyring as kr  # type: ignore
        except ImportError as exc:
            raise KeychainUnavailable("no AISTUDIO_KEY set and the 'keychain' extra is not installed "
                                      "(pip install 'aistudio[keychain]')") from exc
    raw = kr.get_password(service, user)
    if not raw:
        raise CryptoError(f"no key stored in the keychain under {service}/{user}")
    return load_key({KEY_ENV: raw})
