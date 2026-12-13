"""Canonical encoding and hashing shared by every signed or logged object.

Signed bodies are canonical JSON: sorted keys, no whitespace, ASCII only.
Floats are refused outright: signatures must not depend on float formatting,
and no signed message in this package ever needs a real number (this also
keeps decrypted CKKS values out of anything sent to the database holder).
"""

from __future__ import annotations

import base64
import hashlib
import json
import secrets
from typing import Any, Iterable


def _check(value: Any, path: str = "$") -> None:
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return
    if isinstance(value, float):
        raise TypeError(f"{path}: floats are not allowed in canonical objects")
    if isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            _check(item, f"{path}[{i}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{path}: keys must be strings")
            _check(item, f"{path}.{key}")
        return
    raise TypeError(f"{path}: unsupported type {type(value).__name__}")


def canonical_bytes(obj: Any) -> bytes:
    _check(obj)
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest(obj: Any, domain: str) -> str:
    """Domain-separated SHA-256 of a canonical object."""

    return sha256_hex(domain.encode("ascii") + b"\x00" + canonical_bytes(obj))


def b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii")


def unb64(text: str) -> bytes:
    if not isinstance(text, str):
        raise TypeError("expected base64 text")
    return base64.urlsafe_b64decode(text.encode("ascii"))


def new_id() -> str:
    return secrets.token_hex(16)


def new_salt() -> str:
    return secrets.token_hex(32)


class StreamDigest:
    """Length-prefixed SHA-256 over a sequence of byte blobs.

    Used for ciphertext payloads: A computes it before sending, B recomputes it
    while reading the stream (see ``tee``) and checks it before releasing any
    response.
    """

    def __init__(self, domain: str):
        self._hash = hashlib.sha256(domain.encode("ascii") + b"\x00")
        self.count = 0
        self.nbytes = 0

    def update(self, blob: bytes) -> None:
        if not isinstance(blob, (bytes, bytearray)):
            raise TypeError("payload blobs must be bytes")
        self._hash.update(len(blob).to_bytes(8, "big"))
        self._hash.update(blob)
        self.count += 1
        self.nbytes += len(blob)

    def hexdigest(self) -> str:
        return self._hash.copy().hexdigest()

    def tee(self, blobs: Iterable[bytes]):
        for blob in blobs:
            self.update(blob)
            yield blob


def stream_digest(blobs: Iterable[bytes], domain: str) -> str:
    acc = StreamDigest(domain)
    for blob in blobs:
        acc.update(blob)
    return acc.hexdigest()


def commit(value: Any, salt: str, domain: str) -> str:
    """Hiding, binding commitment H(domain || salt || canonical(value))."""

    if not isinstance(salt, str) or len(salt) < 32:
        raise ValueError("commitment salt must be at least 128 bits of hex")
    return digest({"salt": salt, "value": value}, domain)
