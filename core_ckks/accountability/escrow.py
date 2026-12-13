"""Sealed escrow to B's compliance unit (X25519 + HKDF-SHA256 + AES-256-GCM).

B's matching service holds only the compliance unit's *public* escrow key. It
seals what is needed to resolve match tokens later (the per-lane centroid
permutations of a batch) and keeps only the sealed record. Without the
compliance unit's private key the service itself cannot resolve a token, so a
hit stays invisible to B's operational side until a formal disclosure request
reaches compliance.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from .canonical import b64, canonical_bytes, digest, unb64

INFO = b"pfm.escrow.v1"


class EscrowError(ValueError):
    """A sealed record could not be opened."""


def _raw(public: X25519PublicKey) -> bytes:
    return public.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def _kdf(shared: bytes, epk: bytes, rpk: bytes) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=epk + rpk, info=INFO).derive(shared)


@dataclass
class EscrowKey:
    """Compliance unit's escrow key pair. Only ``public_raw()`` leaves compliance."""

    private: X25519PrivateKey = field(repr=False)

    @classmethod
    def generate(cls) -> "EscrowKey":
        return cls(X25519PrivateKey.generate())

    def public_raw(self) -> bytes:
        return _raw(self.private.public_key())

    def open(self, sealed: dict[str, Any], aad: dict[str, Any]) -> dict[str, Any]:
        try:
            if set(sealed) != {"type", "rpk", "epk", "nonce", "ct"} or sealed["type"] != "sealed_escrow":
                raise EscrowError("malformed sealed record")
            rpk = self.public_raw()
            if unb64(sealed["rpk"]) != rpk:
                raise EscrowError("sealed to another escrow key")
            epk = unb64(sealed["epk"])
            shared = self.private.exchange(X25519PublicKey.from_public_bytes(epk))
            plain = AESGCM(_kdf(shared, epk, rpk)).decrypt(unb64(sealed["nonce"]), unb64(sealed["ct"]),
                                                           canonical_bytes(aad))
        except (InvalidTag, ValueError, TypeError, KeyError) as exc:
            if isinstance(exc, EscrowError):
                raise
            raise EscrowError("escrow record does not open") from exc
        return json.loads(plain.decode("ascii"))


def seal(recipient_public: bytes, payload: dict[str, Any], aad: dict[str, Any]) -> dict[str, Any]:
    """Seal ``payload`` to ``recipient_public``; ``aad`` is bound but not hidden."""

    rpk = bytes(recipient_public)
    ephemeral = X25519PrivateKey.generate()
    epk = _raw(ephemeral.public_key())
    shared = ephemeral.exchange(X25519PublicKey.from_public_bytes(rpk))
    nonce = os.urandom(12)
    ct = AESGCM(_kdf(shared, epk, rpk)).encrypt(nonce, canonical_bytes(payload), canonical_bytes(aad))
    return {"type": "sealed_escrow", "rpk": b64(rpk), "epk": b64(epk), "nonce": b64(nonce), "ct": b64(ct)}


def sealed_digest(sealed: dict[str, Any]) -> str:
    return digest(sealed, "pfm.escrow-record.v1")
