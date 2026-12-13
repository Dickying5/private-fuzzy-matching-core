"""Institution signing keys, pinned trust store and signed envelopes (Ed25519).

An envelope is ``{"body": {...}, "signer": {...}, "sig": "<base64>"}``. The
signature covers the canonical encoding of body and signer together, under a
domain tag, so a signature for one message type cannot be reused for another
(every body also carries its own ``type``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (Ed25519PrivateKey,
                                                               Ed25519PublicKey)

from .canonical import b64, canonical_bytes, sha256_hex, unb64

SIG_DOMAIN = b"pfm.signed-envelope.v1\x00"

# Roles used by this package. A deployment may pin more.
ROLE_QUERIER = "querier"
ROLE_RESPONDER = "responder"
ROLE_COMPLIANCE = "compliance"
ROLE_WITNESS = "witness"


class SignatureError(PermissionError):
    """An envelope failed verification against the trust store."""


def _raw_public(key: Ed25519PublicKey) -> bytes:
    return key.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def key_id_of(public: Ed25519PublicKey) -> str:
    return sha256_hex(_raw_public(public))[:32]


@dataclass
class InstitutionKey:
    """One signing key of one institution in one role."""

    institution: str
    role: str
    private: Ed25519PrivateKey = field(repr=False)

    @classmethod
    def generate(cls, institution: str, role: str) -> "InstitutionKey":
        if not institution or not role:
            raise ValueError("institution and role are required")
        return cls(institution, role, Ed25519PrivateKey.generate())

    @property
    def public(self) -> Ed25519PublicKey:
        return self.private.public_key()

    @property
    def key_id(self) -> str:
        return key_id_of(self.public)

    def public_raw(self) -> bytes:
        return _raw_public(self.public)

    def sign(self, body: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(body, dict) or not isinstance(body.get("type"), str):
            raise ValueError("signed bodies must be dicts with a 'type'")
        signer = {"institution": self.institution, "role": self.role, "key_id": self.key_id}
        message = SIG_DOMAIN + canonical_bytes({"body": body, "signer": signer})
        return {"body": body, "signer": signer, "sig": b64(self.private.sign(message))}


class TrustStore:
    """Pinned public keys: (institution, role) -> set of Ed25519 keys."""

    def __init__(self) -> None:
        self._keys: dict[tuple[str, str], dict[str, Ed25519PublicKey]] = {}

    def pin(self, institution: str, role: str, public: Ed25519PublicKey | bytes) -> str:
        if isinstance(public, (bytes, bytearray)):
            public = Ed25519PublicKey.from_public_bytes(bytes(public))
        kid = key_id_of(public)
        self._keys.setdefault((institution, role), {})[kid] = public
        return kid

    def pin_key(self, key: InstitutionKey) -> str:
        return self.pin(key.institution, key.role, key.public)

    def revoke(self, institution: str, role: str, key_id: str) -> None:
        self._keys.get((institution, role), {}).pop(key_id, None)

    def verify(self, envelope: Any, *, institution: str | None = None,
               role: str | None = None, body_type: str | None = None) -> dict[str, Any]:
        """Return the body if the envelope verifies; raise ``SignatureError`` otherwise."""

        if (not isinstance(envelope, dict) or set(envelope) != {"body", "signer", "sig"}
                or not isinstance(envelope["body"], dict) or not isinstance(envelope["signer"], dict)):
            raise SignatureError("malformed envelope")
        body, signer = envelope["body"], envelope["signer"]
        if set(signer) != {"institution", "role", "key_id"}:
            raise SignatureError("malformed signer")
        if institution is not None and signer["institution"] != institution:
            raise SignatureError("signed by an unexpected institution")
        if role is not None and signer["role"] != role:
            raise SignatureError("signed in an unexpected role")
        if body_type is not None and body.get("type") != body_type:
            raise SignatureError("unexpected message type")
        public = self._keys.get((signer["institution"], signer["role"]), {}).get(signer["key_id"])
        if public is None:
            raise SignatureError("signer key is not pinned")
        try:
            message = SIG_DOMAIN + canonical_bytes({"body": body, "signer": signer})
            public.verify(unb64(envelope["sig"]), message)
        except (InvalidSignature, TypeError, ValueError) as exc:
            raise SignatureError("bad signature") from exc
        return body


def envelope_digest(envelope: dict[str, Any]) -> str:
    """Digest of a whole signed envelope (what logs and receipts reference)."""

    return sha256_hex(b"pfm.envelope.v1\x00" + canonical_bytes(envelope))
