"""Message types, domains and the strict field sets both sides check."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

VERSION = 1

# Stream digest domains (ciphertext payloads, never logged themselves).
D_ROUND1 = "pfm.payload.round1.v1"
D_ROUND2_MATCH = "pfm.payload.round2.match.v1"
D_ROUND2_SELECT = "pfm.payload.round2.select.v1"
D_RESPONSE1 = "pfm.payload.response1.v1"
D_RESPONSE2 = "pfm.payload.response2.v1"
D_GARBLED = "pfm.payload.garbled.v1"          # three-way output: garbled comparison

# Commitment domains.
C_CASE = "pfm.commit.case.v1"
C_QUERY = "pfm.commit.query.v1"
C_TICKET = "pfm.commit.ticket.v1"

T_AUTH1 = "query_authorization"
T_AUTH2 = "round2_authorization"
T_RECEIPT = "query_receipt"
T_DISCLOSURE = "disclosure_request"
T_PACKAGE = "disclosure_package"
T_REFUSAL = "disclosure_refusal"
T_COMPLETION = "comparison_completion"

OUTPUT_MODES = ("masked_scores", "three_way")
BUCKETS = ("hit", "gray")                     # buckets that can be disclosed

AUTH1_FIELDS = frozenset({
    "type", "version", "agreement", "requester", "responder", "request_id", "issued_at",
    "expires_at", "legal_basis", "purpose", "case_commitment", "query_commitments", "lanes",
    "context_id", "payload_digest", "known_log_size"})
AUTH2_FIELDS = frozenset({
    "type", "version", "agreement", "requester", "responder", "request_id", "issued_at",
    "expires_at", "ticket_commitment", "probes", "match_digest", "selector_digest",
    "known_log_size"})
DISCLOSURE_FIELDS = frozenset({
    "type", "version", "agreement", "requester", "responder", "disclosure_id", "issued_at",
    "expires_at", "token", "case_opening", "query_opening", "instrument", "requested_fields"})
COMPLETION_FIELDS = frozenset({
    "type", "version", "agreement", "requester", "responder", "request_id", "issued_at",
    "expires_at", "outcome", "ok_label", "known_log_size"})
TOKEN_FIELDS = frozenset({"request_id", "lane", "probe", "position", "column"})
BUCKET_TOKEN_FIELDS = frozenset({"request_id", "lane", "bucket", "proof"})

HANDLING_MARKER = "CONFIDENTIAL - NO CUSTOMER CONTACT"


class AuthorizationError(PermissionError):
    """B refused a query or Round 2 authorization. ``code`` is logged."""

    def __init__(self, code: str, message: str = ""):
        super().__init__(message or code)
        self.code = code


@dataclass(frozen=True)
class MatchToken:
    """Pseudonymous reference to one Round 2 output slot that A saw as a hit.

    ``position`` refers to B's secret per-lane centroid permutation (sealed in
    escrow), so the token resolves to a record only at B's compliance unit.
    It contains indices A chose or observed, never a decrypted value.
    """

    request_id: str
    lane: int
    probe: int
    position: int
    column: int

    def to_dict(self) -> dict[str, Any]:
        return {"request_id": self.request_id, "lane": self.lane, "probe": self.probe,
                "position": self.position, "column": self.column}

    @classmethod
    def from_dict(cls, data: Any) -> "MatchToken":
        if not isinstance(data, dict) or set(data) != TOKEN_FIELDS:
            raise ValueError("malformed match token")
        ints = [data[name] for name in ("lane", "probe", "position", "column")]
        if not isinstance(data["request_id"], str) or any(
                isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in ints):
            raise ValueError("malformed match token")
        return cls(data["request_id"], *ints)


@dataclass(frozen=True)
class BucketToken:
    """Reference to one lane's three-way result (``hit`` or ``gray``).

    ``proof`` is the garbled-circuit output label A obtained for that lane's
    bucket wire, hex encoded. B committed to its digest when garbling and
    sealed the digests to compliance, so the label proves the bucket without
    any score, slot, probe or column: A never learned those.
    """

    request_id: str
    lane: int
    bucket: str
    proof: str

    def to_dict(self) -> dict[str, Any]:
        return {"request_id": self.request_id, "lane": self.lane, "bucket": self.bucket,
                "proof": self.proof}

    @classmethod
    def from_dict(cls, data: Any) -> "BucketToken":
        if not isinstance(data, dict) or set(data) != BUCKET_TOKEN_FIELDS:
            raise ValueError("malformed bucket token")
        proof = data["proof"]
        if (not isinstance(data["request_id"], str) or not is_nonneg_int(data["lane"])
                or data["bucket"] not in BUCKETS or not isinstance(proof, str) or len(proof) != 32
                or any(ch not in "0123456789abcdef" for ch in proof)):
            raise ValueError("malformed bucket token")
        return cls(data["request_id"], data["lane"], data["bucket"], proof)


def token_from_dict(data: Any) -> "MatchToken | BucketToken":
    if isinstance(data, dict) and set(data) == BUCKET_TOKEN_FIELDS:
        return BucketToken.from_dict(data)
    return MatchToken.from_dict(data)


def is_nonneg_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0
