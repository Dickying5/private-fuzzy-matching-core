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
TOKEN_FIELDS = frozenset({"request_id", "lane", "probe", "position", "column"})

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


def is_nonneg_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0
