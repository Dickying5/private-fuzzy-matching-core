"""Accountability chain and post-hit disclosure for regulated screening.

See docs/ACCOUNTABILITY_AND_DISCLOSURE.md. Needs ``cryptography`` (Ed25519,
X25519, AES-GCM); does not need TenSEAL, so the message layer can be tested
and audited on its own.
"""

from .agreement import DataSharingAgreement
from .audit import AuditReport, audit_log
from .canonical import commit, stream_digest
from .disclosure import DisclosureDesk, HitVerifier
from .escrow import EscrowKey
from .identity import (ROLE_COMPLIANCE, ROLE_QUERIER, ROLE_RESPONDER, ROLE_WITNESS,
                       InstitutionKey, SignatureError, TrustStore, envelope_digest)
from .messages import AuthorizationError, BucketToken, MatchToken
from .querier import AccountableQuerier, QueryRecord, ReceiptError, verify_opening
from .responder import AccountableResponder, RequestEvidence
from .translog import (Cosigner, EquivocationError, LogError, TransparencyLog,
                       verify_consistency, verify_inclusion)

__all__ = [
    "AccountableQuerier", "AccountableResponder", "AuditReport", "AuthorizationError", "BucketToken",
    "Cosigner",
    "DataSharingAgreement", "DisclosureDesk", "EquivocationError", "EscrowKey", "HitVerifier",
    "InstitutionKey", "LogError", "MatchToken", "QueryRecord", "ROLE_COMPLIANCE", "ROLE_QUERIER",
    "ROLE_RESPONDER", "ROLE_WITNESS", "ReceiptError", "RequestEvidence", "SignatureError",
    "TransparencyLog", "TrustStore", "audit_log", "commit", "envelope_digest", "stream_digest",
    "verify_consistency", "verify_inclusion", "verify_opening",
]
