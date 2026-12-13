"""Querier (Party A) side: signed authorizations, receipt checks, openings.

A keeps, per request, the openings of its commitments (case reference and the
canonical form of every lane's query, each with its salt). These are as
sensitive as the queries themselves: they stay with A and leave only in a
disclosure request or to A's own supervisor.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from .agreement import DataSharingAgreement
from .canonical import commit, new_id, new_salt, sha256_hex
from .identity import (ROLE_COMPLIANCE, ROLE_QUERIER, ROLE_RESPONDER, InstitutionKey, SignatureError,
                       TrustStore, envelope_digest)
from .messages import (C_CASE, C_QUERY, C_TICKET, HANDLING_MARKER, T_AUTH1, T_AUTH2,
                       T_COMPLETION, T_DISCLOSURE, T_PACKAGE, T_RECEIPT, T_REFUSAL, VERSION,
                       BucketToken, MatchToken)
from .translog import Cosigner, LogError, leaf_hash, verify_checkpoint, verify_inclusion


class ReceiptError(ValueError):
    """A receipt from B did not check out. Keep it: it is evidence."""


@dataclass
class QueryRecord:
    """A's private record of one authorized batch."""

    request_id: str
    case_ref: str
    case_salt: str = field(repr=False)
    queries: list[dict[str, Any]] = field(repr=False)
    query_salts: list[str] = field(repr=False)
    real_lanes: int
    authorization: dict[str, Any] = field(repr=False)
    round2: dict[str, Any] | None = field(default=None, repr=False)
    receipts: list[dict[str, Any]] = field(default_factory=list, repr=False)
    probes: int | None = None
    completion: dict[str, Any] | None = field(default=None, repr=False)   # three-way output


class AccountableQuerier:
    def __init__(self, key: InstitutionKey, agreement: DataSharingAgreement, trust: TrustStore, *,
                 log_id: str, clock: Callable[[], float] = time.time):
        if key.role != ROLE_QUERIER or key.institution != agreement.querier:
            raise ValueError("querier key does not match the agreement")
        self.key = key
        self.agreement = agreement
        self.trust = trust
        self.clock = clock
        self.cosigner = Cosigner(key, trust, responder=agreement.responder, log_id=log_id)
        self.records: dict[str, QueryRecord] = {}
        self.cosignatures: list[dict[str, Any]] = []

    # -------------------------------------------------------------- round 1
    def authorize_round1(self, *, case_ref: str, legal_basis: str, purpose: str,
                         queries: Sequence[dict[str, Any]], real_lanes: int | None = None,
                         context_id: str, payload_digest: str) -> QueryRecord:
        if not case_ref or not isinstance(case_ref, str):
            raise ValueError("a case reference is required")
        if legal_basis not in self.agreement.legal_bases:
            raise ValueError(f"legal basis {legal_basis!r} is not in the agreement")
        if purpose not in self.agreement.purposes:
            raise ValueError(f"purpose {purpose!r} is not in the agreement")
        lanes = len(queries)
        if lanes not in self.agreement.batch_sizes:
            raise ValueError(f"batch of {lanes} is not an agreed size {self.agreement.batch_sizes}")
        now = int(self.clock())
        case_salt = new_salt()
        salts = [new_salt() for _ in queries]
        body = {
            "type": T_AUTH1, "version": VERSION, "agreement": self.agreement.digest,
            "requester": self.key.institution, "responder": self.agreement.responder,
            "request_id": new_id(), "issued_at": now,
            "expires_at": now + self.agreement.authorization_ttl_seconds,
            "legal_basis": legal_basis, "purpose": purpose,
            "case_commitment": commit(case_ref, case_salt, C_CASE),
            "query_commitments": [commit(q, s, C_QUERY) for q, s in zip(queries, salts)],
            "lanes": lanes, "context_id": context_id, "payload_digest": payload_digest,
            "known_log_size": self.cosigner.last_size,
        }
        record = QueryRecord(body["request_id"], case_ref, case_salt, [dict(q) for q in queries],
                             salts, lanes if real_lanes is None else int(real_lanes),
                             self.key.sign(body))
        self.records[record.request_id] = record
        return record

    # -------------------------------------------------------------- round 2
    def authorize_round2(self, request_id: str, *, ticket_id: str, probes: int,
                         match_digest: str, selector_digest: str) -> dict[str, Any]:
        record = self.records[request_id]
        if record.round2 is not None:
            raise ValueError("Round 2 was already authorized for this request")
        now = int(self.clock())
        body = {
            "type": T_AUTH2, "version": VERSION, "agreement": self.agreement.digest,
            "requester": self.key.institution, "responder": self.agreement.responder,
            "request_id": request_id, "issued_at": now,
            "expires_at": now + self.agreement.authorization_ttl_seconds,
            "ticket_commitment": sha256_hex((C_TICKET + "\x00" + ticket_id).encode("ascii")),
            "probes": int(probes), "match_digest": match_digest, "selector_digest": selector_digest,
            "known_log_size": self.cosigner.last_size,
        }
        record.round2 = self.key.sign(body)
        record.probes = int(probes)
        return record.round2

    # ------------------------------------------------- three-way completion
    def complete_comparison(self, request_id: str, *, ok: bool, ok_label: bytes | None) -> dict[str, Any]:
        """Signed statement that the comparison ran, with the ``ok`` output label
        as proof; ``ok=False`` reports that it aborted (logged by B)."""

        record = self.records[request_id]
        if record.round2 is None or record.completion is not None:
            raise ValueError("no comparison to complete for this request")
        if ok and (not isinstance(ok_label, (bytes, bytearray)) or len(ok_label) != 16):
            raise ValueError("an ok completion needs the 16-byte ok label")
        now = int(self.clock())
        body = {
            "type": T_COMPLETION, "version": VERSION, "agreement": self.agreement.digest,
            "requester": self.key.institution, "responder": self.agreement.responder,
            "request_id": request_id, "issued_at": now,
            "expires_at": now + self.agreement.authorization_ttl_seconds,
            "outcome": "ok" if ok else "aborted", "ok_label": bytes(ok_label).hex() if ok else "",
            "known_log_size": self.cosigner.last_size,
        }
        record.completion = self.key.sign(body)
        return record.completion

    # -------------------------------------------------------------- receipts
    def accept_receipt(self, receipt: dict[str, Any], *, round_: int,
                       response_digest: str) -> dict[str, Any]:
        """Check B's receipt; on success cosign its checkpoint and keep both.

        Returns the cosignature, which A sends back to B (and may also send to
        a witness). Raises ``ReceiptError`` or ``EquivocationError``.
        """

        try:
            body = self.trust.verify(receipt, institution=self.agreement.responder,
                                     role=ROLE_RESPONDER, body_type=T_RECEIPT)
        except SignatureError as exc:
            raise ReceiptError(f"receipt signature: {exc}") from exc
        record = self.records.get(body.get("request_id"))
        if record is None:
            raise ReceiptError("receipt for an unknown request")
        auth = {1: record.authorization, 2: record.round2, 3: record.completion}.get(round_)
        if auth is None or body.get("round") != round_:
            raise ReceiptError("receipt for the wrong round")
        if body.get("authorization_digest") != envelope_digest(auth):
            raise ReceiptError("receipt does not reference my authorization")
        if body.get("response_digest") != response_digest:
            raise ReceiptError("response bytes differ from what B signed for")
        checkpoint = body.get("checkpoint")
        try:
            cp = verify_checkpoint(self.trust, checkpoint, responder=self.agreement.responder,
                                   log_id=self.cosigner.log_id)
        except LogError as exc:
            raise ReceiptError(f"receipt checkpoint: {exc}") from exc
        entries = body.get("entries") or []
        if not entries:
            raise ReceiptError("receipt lists no log entries")
        logged = []
        for item in entries:
            try:
                entry = item["entry"]
                if entry.get("request_id") != record.request_id or leaf_hash(entry) != item["hash"]:
                    raise ReceiptError("receipt entry does not belong to this request")
                if not verify_inclusion(entry["index"], cp["size"], item["hash"], item["proof"],
                                        cp["root"]):
                    raise ReceiptError("inclusion proof failed")
            except (KeyError, TypeError, AttributeError) as exc:
                raise ReceiptError("malformed receipt entry") from exc
            logged.append(entry)
        # The receipt must prove the two facts it exists for: B logged that it
        # accepted this authorization (or completion), and that it issued these
        # response bytes (Round 3: the garbled circuit it logged at comparison).
        auth_digest = envelope_digest(auth)
        if round_ == 3:
            accepted = any(e.get("event") == "completion" and e.get("decision") == "accepted"
                           and e.get("completion_digest") == auth_digest for e in logged)
            round2_digest = envelope_digest(record.round2)
            issued = any(e.get("event") == "comparison" and e.get("decision") == "issued"
                         and e.get("authorization_digest") == round2_digest
                         and e.get("garbled_digest") == response_digest for e in logged)
        else:
            accepted = any(e.get("event") == "authorization" and e.get("decision") == "accepted"
                           and e.get("authorization_digest") == auth_digest for e in logged)
            issued = any(e.get("event") == "response" and e.get("decision") == "issued"
                         and e.get("round") == round_ and e.get("authorization_digest") == auth_digest
                         and e.get("response_digest") == response_digest for e in logged)
        if not accepted:
            raise ReceiptError("receipt does not include the accepted authorization entry")
        if not issued:
            raise ReceiptError("receipt does not include the issued response entry")
        consistency = body.get("consistency") or {}
        if consistency.get("from_size") != self.cosigner.last_size:
            raise ReceiptError("consistency proof starts at the wrong size")
        try:
            cosignature = self.cosigner.accept(checkpoint, consistency.get("proof", []))
        except LogError:
            record.receipts.append(receipt)    # keep the evidence either way
            raise
        record.receipts.append(receipt)
        self.cosignatures.append(cosignature)
        return cosignature

    # ------------------------------------------------------------ disclosure
    def disclosure_request(self, token: MatchToken | BucketToken, *, instrument_kind: str,
                           instrument_ref: str, requested_fields: Sequence[str]) -> dict[str, Any]:
        record = self.records[token.request_id]
        if not 0 <= token.lane < record.real_lanes:
            raise ValueError("token lane is a padding lane or out of range")
        if instrument_kind not in self.agreement.disclosure_instruments:
            raise ValueError("instrument kind is not in the agreement")
        if not instrument_ref:
            raise ValueError("an instrument reference is required")
        now = int(self.clock())
        body = {
            "type": T_DISCLOSURE, "version": VERSION, "agreement": self.agreement.digest,
            "requester": self.key.institution, "responder": self.agreement.responder,
            "disclosure_id": new_id(), "issued_at": now,
            "expires_at": now + self.agreement.authorization_ttl_seconds,
            "token": token.to_dict(),
            "case_opening": {"case_ref": record.case_ref, "salt": record.case_salt},
            "query_opening": {"salt": record.query_salts[token.lane],
                              "query": record.queries[token.lane]},
            "instrument": {"kind": instrument_kind, "reference": instrument_ref},
            "requested_fields": sorted(set(requested_fields)),
        }
        return self.key.sign(body)

    def check_disclosure_answer(self, answer: dict[str, Any], request: dict[str, Any]) -> dict[str, Any]:
        """Verify B compliance's signed package or refusal for ``request``."""

        body = self.trust.verify(answer, institution=self.agreement.responder, role=ROLE_COMPLIANCE)
        if body.get("type") not in (T_PACKAGE, T_REFUSAL):
            raise ReceiptError("not a disclosure answer")
        if body.get("request_digest") != envelope_digest(request):
            raise ReceiptError("answer is for another request")
        if body["type"] == T_PACKAGE and body.get("handling") != HANDLING_MARKER:
            raise ReceiptError("package lacks the handling marker")
        return body

    def opening_for_audit(self, request_id: str) -> dict[str, Any]:
        """What A hands its own supervisor to show what a request was about."""

        record = self.records[request_id]
        return {"request_id": request_id, "case_ref": record.case_ref, "case_salt": record.case_salt,
                "queries": record.queries, "query_salts": record.query_salts,
                "real_lanes": record.real_lanes,
                "authorization_digest": envelope_digest(record.authorization)}


def verify_opening(authorization_body: dict[str, Any], opening: dict[str, Any]) -> bool:
    """Supervisor check: does A's opening match what A committed to?"""

    if commit(opening["case_ref"], opening["case_salt"], C_CASE) != authorization_body["case_commitment"]:
        return False
    commitments = authorization_body["query_commitments"]
    if len(opening["queries"]) != len(commitments) or len(opening["query_salts"]) != len(commitments):
        return False
    return all(commit(q, s, C_QUERY) == c
               for q, s, c in zip(opening["queries"], opening["query_salts"], commitments))


__all__ = ["AccountableQuerier", "QueryRecord", "ReceiptError", "verify_opening"]
