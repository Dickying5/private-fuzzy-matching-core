"""B's compliance unit: resolve a match token only on a formal disclosure request.

The desk is the only holder of the escrow private key. It accepts a request
only when it is signed by the querier, case-bound through the opening of the
case commitment, made under a permitted instrument, about the subject A
committed to before querying, and when the plaintext re-check confirms that
the slot really was a hit for that subject. Every decision is logged (digest
only) and answered with a signed package or a signed refusal.

Nothing in a request is a decrypted CKKS value: the schema is strict and the
canonical encoder refuses floats.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Protocol

from .agreement import DataSharingAgreement
from .canonical import commit
from .escrow import EscrowError, EscrowKey, sealed_digest
from .identity import (ROLE_COMPLIANCE, ROLE_QUERIER, InstitutionKey, SignatureError,
                       TrustStore, envelope_digest)
from twopc.labels import label_digest

from .messages import (C_CASE, C_QUERY, DISCLOSURE_FIELDS, HANDLING_MARKER, T_DISCLOSURE,
                       T_PACKAGE, T_REFUSAL, VERSION, BucketToken, MatchToken, is_nonneg_int,
                       token_from_dict)
from .responder import ESCROW_AAD_TYPE, LABEL_ESCROW_AAD_TYPE, RequestEvidence
from .translog import TransparencyLog


class HitVerifier(Protocol):
    """Plaintext access to B's own database snapshot, used only by compliance."""

    def record_at(self, snapshot_id: str, cluster: int, column: int) -> str | None:
        """Record key in ``cluster`` at ``column``; ``None`` for padding."""

    def recheck(self, snapshot_id: str, query: dict[str, Any], cluster: int, record_key: str,
                probes: int, margin: float) -> bool:
        """True iff ``cluster`` is in the plaintext top-``probes`` for ``query`` and the
        record's plaintext score is at least ``tau - margin``."""

    def fields(self, snapshot_id: str, record_key: str) -> dict[str, str]:
        """Disclosable fields of the record, as strings."""

    def rescore(self, snapshot_id: str, query: dict[str, Any], probes: int, threshold: float,
                margin: float, limit: int) -> list[str]:
        """Three-way output: record keys in the plaintext top-``probes`` clusters
        for ``query`` that score at least ``threshold - margin``, best first,
        at most ``limit``."""


class DisclosureDesk:
    def __init__(self, key: InstitutionKey, escrow_key: EscrowKey, agreement: DataSharingAgreement,
                 trust: TrustStore, *, log: TransparencyLog, evidence: dict[str, RequestEvidence],
                 verifier: HitVerifier, clock: Callable[[], float] = time.time):
        if key.role != ROLE_COMPLIANCE or key.institution != agreement.responder:
            raise ValueError("compliance key does not match the agreement")
        self.key = key
        self.escrow_key = escrow_key
        self.agreement = agreement
        self.trust = trust
        self.log = log
        self.evidence = evidence
        self.verifier = verifier
        self.clock = clock
        self.disclosed: set[tuple] = set()
        self.seen_ids: set[str] = set()
        self.decisions: list[tuple[dict[str, Any], dict[str, Any]]] = []   # (request, answer)

    # ------------------------------------------------------------------ api
    def decide(self, request: Any) -> dict[str, Any]:
        try:
            body, fields, token = self._check(request)
        except _Refuse as refusal:
            return self._answer(request, refusal.code, None)
        return self._answer(request, None, (body, fields, token))

    # ------------------------------------------------------------- internals
    def _check(self, request: Any):
        try:
            body = self.trust.verify(request, institution=self.agreement.querier, role=ROLE_QUERIER,
                                     body_type=T_DISCLOSURE)
        except SignatureError:
            raise _Refuse("BAD_SIGNATURE")
        if set(body) != DISCLOSURE_FIELDS:
            raise _Refuse("MALFORMED")
        now = int(self.clock())
        try:
            token = token_from_dict(body["token"])
            case, query, instrument = body["case_opening"], body["query_opening"], body["instrument"]
            if set(case) != {"case_ref", "salt"} or set(query) != {"salt", "query"}:
                raise ValueError
            if set(instrument) != {"kind", "reference"} or not instrument["reference"]:
                raise ValueError
            if not isinstance(body["requested_fields"], list) or not body["requested_fields"]:
                raise ValueError
            if not isinstance(query["query"], dict):
                raise ValueError
        except (ValueError, TypeError, KeyError):
            raise _Refuse("MALFORMED")
        simple = [
            (body["version"] == VERSION, "VERSION"),
            (body["agreement"] == self.agreement.digest, "WRONG_AGREEMENT"),
            (body["requester"] == self.agreement.querier, "WRONG_REQUESTER"),
            (body["responder"] == self.agreement.responder, "WRONG_RESPONDER"),
            (is_nonneg_int(body["issued_at"]) and is_nonneg_int(body["expires_at"]), "MALFORMED"),
            (isinstance(body["disclosure_id"], str) and body["disclosure_id"] not in self.seen_ids, "REPLAY"),
        ]
        for ok, code in simple:
            if not ok:
                raise _Refuse(code)
        if not body["issued_at"] - 60 <= now <= body["expires_at"]:
            raise _Refuse("STALE")
        self.seen_ids.add(body["disclosure_id"])
        if instrument["kind"] not in self.agreement.disclosure_instruments:
            raise _Refuse("INSTRUMENT_NOT_PERMITTED")
        if not set(body["requested_fields"]) <= set(self.agreement.disclosable_fields):
            raise _Refuse("FIELDS_NOT_PERMITTED")

        evidence = self.evidence.get(token.request_id)
        if evidence is None:
            raise _Refuse("UNKNOWN_REQUEST")
        auth = evidence.body
        if auth["requester"] != body["requester"]:
            raise _Refuse("WRONG_REQUESTER")
        if now > auth["issued_at"] + self.agreement.retention_seconds:
            raise _Refuse("RETENTION_EXPIRED")
        three_way = self.agreement.output_mode == "three_way"
        if three_way != isinstance(token, BucketToken):
            raise _Refuse("WRONG_TOKEN_TYPE")
        if evidence.state != "complete" or evidence.round2 is None or evidence.escrow is None:
            raise _Refuse("QUERY_NOT_COMPLETED")
        try:
            case_ok = commit(case["case_ref"], case["salt"], C_CASE) == auth["case_commitment"]
        except (TypeError, ValueError):
            case_ok = False
        if not case_ok:
            raise _Refuse("CASE_OPENING_MISMATCH")
        if not token.lane < auth["lanes"]:
            raise _Refuse("BAD_TOKEN")
        try:
            query_ok = commit(query["query"], query["salt"], C_QUERY) == auth["query_commitments"][token.lane]
        except (TypeError, ValueError):
            query_ok = False
        if not query_ok:
            raise _Refuse("QUERY_OPENING_MISMATCH")
        probes = evidence.round2["body"]["probes"]
        if three_way:
            return self._check_bucket(body, token, query["query"], evidence, probes)
        if not token.probe < probes:
            raise _Refuse("BAD_TOKEN")
        key = (token.request_id, token.lane, token.probe, token.column)
        if key in self.disclosed:
            raise _Refuse("ALREADY_DISCLOSED")

        # The escrow must be the one B committed to in the log at Round 1.
        logged = [e.get("escrow_digest") for e in self.log.entries()
                  if e.get("request_id") == token.request_id and e.get("event") == "response"
                  and e.get("round") == 1]
        if logged != [sealed_digest(evidence.escrow)] or evidence.escrow_digest != logged[0]:
            raise _Refuse("ESCROW_NOT_COMMITTED")
        aad = {"type": ESCROW_AAD_TYPE, "request_id": token.request_id,
               "authorization_digest": envelope_digest(evidence.authorization)}
        try:
            escrow = self.escrow_key.open(evidence.escrow, aad)
        except EscrowError:
            raise _Refuse("ESCROW_NOT_COMMITTED")
        perm = escrow["perms"][token.lane]
        if not token.position < len(perm):
            raise _Refuse("BAD_TOKEN")
        cluster = int(perm[token.position])
        snapshot = escrow["snapshot_id"]
        record_key = self.verifier.record_at(snapshot, cluster, token.column)
        if record_key is None:
            raise _Refuse("NOT_A_RECORD")
        if not self.verifier.recheck(snapshot, query["query"], cluster, record_key, probes,
                                     self.agreement.recheck_margin):
            raise _Refuse("NOT_A_MATCH")
        record = self.verifier.fields(snapshot, record_key)
        fields = {name: str(record[name]) for name in body["requested_fields"] if name in record}
        self.disclosed.add(key)
        return body, fields, token

    def _check_bucket(self, body, token: BucketToken, query: dict[str, Any],
                      evidence: RequestEvidence, probes: int):
        key = (token.request_id, token.lane, "bucket")
        if key in self.disclosed:
            raise _Refuse("ALREADY_DISCLOSED")
        if evidence.completion is None or evidence.label_escrow is None:
            raise _Refuse("QUERY_NOT_COMPLETED")
        # Label escrow and thresholds as B logged them before A saw the tables.
        logged = [e for e in self.log.entries()
                  if e.get("request_id") == token.request_id and e.get("event") == "comparison"]
        if (len(logged) != 1 or logged[0].get("label_escrow_digest") != sealed_digest(evidence.label_escrow)
                or evidence.label_escrow_digest != logged[0]["label_escrow_digest"]):
            raise _Refuse("ESCROW_NOT_COMMITTED")
        aad = {"type": LABEL_ESCROW_AAD_TYPE, "request_id": token.request_id,
               "authorization_digest": envelope_digest(evidence.round2)}
        try:
            labels = self.escrow_key.open(evidence.label_escrow, aad)
            escrow = self.escrow_key.open(evidence.escrow, {
                "type": ESCROW_AAD_TYPE, "request_id": token.request_id,
                "authorization_digest": envelope_digest(evidence.authorization)})
        except EscrowError:
            raise _Refuse("ESCROW_NOT_COMMITTED")
        expected = labels[token.bucket][token.lane]
        if label_digest(token.bucket, token.lane, bytes.fromhex(token.proof)) != expected:
            raise _Refuse("BAD_PROOF")
        micro = logged[0]["tau_hi_micro" if token.bucket == "hit" else "tau_lo_micro"]
        keys = self.verifier.rescore(escrow["snapshot_id"], query, probes, micro / 1e6,
                                     self.agreement.recheck_margin,
                                     self.agreement.max_records_per_disclosure)
        if not keys:
            raise _Refuse("NOT_A_MATCH")
        records = []
        for record_key in keys:
            record = self.verifier.fields(escrow["snapshot_id"], record_key)
            records.append({name: str(record[name]) for name in body["requested_fields"]
                            if name in record})
        self.disclosed.add(key)
        return body, {"records": records, "bucket": token.bucket}, token

    def _answer(self, request: Any, refusal: str | None, accepted) -> dict[str, Any]:
        try:
            request_digest = envelope_digest(request)
        except (TypeError, ValueError):
            request_digest = "unencodable"
        body_in = request.get("body", {}) if isinstance(request, dict) else {}
        disclosure_id = body_in.get("disclosure_id") if isinstance(body_in, dict) else None
        token = body_in.get("token") if isinstance(body_in, dict) else None
        rid = token.get("request_id") if isinstance(token, dict) else None
        log_fields = {"decision": "refused" if refusal else "disclosed",
                      "disclosure_digest": request_digest}
        if refusal:
            log_fields["reason"] = refusal
        if isinstance(rid, str):
            log_fields["request_id"] = rid
        entry = self.log.append("disclosure", **log_fields)
        common = {"version": VERSION, "disclosure_id": disclosure_id if isinstance(disclosure_id, str) else "",
                  "request_digest": request_digest, "requester": self.agreement.querier,
                  "responder": self.agreement.responder, "log_index": entry["index"],
                  "ts": int(self.clock())}
        if refusal:
            answer = self.key.sign({"type": T_REFUSAL, **common, "reason": refusal})
        else:
            body, fields, token = accepted
            if isinstance(token, BucketToken):
                content = {"bucket": fields["bucket"], "records": fields["records"]}
            else:
                content = {"fields": fields}
            answer = self.key.sign({"type": T_PACKAGE, **common, "token": token.to_dict(),
                                    "instrument": body["instrument"], **content,
                                    "handling": HANDLING_MARKER})
        self.decisions.append((request, answer))
        return answer


class _Refuse(Exception):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code
