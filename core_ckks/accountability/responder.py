"""Database holder (Party B) matching service: verify, log, compute, receipt.

The service verifies A's signed authorization before any homomorphic work,
writes every decision to the transparency log (digests and codes only),
checks that the ciphertexts it read are the ones A signed for, seals the
per-lane permutations to the compliance unit, and answers with a signed
receipt. It never learns hits and keeps nothing that resolves a match token.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from .agreement import DataSharingAgreement
from .canonical import StreamDigest, sha256_hex
from .escrow import seal, sealed_digest
from .identity import (ROLE_QUERIER, ROLE_RESPONDER, InstitutionKey, SignatureError,
                       TrustStore, envelope_digest)
from twopc.labels import label_digest

from .messages import (AUTH1_FIELDS, AUTH2_FIELDS, C_TICKET, COMPLETION_FIELDS, D_RESPONSE1,
                       D_RESPONSE2, D_ROUND1, D_ROUND2_MATCH, D_ROUND2_SELECT, T_AUTH1, T_AUTH2,
                       T_COMPLETION, T_RECEIPT, VERSION, AuthorizationError, is_nonneg_int)
from .translog import TransparencyLog

ESCROW_AAD_TYPE = "match_escrow_aad"
LABEL_ESCROW_AAD_TYPE = "bucket_escrow_aad"


@dataclass
class RequestEvidence:
    """What B keeps per request. Signed envelopes only, no ciphertexts."""

    authorization: dict[str, Any]
    state: str = "round1"
    round2: dict[str, Any] | None = None
    escrow: dict[str, Any] | None = field(default=None, repr=False)
    escrow_digest: str | None = None
    receipts: list[dict[str, Any]] = field(default_factory=list)
    cosignatures: list[dict[str, Any]] = field(default_factory=list)
    # Three-way output only.
    label_escrow: dict[str, Any] | None = field(default=None, repr=False)
    label_escrow_digest: str | None = None
    ok_digest: str | None = None          # B's own check of A's completion proof
    garbled_digest: str | None = None
    completion: dict[str, Any] | None = None

    @property
    def body(self) -> dict[str, Any]:
        return self.authorization["body"]


def _guard_admitted(entries: list[dict[str, Any]], event: str, principal: str, context_id: str,
                    **expected: Any) -> bool:
    """Exactly one guard admission of ``event`` in ``entries``, matching ``expected``."""

    admitted = [e for e in entries if e.get("event") == event and e.get("decision") == "admitted"]
    if len(admitted) != 1:
        return False
    entry = admitted[0]
    return (entry.get("principal") == principal and entry.get("context_id") == context_id
            and all(entry.get(key) == value for key, value in expected.items()))


class AccountableResponder:
    def __init__(self, key: InstitutionKey, agreement: DataSharingAgreement, trust: TrustStore, *,
                 log: TransparencyLog, guard: Any, escrow_public: bytes, snapshot_id: str,
                 clock: Callable[[], float] = time.time):
        if key.role != ROLE_RESPONDER or key.institution != agreement.responder:
            raise ValueError("responder key does not match the agreement")
        if getattr(guard, "audit", None) is not log:
            raise ValueError("the query guard must write to the same transparency log")
        self.key = key
        self.agreement = agreement
        self.trust = trust
        self.log = log
        self.guard = guard
        self.escrow_public = bytes(escrow_public)
        self.snapshot_id = snapshot_id
        self.clock = clock
        self.evidence: dict[str, RequestEvidence] = {}
        self._seen_requests: set[str] = set()
        self._seen_contexts: set[str] = set()
        self.checkpoints: list[dict[str, Any]] = []
        self.refused: list[dict[str, Any]] = []     # refused envelopes, kept as evidence

    # ----------------------------------------------------------- verification
    def _refuse(self, envelope: Any, event: str, code: str, request_id: Any = None) -> None:
        fields = {"decision": "refused", "reason": code}
        if isinstance(request_id, str):
            fields["request_id"] = request_id
        try:
            fields["envelope_digest"] = envelope_digest(envelope)
            self.refused.append(envelope)
        except (TypeError, ValueError):
            fields["envelope_digest"] = "unencodable"
        self.log.append(event, **fields)
        raise AuthorizationError(code)

    def _verify_common(self, envelope: Any, body_type: str, allowed: frozenset[str], event: str):
        inner = envelope.get("body") if isinstance(envelope, dict) else None
        request_id = inner.get("request_id") if isinstance(inner, dict) else None
        try:
            body = self.trust.verify(envelope, institution=self.agreement.querier,
                                     role=ROLE_QUERIER, body_type=body_type)
        except SignatureError:
            self._refuse(envelope, event, "BAD_SIGNATURE", request_id)
        if set(body) != allowed:
            self._refuse(envelope, event, "MALFORMED", request_id)
        now = int(self.clock())
        checks = [
            (body["version"] == VERSION, "VERSION"),
            (body["agreement"] == self.agreement.digest, "WRONG_AGREEMENT"),
            (body["requester"] == self.agreement.querier, "WRONG_REQUESTER"),
            (body["responder"] == self.agreement.responder, "WRONG_RESPONDER"),
            (is_nonneg_int(body["issued_at"]) and is_nonneg_int(body["expires_at"]), "MALFORMED"),
            (isinstance(body["request_id"], str) and len(body["request_id"]) >= 32, "MALFORMED"),
            (is_nonneg_int(body["known_log_size"]) and body["known_log_size"] <= self.log.size,
             "UNKNOWN_LOG_SIZE"),
        ]
        for ok, code in checks:
            if not ok:
                self._refuse(envelope, event, code, request_id)
        if not body["issued_at"] - 60 <= now <= body["expires_at"] or (
                body["expires_at"] - body["issued_at"] > self.agreement.authorization_ttl_seconds):
            self._refuse(envelope, event, "STALE", request_id)
        return body

    # --------------------------------------------------------------- round 1
    def round1(self, authorization: dict[str, Any], payload: Iterable[bytes],
               compute: Callable[[Iterable[bytes], str], tuple[list[bytes], str]]):
        """Run Round 1 under ``authorization``.

        ``compute(blobs, principal)`` runs the hardened Round 1 (it is handed
        the verified requester as principal and must use this responder's
        guard); it returns ``(response_blobs, ticket_id)``. Returns
        ``(response_blobs, ticket_id, receipt)``.
        """

        body = self._verify_common(authorization, T_AUTH1, AUTH1_FIELDS, "authorization")
        rid = body["request_id"]
        commitments = body["query_commitments"]
        checks = [
            (rid not in self._seen_requests, "REPLAY"),
            (body["legal_basis"] in self.agreement.legal_bases, "LEGAL_BASIS_NOT_PERMITTED"),
            (body["purpose"] in self.agreement.purposes, "PURPOSE_NOT_PERMITTED"),
            (body["lanes"] in self.agreement.batch_sizes, "BATCH_SIZE_NOT_AGREED"),
            (isinstance(commitments, list) and len(commitments) == body["lanes"]
             and all(isinstance(c, str) and len(c) == 64 for c in commitments), "MALFORMED"),
            (isinstance(body["case_commitment"], str) and len(body["case_commitment"]) == 64, "MALFORMED"),
            (body["context_id"] not in self._seen_contexts, "CKKS_KEY_REUSED"),
        ]
        for ok, code in checks:
            if not ok:
                self._refuse(authorization, "authorization", code, rid)
        self._seen_requests.add(rid)
        self._seen_contexts.add(body["context_id"])
        auth_digest = envelope_digest(authorization)
        self.evidence[rid] = RequestEvidence(authorization)
        entries = [self.log.append(
            "authorization", decision="accepted", request_id=rid, requester=body["requester"],
            legal_basis=body["legal_basis"], purpose=body["purpose"], lanes=body["lanes"],
            case_commitment=body["case_commitment"], authorization_digest=auth_digest)]
        mark = self.log.size

        reader = StreamDigest(D_ROUND1)
        response, ticket_id = compute(reader.tee(payload), body["requester"])
        entries += [self._entry(i) for i in range(mark, self.log.size)]   # guard's admission
        if reader.hexdigest() != body["payload_digest"]:
            self.evidence[rid].state = "failed"
            self._refuse(authorization, "response", "PAYLOAD_DIGEST_MISMATCH", rid)
        # The guard charged what the ciphertext layout carried; it must be the
        # lane count A signed and committed to, or uncommitted lanes slip through.
        if not _guard_admitted(entries, "round1", body["requester"], body["context_id"],
                               lanes=body["lanes"]):
            self.evidence[rid].state = "failed"
            self._refuse(authorization, "response", "LANE_COUNT_MISMATCH", rid)

        masks = self.guard.ticket_secret(ticket_id)
        if len(masks) != body["lanes"]:
            self.evidence[rid].state = "failed"
            self._refuse(authorization, "response", "LANE_COUNT_MISMATCH", rid)
        escrow_payload = {"type": "match_escrow", "request_id": rid, "snapshot_id": self.snapshot_id,
                          "lanes": body["lanes"],
                          "perms": [[int(c) for c in mask.perm] for mask in masks]}
        aad = {"type": ESCROW_AAD_TYPE, "request_id": rid, "authorization_digest": auth_digest}
        sealed = seal(self.escrow_public, escrow_payload, aad)
        del escrow_payload, masks
        evidence = self.evidence[rid]
        evidence.escrow, evidence.escrow_digest = sealed, sealed_digest(sealed)
        response = list(response)
        out_digest = StreamDigest(D_RESPONSE1)
        for blob in response:
            out_digest.update(blob)
        entries.append(self.log.append(
            "response", decision="issued", request_id=rid, round=1,
            authorization_digest=auth_digest, response_digest=out_digest.hexdigest(),
            response_count=out_digest.count, escrow_digest=evidence.escrow_digest))
        receipt = self._receipt(rid, 1, auth_digest, out_digest.hexdigest(), entries,
                                body["known_log_size"])
        return response, ticket_id, receipt

    # --------------------------------------------------------------- round 2
    def round2(self, authorization: dict[str, Any], match_payload: Iterable[bytes],
               selector_payload: Iterable[bytes],
               compute: Callable[[Iterable[bytes], Iterable[bytes], str, str], list[bytes]],
               *, ticket_id: str):
        """Run Round 2. ``compute(match, selectors, principal, ticket_id)`` -> blobs."""

        body = self._verify_common(authorization, T_AUTH2, AUTH2_FIELDS, "authorization")
        rid = body["request_id"]
        evidence = self.evidence.get(rid)
        expected = sha256_hex((C_TICKET + "\x00" + ticket_id).encode("ascii")) if isinstance(ticket_id, str) else None
        checks = [
            (evidence is not None and evidence.state == "round1", "NO_OPEN_ROUND1"),
            (body["ticket_commitment"] == expected, "TICKET_MISMATCH"),
            (is_nonneg_int(body["probes"]) and body["probes"] > 0, "MALFORMED"),
        ]
        for ok, code in checks:
            if not ok:
                self._refuse(authorization, "authorization", code, rid)
        evidence.state, evidence.round2 = "round2", authorization
        auth_digest = envelope_digest(authorization)
        entries = [self.log.append("authorization", decision="accepted", request_id=rid, round=2,
                                   requester=body["requester"], probes=body["probes"],
                                   authorization_digest=auth_digest)]
        mark = self.log.size
        match_reader, select_reader = StreamDigest(D_ROUND2_MATCH), StreamDigest(D_ROUND2_SELECT)
        response = list(compute(match_reader.tee(match_payload), select_reader.tee(selector_payload),
                                body["requester"], ticket_id))
        entries += [self._entry(i) for i in range(mark, self.log.size)]
        if (match_reader.hexdigest() != body["match_digest"]
                or select_reader.hexdigest() != body["selector_digest"]):
            evidence.state = "failed"
            self._refuse(authorization, "response", "PAYLOAD_DIGEST_MISMATCH", rid)
        # Probes A signed for (and the desk later trusts) must be what ran.
        if not _guard_admitted(entries, "round2", body["requester"], evidence.body["context_id"],
                               lanes=evidence.body["lanes"], probes=body["probes"]):
            evidence.state = "failed"
            self._refuse(authorization, "response", "PROBE_COUNT_MISMATCH", rid)
        out_digest = StreamDigest(D_RESPONSE2)
        for blob in response:
            out_digest.update(blob)
        entries.append(self.log.append(
            "response", decision="issued", request_id=rid, round=2, authorization_digest=auth_digest,
            response_digest=out_digest.hexdigest(), response_count=out_digest.count))
        # Three-way output: the request completes only once A has run the
        # comparison and proved it (``comparison`` then ``complete``).
        evidence.state = "comparing" if self.agreement.output_mode == "three_way" else "complete"
        receipt = self._receipt(rid, 2, auth_digest, out_digest.hexdigest(), entries,
                                body["known_log_size"])
        return response, receipt

    # ----------------------------------------------------- three-way output
    def comparison(self, request_id: str, *, garbled_digest: str, hit_digests: list[str],
                   gray_digests: list[str], ok_digest: str, thresholds_micro: dict[str, int]) -> None:
        """Commit to the garbled comparison before its tables are sent to A.

        Seals the digests of every lane's '1' output labels to compliance (so
        only compliance can check a bucket token) and logs the commitment, the
        digest of the garbled payload and the thresholds used.
        """

        evidence = self.evidence.get(request_id)
        if self.agreement.output_mode != "three_way":
            raise ValueError("the agreement does not use three-way output")
        if evidence is None or evidence.state != "comparing":
            raise ValueError("no Round 2 waiting for its comparison")
        lanes = evidence.body["lanes"]
        if len(hit_digests) != lanes or len(gray_digests) != lanes:
            raise ValueError("one hit and one gray digest per lane are required")
        if set(thresholds_micro) != {"tau_lo_micro", "tau_hi_micro"} or not (
                0 < thresholds_micro["tau_lo_micro"] <= thresholds_micro["tau_hi_micro"] <= 1_000_000):
            raise ValueError("malformed thresholds")
        round2_digest = envelope_digest(evidence.round2)
        payload = {"type": "bucket_escrow", "request_id": request_id, "hit": list(hit_digests),
                   "gray": list(gray_digests)}
        aad = {"type": LABEL_ESCROW_AAD_TYPE, "request_id": request_id,
               "authorization_digest": round2_digest}
        evidence.label_escrow = seal(self.escrow_public, payload, aad)
        evidence.label_escrow_digest = sealed_digest(evidence.label_escrow)
        evidence.ok_digest, evidence.garbled_digest = ok_digest, garbled_digest
        self.log.append("comparison", decision="issued", request_id=request_id,
                        authorization_digest=round2_digest, garbled_digest=garbled_digest,
                        label_escrow_digest=evidence.label_escrow_digest, **thresholds_micro)
        evidence.state = "awaiting_completion"

    def complete(self, completion: dict[str, Any]) -> dict[str, Any]:
        """Accept A's signed completion. ``ok`` needs the circuit's ok label.

        An ``aborted`` completion (A's inputs failed the circuit's checks) is
        logged as such and blocks every disclosure for the request.
        """

        body = self._verify_common(completion, T_COMPLETION, COMPLETION_FIELDS, "completion")
        rid = body["request_id"]
        evidence = self.evidence.get(rid)
        if evidence is None or evidence.state != "awaiting_completion":
            self._refuse(completion, "completion", "NO_OPEN_COMPARISON", rid)
        outcome, label = body["outcome"], body["ok_label"]
        if outcome == "ok":
            try:
                valid = label_digest("ok", 0, bytes.fromhex(label)) == evidence.ok_digest
            except (TypeError, ValueError):
                valid = False
            if not valid:
                self._refuse(completion, "completion", "BAD_COMPLETION_PROOF", rid)
        elif outcome != "aborted" or label != "":
            self._refuse(completion, "completion", "MALFORMED", rid)
        evidence.completion = completion
        evidence.state = "complete" if outcome == "ok" else "aborted"
        digest_ = envelope_digest(completion)
        entry = self.log.append("completion", decision="accepted", request_id=rid, outcome=outcome,
                                completion_digest=digest_)
        comparison = [e["index"] for e in self.log.entries()
                      if e.get("request_id") == rid and e.get("event") == "comparison"]
        entries = [self._entry(i) for i in comparison + [entry["index"]]]
        return self._receipt(rid, 3, digest_, evidence.garbled_digest, entries, body["known_log_size"])

    # -------------------------------------------------------------- receipts
    def _entry(self, index: int) -> dict[str, Any]:
        return {**self.log.entries()[index], "hash": self.log.leaf(index)}

    def _receipt(self, rid: str, round_: int, auth_digest: str, response_digest: str,
                 entries: list[dict[str, Any]], known_size: int) -> dict[str, Any]:
        checkpoint = self.log.checkpoint()
        self.checkpoints.append(checkpoint)
        size = checkpoint["body"]["size"]
        items = []
        for entry in entries:
            if entry.get("request_id") != rid:
                continue
            clean = {k: v for k, v in entry.items() if k != "hash"}
            items.append({"entry": clean, "hash": entry["hash"],
                          "proof": self.log.inclusion_proof(entry["index"], size)})
        body = {"type": T_RECEIPT, "version": VERSION, "request_id": rid, "round": round_,
                "requester": self.agreement.querier, "authorization_digest": auth_digest,
                "response_digest": response_digest, "entries": items, "checkpoint": checkpoint,
                "consistency": {"from_size": known_size,
                                "proof": self.log.consistency_proof(known_size, size)}}
        receipt = self.key.sign(body)
        self.evidence[rid].receipts.append(receipt)
        return receipt

    def record_cosignature(self, request_id: str, cosignature: dict[str, Any]) -> None:
        body = self.trust.verify(cosignature, institution=self.agreement.querier, role=ROLE_QUERIER,
                                 body_type="checkpoint_cosignature")
        if body["log_id"] != self.log.log_id or self.log.root(body["size"]) != body["root"]:
            raise ValueError("cosignature does not match this log")
        self.evidence[request_id].cosignatures.append(cosignature)
