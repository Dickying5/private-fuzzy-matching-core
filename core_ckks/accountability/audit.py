"""Third-party audit of B's log, evidence and cosignatures.

A supervisor, an auditor or a court gets from B: the log entries, B's signed
checkpoints, the evidence store (A's signed envelopes, sealed escrow records,
cosignatures) and the disclosure decisions; and from A: its receipts. It
needs no secret of either party. Query content and case references are not
needed either; checking them is a separate step with A's openings
(``querier.verify_opening``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from .agreement import DataSharingAgreement
from .identity import (ROLE_COMPLIANCE, ROLE_QUERIER, ROLE_RESPONDER, ROLE_WITNESS,
                       SignatureError, TrustStore, envelope_digest)
from .messages import T_AUTH1, T_AUTH2, T_COMPLETION
from .responder import RequestEvidence
from .translog import checkpoint_digest, leaf_hash, merkle_root


@dataclass
class AuditReport:
    problems: list[str] = field(default_factory=list)
    stats: dict[str, int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.problems


def audit_log(*, entries: list[dict[str, Any]], checkpoints: Iterable[dict[str, Any]],
              cosignatures: Iterable[dict[str, Any]], evidence: dict[str, RequestEvidence],
              trust: TrustStore, agreement: DataSharingAgreement, log_id: str,
              receipts: Iterable[dict[str, Any]] = (),
              disclosures: Iterable[tuple[dict[str, Any], dict[str, Any]]] = ()) -> AuditReport:
    report = AuditReport()
    problems = report.problems

    # 1. Entries are well formed and contiguous; recompute every leaf.
    leaves = []
    for number, entry in enumerate(entries):
        if entry.get("index") != number or entry.get("log_id") != log_id:
            problems.append(f"entry {number}: out of order or wrong log")
        leaves.append(leaf_hash(entry))

    # 2. Every B-signed checkpoint matches the recomputed tree at its size.
    roots: dict[int, str] = {}
    for cp in checkpoints:
        try:
            body = trust.verify(cp, institution=agreement.responder, role=ROLE_RESPONDER,
                                body_type="log_checkpoint")
        except SignatureError as exc:
            problems.append(f"checkpoint signature: {exc}")
            continue
        size = body["size"]
        if body["log_id"] != log_id or size > len(leaves):
            problems.append(f"checkpoint at size {size} refers to entries not produced")
            continue
        if merkle_root(leaves[:size]) != body["root"]:
            problems.append(f"checkpoint at size {size} does not match the entries (log rewritten)")
        roots[size] = body["root"]

    # 3. Cosignatures (querier or witness) agree with the produced log.
    cosigned = 0
    for cosig in cosignatures:
        signer = cosig.get("signer", {}) if isinstance(cosig, dict) else {}
        try:
            body = trust.verify(cosig, role=signer.get("role") if signer.get("role") in
                                (ROLE_QUERIER, ROLE_WITNESS) else "-",
                                body_type="checkpoint_cosignature")
        except SignatureError as exc:
            problems.append(f"cosignature: {exc}")
            continue
        size = body["size"]
        if size > len(leaves) or merkle_root(leaves[:size]) != body["root"]:
            problems.append(f"{signer.get('institution')} cosigned a size-{size} root that the log "
                            "no longer has (equivocation or rewrite)")
        cosigned += 1

    # 4. Every accepted authorization is backed by A's signed envelope.
    accepted = [e for e in entries if e.get("event") == "authorization" and e.get("decision") == "accepted"]
    for entry in accepted:
        ev = evidence.get(entry.get("request_id"))
        envelope = None
        if ev is not None:
            envelope = ev.round2 if entry.get("round") == 2 else ev.authorization
        if envelope is None or envelope_digest(envelope) != entry.get("authorization_digest"):
            problems.append(f"entry {entry['index']}: no signed authorization behind it")
            continue
        try:
            body = trust.verify(envelope, institution=agreement.querier, role=ROLE_QUERIER,
                                body_type=T_AUTH2 if entry.get("round") == 2 else T_AUTH1)
        except SignatureError as exc:
            problems.append(f"entry {entry['index']}: authorization signature: {exc}")
            continue
        if entry.get("round") != 2 and (body["legal_basis"] not in agreement.legal_bases
                                        or body["purpose"] not in agreement.purposes):
            problems.append(f"entry {entry['index']}: legal basis or purpose outside the agreement")

    # 4b. Three-way output: each accepted completion is A's signed statement,
    # and the outcome logged is the one A signed. Comparisons with no
    # completion are counted: A ran the circuit and never reported back.
    completions = [e for e in entries if e.get("event") == "completion" and e.get("decision") == "accepted"]
    for entry in completions:
        ev = evidence.get(entry.get("request_id"))
        envelope = ev.completion if ev is not None else None
        if envelope is None or envelope_digest(envelope) != entry.get("completion_digest"):
            problems.append(f"entry {entry['index']}: no signed completion behind it")
            continue
        try:
            body = trust.verify(envelope, institution=agreement.querier, role=ROLE_QUERIER,
                                body_type=T_COMPLETION)
        except SignatureError as exc:
            problems.append(f"entry {entry['index']}: completion signature: {exc}")
            continue
        if body["outcome"] != entry.get("outcome"):
            problems.append(f"entry {entry['index']}: logged outcome differs from the signed one")
    compared = {e.get("request_id") for e in entries if e.get("event") == "comparison"}
    completed = {e.get("request_id") for e in completions}

    # 5. Receipts A holds are in the log as B signed them.
    for receipt in receipts:
        try:
            body = trust.verify(receipt, institution=agreement.responder, role=ROLE_RESPONDER,
                                body_type="query_receipt")
        except SignatureError as exc:
            problems.append(f"receipt signature: {exc}")
            continue
        for item in body["entries"]:
            index = item["entry"]["index"]
            if index >= len(leaves) or leaves[index] != item["hash"]:
                problems.append(f"receipt for {body['request_id']}: entry {index} missing or changed "
                                "(B dropped or edited an entry it had signed for)")
        cp = body["checkpoint"]["body"]
        if cp["size"] > len(leaves) or merkle_root(leaves[:cp["size"]]) != cp["root"]:
            problems.append(f"receipt for {body['request_id']}: its checkpoint is not in this log")

    # 6. Disclosure decisions are logged and signed by compliance.
    logged = {e.get("disclosure_digest"): e for e in entries if e.get("event") == "disclosure"}
    for request, answer in disclosures:
        digest = envelope_digest(request)
        entry = logged.get(digest)
        try:
            body = trust.verify(answer, institution=agreement.responder, role=ROLE_COMPLIANCE)
        except SignatureError as exc:
            problems.append(f"disclosure answer signature: {exc}")
            continue
        if entry is None or body.get("log_index") != entry["index"] or body.get("request_digest") != digest:
            problems.append("disclosure decision not logged as answered")

    report.stats = {"entries": len(entries), "checkpoints": len(roots), "cosignatures": cosigned,
                    "authorizations": len(accepted),
                    "disclosures": sum(1 for e in entries if e.get("event") == "disclosure"),
                    "refusals": sum(1 for e in entries if e.get("decision") == "refused"),
                    "comparisons": len(compared),
                    "aborted_comparisons": sum(1 for e in completions if e.get("outcome") == "aborted"),
                    "open_comparisons": len(compared - completed)}
    return report


__all__ = ["AuditReport", "audit_log", "checkpoint_digest"]
