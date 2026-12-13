"""Accountable hardened batch over real CKKS: decisions, tokens, disclosure, audit.

Synthetic records only. Needs TenSEAL.
"""
import random

import numpy as np
import pytest

pytest.importorskip("tenseal")

from accountability import (AccountableQuerier, AccountableResponder, DataSharingAgreement,
                            DisclosureDesk, EscrowKey, InstitutionKey, MatchToken, TransparencyLog,
                            TrustStore, audit_log)
from hardening import BudgetPolicy, QueryGuard
from multi_attribute import protocol as serial
from multi_attribute.accountable import (ArtifactHitVerifier, run_accountable_batch,
                                         snapshot_id_of)
from multi_attribute.encoder import encode_record_vectors
from multi_attribute.model import MatchRecord

FIRST = ["john", "mary", "ahmed", "li", "olga", "pedro", "yuki", "fatima", "ivan", "sara"]
LAST = ["smith", "garcia", "khan", "wang", "petrova", "silva", "tanaka", "ali", "ivanov", "jones"]
A, B = "bank-a.example", "bank-b.example"


@pytest.fixture(scope="module")
def db():
    rng = random.Random(11)
    records = [MatchRecord(f"{rng.choice(FIRST)} {rng.choice(LAST)} {i}",
                           f"19{rng.randint(50, 99)}-0{rng.randint(1, 9)}-1{rng.randint(0, 9)}",
                           record_id=f"B-{i:04d}")
               for i in range(40)]
    return records, serial.prepare_party_b_multi_offline(records, k_mode=4)


def make_world(records, artifacts):
    agreement = DataSharingAgreement("dsa-test", A, B, batch_sizes=(8,))
    keys = {role: InstitutionKey.generate(inst, role)
            for inst, role in ((A, "querier"), (B, "responder"), (B, "compliance"))}
    trust = TrustStore()
    for key in keys.values():
        trust.pin_key(key)
    escrow = EscrowKey.generate()
    log = TransparencyLog(keys["responder"])
    guard = QueryGuard(BudgetPolicy(max_queries_per_window=1000, max_lanes_per_request=64,
                                    max_probes=4), audit=log)
    verifier = ArtifactHitVerifier(artifacts, records)
    responder = AccountableResponder(keys["responder"], agreement, trust, log=log, guard=guard,
                                     escrow_public=escrow.public_raw(),
                                     snapshot_id=snapshot_id_of(artifacts))
    querier = AccountableQuerier(keys["querier"], agreement, trust, log_id=log.log_id)
    desk = DisclosureDesk(keys["compliance"], escrow, agreement, trust, log=log,
                          evidence=responder.evidence, verifier=verifier)
    return dict(agreement=agreement, trust=trust, log=log, responder=responder, querier=querier,
                desk=desk, keys=keys)


def plaintext_catch(artifacts, query, probes, tau):
    cluster, match = encode_record_vectors([query], artifacts.schema)
    std = (cluster[0] - artifacts.scaler_mean) / artifacts.scaler_scale
    top = np.argsort(artifacts.centroids @ std)[::-1][:probes]
    return bool((artifacts.cluster_matrix[top] @ match[0] > tau).any())


def test_accountable_batch_decisions_tokens_and_disclosure(db):
    records, artifacts = db
    w = make_world(records, artifacts)
    tau = artifacts.schema.similarity_threshold
    queries = [records[3], MatchRecord(records[8].name + "x", records[8].dob),
               MatchRecord("nobody at all", "1900-01-01"), records[21], MatchRecord(records[30].name)]
    result = run_accountable_batch(queries, artifacts=artifacts, querier=w["querier"],
                                   responder=w["responder"], case_ref="CASE-T-1",
                                   legal_basis="AML_CDD", purpose="INVESTIGATION", probes=3)
    assert len(result.runs) == len(queries)                       # dummy lanes dropped
    assert len(result.record.queries) == 8                        # padded to agreed size
    for query, run, tokens in zip(queries, result.runs, result.tokens):
        assert run.catch == plaintext_catch(artifacts, query, 3, tau)
        assert bool(tokens) == run.catch
    assert result.runs[0].catch and not result.runs[2].catch

    # Exact query -> its own record comes back through compliance, with the marker.
    token = result.tokens[0][0]
    request = w["querier"].disclosure_request(token, instrument_kind="FIU_REQUEST",
                                              instrument_ref="FIU/T/1",
                                              requested_fields=["record_id", "name"])
    answer = w["querier"].check_disclosure_answer(w["desk"].decide(request), request)
    assert answer["type"] == "disclosure_package", answer
    assert answer["fields"]["record_id"].startswith("B-")

    # A slot that was not a hit for that subject is refused, even though A knows its indices.
    fishing = MatchToken(token.request_id, 2, 0, result.runs[2].probed_positions[0], 0)
    request = w["querier"].disclosure_request(fishing, instrument_kind="FIU_REQUEST",
                                              instrument_ref="FIU/T/2", requested_fields=["name"])
    refusal = w["querier"].check_disclosure_answer(w["desk"].decide(request), request)
    assert refusal["type"] == "disclosure_refusal" and refusal["reason"] in ("NOT_A_MATCH", "NOT_A_RECORD")

    report = audit_log(entries=w["log"].entries(), checkpoints=w["responder"].checkpoints,
                       cosignatures=w["querier"].cosignatures, evidence=w["responder"].evidence,
                       trust=w["trust"], agreement=w["agreement"], log_id=w["log"].log_id,
                       receipts=result.receipts, disclosures=w["desk"].decisions)
    assert report.ok, report.problems
    log_text = repr(w["log"].entries())
    assert not any(r.name in log_text for r in records)


def test_every_batch_uses_a_fresh_ckks_key(db):
    records, artifacts = db
    w = make_world(records, artifacts)
    ids = set()
    for case in ("CASE-T-2", "CASE-T-3"):
        result = run_accountable_batch([records[1]], artifacts=artifacts, querier=w["querier"],
                                       responder=w["responder"], case_ref=case,
                                       legal_basis="SANCTIONS_SCREENING", purpose="PERIODIC_REVIEW",
                                       probes=2)
        ids.add(result.record.authorization["body"]["context_id"])
    assert len(ids) == 2
