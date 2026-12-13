"""Accountability chain: signed, case-bound queries, receipts, verifiable log."""
import copy
import os

import pytest

from accountability import (AuthorizationError, EquivocationError, InstitutionKey, ReceiptError,
                            TransparencyLog, audit_log, envelope_digest, stream_digest,
                            verify_consistency, verify_inclusion, verify_opening)
from accountability.canonical import canonical_bytes
from accountability.messages import D_ROUND1, D_ROUND2_MATCH, D_ROUND2_SELECT
from accountability.translog import Cosigner
from hardening import GuardError

from acct_fakes import A, World, _resp


def _audit(w, **extra):
    return audit_log(entries=w.log.entries(), checkpoints=w.responder.checkpoints,
                     cosignatures=w.querier.cosignatures, evidence=w.responder.evidence,
                     trust=w.trust, agreement=w.agreement, log_id=w.log.log_id, **extra)


def _auth(w, *, lanes=4, context_id=None, payload=(b"x", b"y"), **overrides):
    queries = [{"name": f"subject {i}"} for i in range(lanes)]
    args = dict(case_ref="CASE-1", legal_basis="SANCTIONS_SCREENING", purpose="CUSTOMER_ONBOARDING",
                queries=queries, context_id=context_id or os.urandom(32).hex(),
                payload_digest=stream_digest(payload, D_ROUND1))
    args.update(overrides)
    return w.querier.authorize_round1(**args)


def test_honest_exchange_is_verifiable_end_to_end():
    w = World()
    record, _ = w.run_batch(["john smith", "mary garcia", "nobody"])
    assert record.real_lanes == 3 and len(record.queries) == 4          # padded to agreed size
    assert len(record.receipts) == 2 and len(w.querier.cosignatures) == 2
    report = _audit(w, receipts=record.receipts)
    assert report.ok, report.problems
    assert report.stats["authorizations"] == 2
    # The guard's own budget entries are in the same log.
    assert {"round1", "round2", "authorization", "response"} <= {e["event"] for e in w.log.entries()}


def test_logs_hold_no_query_content_or_case_reference():
    w = World()
    record, _ = w.run_batch(["john smith"], case_ref="CASE-SECRET-77 customer: J. Smith")
    text = b"".join(canonical_bytes(e) for e in w.log.entries()).decode()
    receipts = b"".join(canonical_bytes(r) for r in record.receipts).decode()
    for secret in ("john smith", "CASE-SECRET-77", "J. Smith"):
        assert secret not in text and secret not in receipts
    # The supervisor can still tie the request to its case with A's opening.
    assert verify_opening(record.authorization["body"], w.querier.opening_for_audit(record.request_id))
    forged = dict(w.querier.opening_for_audit(record.request_id), case_ref="CASE-OTHER")
    assert not verify_opening(record.authorization["body"], forged)


def test_unpinned_signer_is_refused_and_logged():
    w = World()
    record = _auth(w)
    rogue = InstitutionKey.generate(A, "querier")                     # not pinned
    forged = rogue.sign(record.authorization["body"])
    with pytest.raises(AuthorizationError) as err:
        w.responder.round1(forged, iter([b"x", b"y"]), w.fake_round1(4, "c"))
    assert err.value.code == "BAD_SIGNATURE"
    last = w.log.entries()[-1]
    assert last["decision"] == "refused" and last["reason"] == "BAD_SIGNATURE"
    assert w.guard.remaining(A) == 1000                                # nothing charged


@pytest.mark.parametrize("change,code", [
    (dict(legal_basis="MARKETING"), "LEGAL_BASIS_NOT_PERMITTED"),
    (dict(purpose="CURIOSITY"), "PURPOSE_NOT_PERMITTED"),
    (dict(lanes=5), "BATCH_SIZE_NOT_AGREED"),
    (dict(agreement="0" * 64), "WRONG_AGREEMENT"),
    (dict(responder="bank-c.example"), "WRONG_RESPONDER"),
])
def test_out_of_agreement_requests_are_refused(change, code):
    w = World()
    record = _auth(w)
    body = dict(record.authorization["body"], **change)    # A signs something outside the agreement
    with pytest.raises(AuthorizationError) as err:
        w.responder.round1(w.a_key.sign(body), iter([b"x", b"y"]), w.fake_round1(4, "c"))
    assert err.value.code == code
    assert w.log.entries()[-1]["reason"] == code


def test_querier_side_refuses_to_sign_outside_agreement():
    w = World()
    with pytest.raises(ValueError):
        _auth(w, legal_basis="MARKETING")
    with pytest.raises(ValueError):
        _auth(w, lanes=5)


def test_replay_stale_and_key_reuse_are_refused():
    w = World()
    record, _ = w.run_batch(["john smith"])
    with pytest.raises(AuthorizationError) as err:
        w.responder.round1(record.authorization, iter([b"ct-feature-0", b"ct-feature-1"]),
                           w.fake_round1(4, "c"))
    assert err.value.code in ("REPLAY", "CKKS_KEY_REUSED")
    # Same CKKS key (context id) for a fresh request: refused, A must rotate keys per batch.
    context = record.authorization["body"]["context_id"]
    with pytest.raises(AuthorizationError) as err:
        w.responder.round1(_auth(w, context_id=context).authorization, iter([b"x", b"y"]),
                           w.fake_round1(4, context))
    assert err.value.code == "CKKS_KEY_REUSED"
    late = _auth(w)
    w.clock.now += w.agreement.authorization_ttl_seconds + 1
    with pytest.raises(AuthorizationError) as err:
        w.responder.round1(late.authorization, iter([b"x", b"y"]), w.fake_round1(4, "c"))
    assert err.value.code == "STALE"


def test_payload_swap_withholds_the_response():
    w = World()
    record = _auth(w, payload=(b"x", b"y"))
    context = record.authorization["body"]["context_id"]
    with pytest.raises(AuthorizationError) as err:
        w.responder.round1(record.authorization, iter([b"x", b"EVIL"]), w.fake_round1(4, context))
    assert err.value.code == "PAYLOAD_DIGEST_MISMATCH"
    assert w.responder.evidence[record.request_id].escrow is None


def test_budget_refusal_lands_in_the_same_verifiable_log():
    w = World(budget=4)
    w.run_batch(["john smith"])                    # 4 lanes: budget used up
    record = _auth(w)
    context = record.authorization["body"]["context_id"]
    with pytest.raises(GuardError):
        w.responder.round1(record.authorization, iter([b"x", b"y"]), w.fake_round1(4, context))
    refused = [e for e in w.log.entries() if e["event"] == "round1" and e["decision"] == "refused"]
    assert refused and refused[0]["reason"] == "window query budget exhausted"
    assert _audit(w).ok


def test_querier_detects_altered_response_bytes():
    w = World()
    record = _auth(w, payload=(b"x", b"y"))
    context = record.authorization["body"]["context_id"]
    response, _, receipt = w.responder.round1(record.authorization, iter([b"x", b"y"]),
                                              w.fake_round1(4, context))
    tampered = [b"\x00" + response[0]] + response[1:]       # e.g. altered in transit
    with pytest.raises(ReceiptError):
        w.querier.accept_receipt(receipt, round_=1, response_digest=_resp(tampered, 1))
    w.querier.accept_receipt(receipt, round_=1, response_digest=_resp(response, 1))


def test_rewritten_log_is_caught_by_audit_and_by_receipts():
    w = World()
    record, _ = w.run_batch(["john smith"])
    w.run_batch(["mary garcia"])
    entries = w.log.entries()
    idx = next(e["index"] for e in entries if e.get("request_id") == record.request_id
               and e["event"] == "authorization")
    entries[idx] = dict(entries[idx], legal_basis="FRAUD_PREVENTION")   # B edits history
    report = audit_log(entries=entries, checkpoints=w.responder.checkpoints,
                       cosignatures=w.querier.cosignatures, evidence=w.responder.evidence,
                       trust=w.trust, agreement=w.agreement, log_id=w.log.log_id,
                       receipts=record.receipts)
    joined = " ".join(report.problems)
    assert not report.ok
    assert "does not match the entries" in joined          # B's own signed checkpoint
    assert "cosigned" in joined                             # A's cosignature
    assert "missing or changed" in joined                   # A's receipt


def test_forked_log_is_equivocation_with_evidence():
    w = World()
    w.run_batch(["john smith"])
    cosigner = Cosigner(w.w_key, w.trust, responder=w.agreement.responder, log_id=w.log.log_id)
    cosigner.accept(w.log.checkpoint(), [])
    # B builds a second log with the same id and key, dropping history.
    fork = TransparencyLog(w.b_key, log_id=w.log.log_id, clock=w.clock)
    for entry in w.log.entries()[:-3]:
        fork.append(entry["event"], **{k: v for k, v in entry.items()
                                       if k not in ("log_id", "index", "ts", "event")})
    for _ in range(6):
        fork.append("authorization", decision="accepted", request_id="f" * 32)
    with pytest.raises(EquivocationError) as err:
        cosigner.accept(fork.checkpoint(), fork.consistency_proof(cosigner.last_size))
    assert {"earlier", "later"} <= set(err.value.evidence)


def test_merkle_proofs_small_sizes():
    w = World()
    roots = [w.log.root()]
    for i in range(33):
        w.log.append("probe", n=i)
        roots.append(w.log.root())
    for n in range(1, 34):
        for m in range(n):
            assert verify_inclusion(m, n, w.log.leaf(m), w.log.inclusion_proof(m, n), roots[n])
            assert not verify_inclusion(m, n, w.log.leaf((m + 1) % n) if n > 1 else "00" * 32,
                                        w.log.inclusion_proof(m, n), roots[n])
        for m in range(n + 1):
            assert verify_consistency(m, n, roots[m], roots[n], w.log.consistency_proof(m, n))


def test_signed_messages_cannot_carry_decrypted_values():
    w = World()
    body = copy.deepcopy(_auth(w).authorization["body"])
    body["score"] = 0.93
    with pytest.raises(TypeError):
        w.a_key.sign(body)
    with pytest.raises(TypeError):
        w.log.append("note", value=1e-4)


def test_envelope_digest_changes_with_any_field():
    w = World()
    env = _auth(w).authorization
    other = copy.deepcopy(env)
    other["body"]["lanes"] = 8
    assert envelope_digest(env) != envelope_digest(other)


def test_lane_count_must_match_what_was_signed():
    # A signs for 4 lanes but the ciphertext layout carries 8: B must not
    # answer, or 4 uncommitted lanes would escape the case binding.
    w = World()
    record = _auth(w, lanes=4)
    context = record.authorization["body"]["context_id"]
    with pytest.raises(AuthorizationError) as err:
        w.responder.round1(record.authorization, iter([b"x", b"y"]), w.fake_round1(8, context))
    assert err.value.code == "LANE_COUNT_MISMATCH"
    assert w.responder.evidence[record.request_id].escrow is None


def test_probe_count_must_match_what_was_signed():
    w = World()
    record = _auth(w, lanes=4)
    context = record.authorization["body"]["context_id"]
    _, ticket_id, receipt = w.responder.round1(record.authorization, iter([b"x", b"y"]),
                                               w.fake_round1(4, context))
    auth2 = w.querier.authorize_round2(record.request_id, ticket_id=ticket_id, probes=1,
                                       match_digest=stream_digest([b"m"], D_ROUND2_MATCH),
                                       selector_digest=stream_digest([b"s"], D_ROUND2_SELECT))
    with pytest.raises(AuthorizationError) as err:
        w.responder.round2(auth2, iter([b"m"]), iter([b"s"]), w.fake_round2(4, 2, context),
                           ticket_id=ticket_id)
    assert err.value.code == "PROBE_COUNT_MISMATCH"


def test_receipt_must_prove_the_response_was_logged():
    w = World()
    record = _auth(w, payload=(b"x", b"y"))
    context = record.authorization["body"]["context_id"]
    response, _, receipt = w.responder.round1(record.authorization, iter([b"x", b"y"]),
                                              w.fake_round1(4, context))
    body = copy.deepcopy(receipt["body"])
    body["entries"] = [i for i in body["entries"] if i["entry"]["event"] != "response"]
    stripped = w.b_key.sign(body)                  # B signs a receipt that omits the issue
    with pytest.raises(ReceiptError):
        w.querier.accept_receipt(stripped, round_=1, response_digest=_resp(response, 1))


def test_non_dict_body_is_refused_cleanly():
    w = World()
    with pytest.raises(AuthorizationError):
        w.responder.round1({"body": "not a dict"}, iter([]), w.fake_round1(4, "00" * 32))
