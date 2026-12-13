"""Three-way output (hit / gray / miss): garbled comparison, calibration, CKKS, accountability.

Synthetic records only. The CKKS tests need TenSEAL.
"""
import random

import numpy as np
import pytest

from twopc.bucket import BucketGarbler, BucketParams, evaluate, evaluator_choice_bits, plain_buckets
from twopc.circuit import EvaluatorBackend, GarblerBackend, PlainBackend, add, mul_low, sub
from twopc.labels import label_digest
from twopc.ot import OTError, OTReceiver, OTSender
from twopc.primitives import FixedKeyAES, lsb, random_blocks, random_delta, select

P = BucketParams()


# ------------------------------------------------------------- garbled layer

def _bits(values, width):
    return [((values >> i) & 1).astype(bool) for i in range(width)]


def _value(bits):
    return sum(b.astype(np.int64) << i for i, b in enumerate(bits))


def test_arithmetic_gadgets_garbled_equal_plain():
    rng = np.random.default_rng(3)
    n, width = 257, 24
    x, y = rng.integers(0, 2 ** width, n), rng.integers(0, 2 ** width, n)
    alpha = int(rng.integers(512, 1024))
    plain = PlainBackend()
    assert (_value(sub(plain, _bits(x, width), _bits(y, width))) == (x - y) % 2 ** width).all()
    alpha_bits = [np.full(n, bool((alpha >> i) & 1)) for i in range(10)]
    assert (_value(mul_low(plain, alpha_bits, _bits(x, width))) == (alpha * x) % 2 ** width).all()

    aes, delta = FixedKeyAES(), random_delta()
    garbler = GarblerBackend(aes, delta)
    x0, y0 = random_blocks((width, n)), random_blocks((width, n))
    out0 = add(garbler, list(x0), list(y0))
    evaluator = EvaluatorBackend(aes, garbler.tables)
    full = np.broadcast_to(delta, (n, 2))
    xl = [x0[i] ^ select(b, full) for i, b in enumerate(_bits(x, width))]
    yl = [y0[i] ^ select(b, full) for i, b in enumerate(_bits(y, width))]
    out = add(evaluator, xl, yl)
    evaluator.finish()
    assert (_value([lsb(o) ^ lsb(z) for o, z in zip(out, out0)]) == (x + y) % 2 ** width).all()


def test_ot_extension_transfers_and_kos_check_catches_a_cheating_receiver():
    rng = np.random.default_rng(4)
    nonce = b"n" * 16
    receiver, sender = OTReceiver(nonce), OTSender(nonce)
    receiver.base_finish(sender.base_respond(receiver.base_start()))
    choices = rng.integers(0, 2, 5000).astype(bool)
    seed = sender.challenge(receiver.extend(choices), choices.size)
    sender.verify(receiver.prove(seed))
    m0, m1 = random_blocks(choices.size), random_blocks(choices.size)
    got = receiver.receive(*sender.send(m0, m1))
    assert (got == np.where(choices[:, None], m1, m0)).all()

    receiver, sender = OTReceiver(nonce), OTSender(nonce)
    receiver.base_finish(sender.base_respond(receiver.base_start()))
    u = receiver.extend(choices).copy()
    u[:20, 7] ^= 0xFF                       # inconsistent choice bits in several columns
    seed = sender.challenge(u, choices.size)
    with pytest.raises(OTError):
        sender.verify(receiver.prove(seed))


def _compare(y, lanes, gap, *, shift_a=0.0, shift_c=0.0, noise=2e-6, rng=None):
    rng = rng or np.random.default_rng(5)
    per = y.size // lanes
    garbler = BucketGarbler(lanes, per, gap=gap, params=P)
    r, beta, alpha = garbler.mask_values()
    a = y + r + rng.normal(0, noise, y.size) + shift_a
    c = alpha * y + beta + rng.normal(0, noise * 1000, y.size) + shift_c
    batch, escrow = garbler.garble()
    nonce = b"c" * 16
    receiver, sender = OTReceiver(nonce), OTSender(nonce)
    receiver.base_finish(sender.base_respond(receiver.base_start()))
    choices = evaluator_choice_bits(a, c, P)
    seed = sender.challenge(receiver.extend(choices), choices.size)
    sender.verify(receiver.prove(seed))
    labels = receiver.receive(*sender.send(*garbler.ot_messages()))
    return evaluate(batch, labels, P), escrow, batch


def test_buckets_match_plaintext_including_near_the_thresholds():
    rng = np.random.default_rng(6)
    lanes, per, gap = 24, 15, 0.1
    s = rng.uniform(-0.8, -0.25, (lanes, per))
    edge = [0.2, 1e-5, -1e-5, -0.05, -gap + 1e-5, -gap - 1e-5, -0.5]
    for lane in range(lanes):
        s[lane, rng.integers(per)] = edge[lane % len(edge)]
    outcome, escrow, _ = _compare(s.reshape(-1), lanes, gap, rng=rng)
    hit, ge = (s >= 0).any(1), (s >= -gap).any(1)
    assert outcome.ok
    assert (outcome.hit == hit).all() and (outcome.gray == (ge & ~hit)).all()
    # Output labels are the proofs compliance checks.
    for lane in range(lanes):
        proof = outcome.proof(lane)
        if proof is None:
            assert outcome.bucket(lane) == "miss"
            continue
        digests = escrow.hit if proof[0] == "hit" else escrow.gray
        assert label_digest(proof[0], lane, proof[1]) == digests[lane]
    assert label_digest("ok", 0, outcome.ok_label) == escrow.ok


def test_plain_reference_agrees_with_cleartext_rule():
    rng = np.random.default_rng(7)
    lanes, per = 6, 5
    y = rng.uniform(-0.4, 0.1, lanes * per)
    fixed = np.rint(y * P.scale).astype(np.int64)
    r = rng.integers(-2 ** 40, 2 ** 40, y.size)
    beta = rng.integers(-2 ** 40, 2 ** 40, y.size)
    alpha = 700
    gap = P.to_fixed(0.15)
    hit, ge, ok = plain_buckets(fixed + r, alpha * fixed + beta, r, beta, alpha, gap,
                                lanes=lanes, params=P)
    grid = y.reshape(lanes, per)
    assert ok and (hit == (grid >= 0).any(1)).all() and (ge == (grid >= -0.15).any(1)).all()


@pytest.mark.parametrize("shift_a,shift_c", [(0.3, 0.0), (0.02, 0.0), (0.3, 0.3 * 700), (-0.5, 0.0)])
def test_shifted_inputs_abort_the_whole_batch(shift_a, shift_c):
    """A cannot move the threshold by feeding shifted values: the MAC fails and
    every output is 0, so A learns nothing but 'aborted'."""
    rng = np.random.default_rng(8)
    y = rng.uniform(-0.6, -0.05, 40)
    outcome, _, _ = _compare(y, 4, 0.1, shift_a=shift_a, shift_c=shift_c, rng=rng)
    assert not outcome.ok
    assert not outcome.hit.any() and not outcome.gray.any()
    assert all(outcome.bucket(i) == "aborted" for i in range(4))


def test_out_of_range_value_aborts():
    y = np.full(20, -0.3)
    y[3] = 5.0                     # a non-one-hot selector or inflated query blows the check terms up
    outcome, _, _ = _compare(y, 2, 0.1)
    assert not outcome.ok


def test_messages_and_work_do_not_depend_on_the_outcome():
    a_out, _, batch_a = _compare(np.full(30, 0.2), 3, 0.1)
    b_out, _, batch_b = _compare(np.full(30, -0.6), 3, 0.1)
    assert a_out.hit.all() and not b_out.hit.any() and not b_out.gray.any()
    assert batch_a.table_shapes == batch_b.table_shapes
    assert len(batch_a.tables) == len(batch_b.tables) and batch_a.nbytes == batch_b.nbytes


def test_mask_parameters_hide_scores_statistically():
    assert P.statistical_hiding_bits() > 30          # |r| = 2^32 vs |y| <= 1.5
    assert P.mac_hiding_bits() > 20


# --------------------------------------------------------------- calibration

def test_order_statistic_bounds_and_infeasibility():
    from multi_attribute.threeway_calibration import (CalibrationInfeasible, calibrate_three_way,
                                                      lower_order_index)
    assert lower_order_index(298, 0.01, 0.95) == 0 and lower_order_index(299, 0.01, 0.95) == 1
    rng = np.random.default_rng(9)
    pos = np.clip(rng.normal(0.9, 0.05, 2000), 0, 1)
    neg = np.clip(rng.normal(0.55, 0.08, 2000), 0, 1)
    cal = calibrate_three_way(pos, neg, recall_target=0.99, confidence=0.95, negative_hit_rate=0.01)
    t = cal.thresholds
    assert 0 < t.tau_lo <= t.tau_hi <= 1
    assert cal.expected["recall_any_alert"] >= 0.99
    assert cal.expected["negative_hit_rate"] <= 0.01
    with pytest.raises(CalibrationInfeasible):
        calibrate_three_way(pos[:100], neg, recall_target=0.995)
    blocked = pos.copy()
    blocked[:40] = -np.inf                            # 2% outside the probed clusters
    with pytest.raises(CalibrationInfeasible):
        calibrate_three_way(blocked, neg, recall_target=0.99)


# ---------------------------------------------------------------- real CKKS

FIRST = ["john", "mary", "ahmed", "li", "olga", "pedro", "yuki", "fatima", "ivan", "sara"]
LAST = ["smith", "garcia", "khan", "wang", "petrova", "silva", "tanaka", "ali", "ivanov", "jones"]
A, B = "bank-a.example", "bank-b.example"


@pytest.fixture(scope="module")
def db():
    pytest.importorskip("tenseal")
    from multi_attribute import protocol as serial
    from multi_attribute.model import MatchRecord
    rng = random.Random(11)
    records = [MatchRecord(f"{rng.choice(FIRST)} {rng.choice(LAST)} {i}",
                           f"19{rng.randint(50, 99)}-0{rng.randint(1, 9)}-1{rng.randint(0, 9)}",
                           record_id=f"B-{i:04d}") for i in range(40)]
    return records, serial.prepare_party_b_multi_offline(records, k_mode=4)


def _queries(records):
    from multi_attribute.model import MatchRecord
    return [records[3], MatchRecord(records[8].name + "x", records[8].dob),
            MatchRecord("nobody at all", "1900-01-01"), records[21], MatchRecord(records[30].name)]


def test_threeway_batch_matches_plaintext_buckets(db):
    from hardening import BudgetPolicy, QueryGuard
    from multi_attribute.threeway import ThreeWayThresholds, run_threeway_batch
    from multi_attribute.threeway_calibration import plaintext_lane_scores
    records, artifacts = db
    queries = _queries(records)
    lane, _ = plaintext_lane_scores(queries, artifacts, 3)
    thresholds = ThreeWayThresholds(0.6, 0.8)
    assert np.min(np.abs(np.concatenate([lane - 0.6, lane - 0.8]))) > 1e-3   # no tie at the edges
    guard = QueryGuard(BudgetPolicy(max_queries_per_window=1000, max_lanes_per_request=64,
                                    max_probes=4))
    out = run_threeway_batch(queries, artifacts=artifacts, guard=guard, principal="a",
                             thresholds=thresholds, probes=3)
    assert [r.bucket for r in out["runs"]] == [thresholds.bucket_of(s) for s in lane]
    assert {"hit", "gray", "miss"} <= {r.bucket for r in out["runs"]}


def test_padding_slots_of_the_mac_share_are_masked(db, monkeypatch):
    # Slots past max_size are not compared, but A decrypts them. Unmasked, the
    # c tile would hold alpha * (check - tau_hi) there and give A the MAC key.
    import tenseal as ts
    from hardening import BudgetPolicy, QueryGuard
    from multi_attribute import threeway as T
    records, artifacts = db
    seen = {}
    make_session, round2 = T.create_threeway_client_session, T.threeway_round2

    def spy_session():
        seen["session"] = make_session()
        return seen["session"]

    def spy_round2(request, *args, **kwargs):
        seen["layout"] = request.layout
        seen["shares"], garbler = round2(request, *args, **kwargs)
        return seen["shares"], garbler

    monkeypatch.setattr(T, "create_threeway_client_session", spy_session)
    monkeypatch.setattr(T, "threeway_round2", spy_round2)
    guard = QueryGuard(BudgetPolicy(max_queries_per_window=1000, max_lanes_per_request=64,
                                    max_probes=4))
    T.run_threeway_batch(_queries(records), artifacts=artifacts, guard=guard, principal="a",
                         thresholds=T.ThreeWayThresholds(0.6, 0.8), probes=3)
    layout, shares = seen["layout"], seen["shares"]
    width, tiles = layout.tile_width, len(shares) // 2
    valid = artifacts.max_size - (tiles - 1) * width
    assert 0 < valid < width                         # the layout has padding slots to check
    last_c = np.asarray(ts.ckks_vector_from(seen["session"].secret_context, shares[-1]).decrypt())
    pad = last_c[: layout.batch_size * width].reshape(layout.batch_size, width)[:, valid:]
    assert np.median(np.abs(pad)) > 1e6              # masked, not alpha * (check - tau_hi)


def _world(records, artifacts):
    from accountability import (AccountableQuerier, AccountableResponder, DataSharingAgreement,
                                DisclosureDesk, EscrowKey, InstitutionKey, TransparencyLog, TrustStore)
    from hardening import BudgetPolicy, QueryGuard
    from multi_attribute.accountable import ArtifactHitVerifier, snapshot_id_of
    agreement = DataSharingAgreement("dsa-3way", A, B, batch_sizes=(8,), output_mode="three_way",
                                     max_records_per_disclosure=2)
    keys = {role: InstitutionKey.generate(inst, role)
            for inst, role in ((A, "querier"), (B, "responder"), (B, "compliance"))}
    trust = TrustStore()
    for key in keys.values():
        trust.pin_key(key)
    escrow = EscrowKey.generate()
    log = TransparencyLog(keys["responder"])
    guard = QueryGuard(BudgetPolicy(max_queries_per_window=1000, max_lanes_per_request=64,
                                    max_probes=4), audit=log)
    responder = AccountableResponder(keys["responder"], agreement, trust, log=log, guard=guard,
                                     escrow_public=escrow.public_raw(),
                                     snapshot_id=snapshot_id_of(artifacts))
    querier = AccountableQuerier(keys["querier"], agreement, trust, log_id=log.log_id)
    desk = DisclosureDesk(keys["compliance"], escrow, agreement, trust, log=log,
                          evidence=responder.evidence,
                          verifier=ArtifactHitVerifier(artifacts, records))
    return dict(agreement=agreement, trust=trust, log=log, responder=responder, querier=querier,
                desk=desk)


def _ask(w, token, ref):
    request = w["querier"].disclosure_request(token, instrument_kind="FIU_REQUEST",
                                              instrument_ref=ref,
                                              requested_fields=["record_id", "name"])
    return w["querier"].check_disclosure_answer(w["desk"].decide(request), request)


def test_accountable_threeway_tokens_disclosure_and_audit(db):
    from accountability import BucketToken, MatchToken, audit_log
    from multi_attribute.accountable import run_accountable_threeway_batch
    from multi_attribute.threeway import ThreeWayThresholds
    records, artifacts = db
    w = _world(records, artifacts)
    queries = _queries(records)
    result = run_accountable_threeway_batch(
        queries, artifacts=artifacts, querier=w["querier"], responder=w["responder"],
        thresholds=ThreeWayThresholds(0.6, 0.8), case_ref="CASE-3W-1", legal_basis="AML_CDD",
        purpose="INVESTIGATION", probes=3)
    assert not result.aborted and len(result.runs) == len(queries)
    buckets = [r.bucket for r in result.runs]
    assert buckets[0] == "hit" and buckets[2] == "miss" and "gray" in buckets
    assert all((t is None) == (b == "miss") for t, b in zip(result.tokens, buckets))

    # A hit token resolves to the subject's own record; nothing in it is a score or slot.
    answer = _ask(w, result.tokens[0], "FIU/3W/1")
    assert answer["type"] == "disclosure_package", answer
    assert answer["bucket"] == "hit" and answer["records"][0]["record_id"] == "B-0003"
    assert _ask(w, result.tokens[0], "FIU/3W/1b")["reason"] == "ALREADY_DISCLOSED"

    # A gray token returns at most the agreed number of candidates for review.
    gray = next(t for t, b in zip(result.tokens, buckets) if b == "gray")
    answer = _ask(w, gray, "FIU/3W/2")
    assert answer["type"] == "disclosure_package" and 1 <= len(answer["records"]) <= 2

    # A miss lane has no label; a guessed or borrowed label is refused.
    forged = BucketToken(result.record.request_id, 2, "gray", "00" * 16)
    assert _ask(w, forged, "FIU/3W/3")["reason"] == "BAD_PROOF"
    borrowed = BucketToken(result.record.request_id, 2, "hit", result.tokens[0].proof)
    assert _ask(w, borrowed, "FIU/3W/4")["reason"] == "BAD_PROOF"
    slot = MatchToken(result.record.request_id, 0, 0, 0, 0)
    assert _ask(w, slot, "FIU/3W/5")["reason"] == "WRONG_TOKEN_TYPE"

    report = audit_log(entries=w["log"].entries(), checkpoints=w["responder"].checkpoints,
                       cosignatures=w["querier"].cosignatures, evidence=w["responder"].evidence,
                       trust=w["trust"], agreement=w["agreement"], log_id=w["log"].log_id,
                       receipts=result.receipts, disclosures=w["desk"].decisions)
    assert report.ok, report.problems
    assert report.stats["comparisons"] == 1 and report.stats["open_comparisons"] == 0
    log_text = repr(w["log"].entries())
    assert not any(r.name in log_text for r in records)
    assert "tau_hi_micro" in log_text


def test_cheating_querier_gets_aborted_and_cannot_disclose(db, monkeypatch):
    from accountability import BucketToken, audit_log
    from multi_attribute import accountable
    from multi_attribute.threeway import ComparisonEvaluator, ThreeWayThresholds
    records, artifacts = db
    w = _world(records, artifacts)

    class Shifted(ComparisonEvaluator):         # A adds 0.05 to every share to probe distances
        def __init__(self, a_values, c_values, nonce, params=P):
            super().__init__(a_values + 0.05, c_values, nonce, params)

    monkeypatch.setattr(accountable, "ComparisonEvaluator", Shifted)
    result = accountable.run_accountable_threeway_batch(
        _queries(records), artifacts=artifacts, querier=w["querier"], responder=w["responder"],
        thresholds=ThreeWayThresholds(0.6, 0.8), case_ref="CASE-3W-2", legal_basis="AML_CDD",
        purpose="INVESTIGATION", probes=3)
    assert result.aborted and all(r.bucket == "aborted" for r in result.runs)
    assert all(t is None for t in result.tokens)
    token = BucketToken(result.record.request_id, 0, "hit", "11" * 16)
    assert _ask(w, token, "FIU/3W/6")["reason"] == "QUERY_NOT_COMPLETED"
    report = audit_log(entries=w["log"].entries(), checkpoints=w["responder"].checkpoints,
                       cosignatures=w["querier"].cosignatures, evidence=w["responder"].evidence,
                       trust=w["trust"], agreement=w["agreement"], log_id=w["log"].log_id,
                       receipts=result.receipts, disclosures=w["desk"].decisions)
    assert report.ok and report.stats["aborted_comparisons"] == 1
