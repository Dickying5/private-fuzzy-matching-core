"""Post-hit exit: pseudonymous token, formal disclosure, no tipping-off."""
import copy

import pytest

from accountability import EscrowKey, audit_log, envelope_digest
from accountability.canonical import canonical_bytes
from accountability.escrow import EscrowError, seal

from acct_fakes import CLUSTERS, World, hit_token, slot_token


def _request(w, token, *, kind="FIU_REQUEST", ref="FIU/2026/1187", fields=("record_id", "name")):
    return w.querier.disclosure_request(token, instrument_kind=kind, instrument_ref=ref,
                                        requested_fields=fields)


def _decide(w, token, **kw):
    request = _request(w, token, **kw)
    answer = w.desk.decide(request)
    return request, w.querier.check_disclosure_answer(answer, request)


@pytest.fixture
def world():
    w = World()
    record, masks = w.run_batch(["jon smith", "maria garcia", "zzz qqq"])
    return w, record, masks


def test_hit_token_resolves_only_through_compliance(world):
    w, record, masks = world
    token = hit_token(record, masks, 0)
    assert token is not None
    request, answer = _decide(w, token)
    assert answer["type"] == "disclosure_package"
    assert answer["handling"] == "CONFIDENTIAL - NO CUSTOMER CONTACT"
    assert answer["fields"]["name"] in ("john smith", "jon smyth")
    assert set(answer["fields"]) == {"record_id", "name"}            # only what was asked
    report = audit_log(entries=w.log.entries(), checkpoints=w.responder.checkpoints,
                       cosignatures=w.querier.cosignatures, evidence=w.responder.evidence,
                       trust=w.trust, agreement=w.agreement, log_id=w.log.log_id,
                       receipts=record.receipts, disclosures=w.desk.decisions)
    assert report.ok, report.problems


def test_token_alone_means_nothing_to_the_matching_service(world):
    w, record, masks = world
    evidence = w.responder.evidence[record.request_id]
    # The service keeps only the sealed escrow; another key (e.g. the service's own) cannot open it.
    with pytest.raises(EscrowError):
        EscrowKey.generate().open(evidence.escrow, {"type": "match_escrow_aad",
                                                    "request_id": record.request_id,
                                                    "authorization_digest": envelope_digest(evidence.authorization)})
    assert "perms" not in canonical_bytes(evidence.escrow).decode()
    # The ticket that held the plaintext permutation is gone after Round 2.
    assert not w.guard._tickets


def test_non_hit_slot_is_refused_even_with_valid_openings(world):
    w, record, masks = world
    # "jon smith" queried; ask for an unrelated record in a top cluster (fishing).
    token = slot_token(record, masks, 0, cluster=2, column=0)
    request, answer = _decide(w, token)
    assert answer["type"] == "disclosure_refusal" and answer["reason"] == "NOT_A_MATCH"
    entry = w.log.entries()[answer["log_index"]]
    assert entry["decision"] == "refused" and entry["reason"] == "NOT_A_MATCH"


def test_padding_column_is_refused(world):
    w, record, masks = world
    token = slot_token(record, masks, 0, cluster=3, column=2)      # cluster 3 has 2 records
    _, answer = _decide(w, token)
    assert answer["reason"] == "NOT_A_RECORD"


def test_case_must_open_and_subject_cannot_be_swapped(world):
    w, record, masks = world
    token = hit_token(record, masks, 0)
    real_case = record.case_ref
    record.case_ref = "CASE-INVENTED"
    _, answer = _decide(w, token)
    assert answer["reason"] == "CASE_OPENING_MISMATCH"
    record.case_ref = real_case
    # A tries to learn about a different subject than it committed to before querying.
    record.queries[0] = {"name": "john smith"}
    _, answer = _decide(w, token)
    assert answer["reason"] == "QUERY_OPENING_MISMATCH"


def test_padding_lane_tokens_are_not_issued(world):
    w, record, masks = world
    with pytest.raises(ValueError):
        _request(w, slot_token(record, masks, 3, cluster=0, column=0))


@pytest.mark.parametrize("kw,code", [
    (dict(fields=("record_id", "account_balance")), "FIELDS_NOT_PERMITTED"),
])
def test_agreement_limits_on_disclosure(world, kw, code):
    w, record, masks = world
    _, answer = _decide(w, hit_token(record, masks, 0), **kw)
    assert answer["reason"] == code


def test_instrument_kind_outside_agreement_is_refused(world):
    w, record, masks = world
    body = copy.deepcopy(_request(w, hit_token(record, masks, 0))["body"])
    body["instrument"]["kind"] = "INFORMAL_PHONE_CALL"
    answer = w.querier.check_disclosure_answer(w.desk.decide(w.a_key.sign(body)), w.a_key.sign(body))
    assert answer["reason"] == "INSTRUMENT_NOT_PERMITTED"


def test_second_disclosure_of_same_slot_is_refused(world):
    w, record, masks = world
    token = hit_token(record, masks, 1)
    assert _decide(w, token)[1]["type"] == "disclosure_package"
    assert _decide(w, token)[1]["reason"] == "ALREADY_DISCLOSED"


def test_extra_fields_are_refused(world):
    w, record, masks = world
    body = copy.deepcopy(_request(w, hit_token(record, masks, 0))["body"])
    body["masked_value_milli"] = 4213          # any smuggled number, even as an int
    answer = w.desk.decide(w.a_key.sign(body))
    assert answer["body"]["reason"] == "MALFORMED"


def test_swapped_escrow_is_detected(world):
    w, record, masks = world
    evidence = w.responder.evidence[record.request_id]
    perms = [list(reversed(m.perm.tolist())) for m in masks]
    evidence.escrow = seal(w.escrow.public_raw(),
                           {"type": "match_escrow", "request_id": record.request_id,
                            "snapshot_id": "snapshot-2026-12-01", "lanes": 4, "perms": perms},
                           {"type": "match_escrow_aad", "request_id": record.request_id,
                            "authorization_digest": envelope_digest(evidence.authorization)})
    _, answer = _decide(w, hit_token(record, masks, 0))
    assert answer["reason"] == "ESCROW_NOT_COMMITTED"


def test_retention_expiry_closes_disclosure(world):
    w, record, masks = world
    w.clock.now += w.agreement.retention_seconds + 1
    _, answer = _decide(w, hit_token(record, masks, 0))
    assert answer["reason"] == "RETENTION_EXPIRED"


def test_disclosure_log_entries_do_not_name_the_customer(world):
    w, record, masks = world
    _decide(w, hit_token(record, masks, 0))
    _decide(w, slot_token(record, masks, 0, cluster=2, column=0))
    text = b"".join(canonical_bytes(e) for e in w.log.entries()).decode()
    for name in [n for members in CLUSTERS for n in members] + ["jon smith", "maria garcia"]:
        assert name not in text
    assert "B-0" not in text                                   # no record ids either
