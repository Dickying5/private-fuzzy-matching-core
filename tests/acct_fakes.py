"""Synthetic two-bank world for the accountability tests (no TenSEAL).

The CKKS rounds are replaced by stand-ins that go through the real
``QueryGuard`` (budget, tickets, permutations) and emit opaque bytes, so the
message layer, log, receipts, escrow and disclosure desk run exactly as in the
real path. ``tests/test_accountable_ckks.py`` covers the real CKKS rounds.
"""
from __future__ import annotations

import os
from difflib import SequenceMatcher

from accountability import (AccountableQuerier, AccountableResponder, DataSharingAgreement,
                            DisclosureDesk, EscrowKey, InstitutionKey, TransparencyLog, TrustStore,
                            stream_digest)
from accountability.messages import D_ROUND1, D_ROUND2_MATCH, D_ROUND2_SELECT
from hardening import BudgetPolicy, QueryGuard
from hardening.masking import sample_rank_mask

A, B = "bank-a.example", "bank-b.example"
TAU = 0.8
# B's records, already clustered. max_size = 3, so cluster 3 has one padding column.
CLUSTERS = [
    ["john smith", "jon smyth", "joan smit"],
    ["mary garcia", "maria garcia", "mario garza"],
    ["ahmed khan", "ahmad khan", "amed kahn"],
    ["li wang", "lee wong"],
]
MAX_SIZE = 3
SNAPSHOT = "snapshot-2026-12-01"


def score(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def cluster_rank(name: str) -> list[int]:
    best = [max(score(name, member) for member in members) for members in CLUSTERS]
    return sorted(range(len(CLUSTERS)), key=lambda c: -best[c])


class FakeVerifier:
    calls = 0

    def record_at(self, snapshot_id, cluster, column):
        assert snapshot_id == SNAPSHOT
        if cluster < len(CLUSTERS) and column < len(CLUSTERS[cluster]):
            return f"{cluster}:{column}"
        return None

    def recheck(self, snapshot_id, query, cluster, record_key, probes, margin):
        FakeVerifier.calls += 1
        c, col = map(int, record_key.split(":"))
        return (cluster == c and cluster in cluster_rank(query["name"])[:probes]
                and score(query["name"], CLUSTERS[c][col]) >= TAU - margin)

    def fields(self, snapshot_id, record_key):
        c, col = map(int, record_key.split(":"))
        return {"record_id": f"B-{c:02d}{col:02d}", "name": CLUSTERS[c][col], "dob": "1970-01-01"}


class Clock:
    def __init__(self, now=1_800_000_000):
        self.now = now

    def __call__(self):
        return self.now


class World:
    def __init__(self, *, batch_sizes=(4, 8), budget=1000, clock=None):
        self.clock = clock or Clock()
        self.agreement = DataSharingAgreement("dsa-2026-001", A, B, batch_sizes=batch_sizes)
        self.a_key = InstitutionKey.generate(A, "querier")
        self.b_key = InstitutionKey.generate(B, "responder")
        self.c_key = InstitutionKey.generate(B, "compliance")
        self.w_key = InstitutionKey.generate("supervisor.example", "witness")
        self.escrow = EscrowKey.generate()
        self.trust = TrustStore()
        for key in (self.a_key, self.b_key, self.c_key, self.w_key):
            self.trust.pin_key(key)
        self.log = TransparencyLog(self.b_key, clock=self.clock)
        self.guard = QueryGuard(BudgetPolicy(max_queries_per_window=budget, max_lanes_per_request=64,
                                             max_probes=3), audit=self.log, clock=self.clock)
        self.responder = AccountableResponder(self.b_key, self.agreement, self.trust, log=self.log,
                                              guard=self.guard, escrow_public=self.escrow.public_raw(),
                                              snapshot_id=SNAPSHOT, clock=self.clock)
        self.querier = AccountableQuerier(self.a_key, self.agreement, self.trust,
                                          log_id=self.log.log_id, clock=self.clock)
        self.desk = DisclosureDesk(self.c_key, self.escrow, self.agreement, self.trust, log=self.log,
                                   evidence=self.responder.evidence, verifier=FakeVerifier(),
                                   clock=self.clock)

    # stand-ins for the hardened CKKS rounds ------------------------------------
    def fake_round1(self, lanes, context_id):
        def compute(blobs, principal):
            consumed = list(blobs)
            assert len(consumed) == 2
            masks = tuple(sample_rank_mask(len(CLUSTERS)) for _ in range(lanes))
            ticket = self.guard.admit_round1(principal, context_id, lanes, secret=masks, max_probes=2)
            return [os.urandom(64) for _ in range(3)], ticket.ticket_id
        return compute

    def fake_round2(self, lanes, probes, context_id):
        def compute(match, selectors, principal, ticket_id):
            list(selectors), list(match)
            self.guard.redeem_round2(principal, ticket_id, context_id, lanes=lanes, probes=probes)
            return [os.urandom(64) for _ in range(2)]
        return compute

    def run_batch(self, names, *, probes=2, case_ref="CASE-2026-0042", legal_basis="AML_CDD",
                  purpose="INVESTIGATION", context_id=None):
        """Full accountable exchange; returns (record, masks_by_lane) for the test to read hits."""

        lanes = self.agreement.padded_size(len(names))
        queries = [{"name": n} for n in names] + [{"name": f"dummy-{os.urandom(4).hex()}"}
                                                  for _ in range(lanes - len(names))]
        context_id = context_id or os.urandom(32).hex()
        payload1 = [b"ct-feature-0", b"ct-feature-1"]
        record = self.querier.authorize_round1(case_ref=case_ref, legal_basis=legal_basis,
                                               purpose=purpose, queries=queries,
                                               real_lanes=len(names), context_id=context_id,
                                               payload_digest=stream_digest(payload1, D_ROUND1))
        response1, ticket_id, receipt1 = self.responder.round1(
            record.authorization, iter(payload1), self.fake_round1(lanes, context_id))
        masks = self.guard.ticket_secret(ticket_id)        # test-only peek (plays A's decryption)
        cos = self.querier.accept_receipt(receipt1, round_=1, response_digest=_resp(response1, 1))
        self.responder.record_cosignature(record.request_id, cos)
        match, select = [b"m0", b"m1"], [b"s0"]
        auth2 = self.querier.authorize_round2(record.request_id, ticket_id=ticket_id, probes=probes,
                                              match_digest=stream_digest(match, D_ROUND2_MATCH),
                                              selector_digest=stream_digest(select, D_ROUND2_SELECT))
        response2, receipt2 = self.responder.round2(auth2, iter(match), iter(select),
                                                    self.fake_round2(lanes, probes, context_id),
                                                    ticket_id=ticket_id)
        cos = self.querier.accept_receipt(receipt2, round_=2, response_digest=_resp(response2, 2))
        self.responder.record_cosignature(record.request_id, cos)
        return record, masks


def _resp(blobs, round_):
    from accountability.messages import D_RESPONSE1, D_RESPONSE2
    return stream_digest(blobs, D_RESPONSE1 if round_ == 1 else D_RESPONSE2)


def hit_token(record, masks, lane, probes=2):
    """What honest A would read off its decryption: first hit slot for ``lane``."""

    from accountability import MatchToken
    name = record.queries[lane]["name"]
    top = cluster_rank(name)[:probes]
    perm = list(masks[lane].perm)
    for probe, cluster in enumerate(top):
        for column, member in enumerate(CLUSTERS[cluster]):
            if score(name, member) >= TAU:
                return MatchToken(record.request_id, lane, probe, perm.index(cluster), column)
    return None


def slot_token(record, masks, lane, cluster, column, probe=0):
    from accountability import MatchToken
    return MatchToken(record.request_id, lane, probe, list(masks[lane].perm).index(cluster), column)
