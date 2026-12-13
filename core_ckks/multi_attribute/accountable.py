"""Accountable hardened batch: signed, case-bound queries and match tokens.

Wires ``accountability`` (signed authorizations, transparency log, receipts,
sealed escrow, disclosure desk) around the hardened batched protocol in
``hardened.py``. Matching semantics are unchanged; see
docs/ACCOUNTABILITY_AND_DISCLOSURE.md.

As in ``run_hardened_multi_attribute_batch``, ``run_accountable_batch`` runs
both parties in one process for tests and benchmarks. The boundary is kept
explicit: everything that crosses from A to B goes through
``AccountableResponder.round1/round2`` as signed envelopes plus ciphertext
bytes, and everything back is ciphertext bytes plus B's signed receipt.

Per-batch CKKS keys: a fresh client session is created for every batch (the
responder refuses a reused context id), so whatever a later disclosure request
reveals about one batch's decryptions concerns a key that is no longer used.
"""

from __future__ import annotations

import hashlib
import secrets
import string
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from accountability import (AccountableQuerier, AccountableResponder, BucketToken, MatchToken,
                            QueryRecord, stream_digest)
from accountability.messages import (D_GARBLED, D_RESPONSE1, D_RESPONSE2, D_ROUND1, D_ROUND2_MATCH,
                                     D_ROUND2_SELECT)
from ckks.tiling import make_slot_tile_layout
from config.params import MULTI_ATTRIBUTE_DECRYPT_EPS
from hardening.masking import pad_unit_norm

from . import batched_protocol as batched
from . import protocol as serial
from .encoder import encode_record_vectors
from .hardened import HardenedRun, hardened_compare_batch_centroids, hardened_match_batch
from .model import AttributeRecord, MatchRecord
from .schema import resolve_schema
from .threeway import (ComparisonEvaluator, ComparisonGarbler, ThreeWayRun, ThreeWayThresholds,
                       comparison_nonce, create_threeway_client_session, decrypt_shares,
                       run_comparison, threeway_round2)


# ------------------------------------------------------------- canonical form

def query_to_dict(record: Any) -> dict[str, Any]:
    """Canonical, committable form of a query record (no A-internal ids)."""

    if isinstance(record, MatchRecord):
        values = {"name": record.name}
        if record.dob is not None:
            values["dob"] = record.dob
    elif isinstance(record, AttributeRecord):
        values = record.to_dict()
    elif isinstance(record, dict):
        values = dict(record)
    else:
        raise TypeError("queries must be MatchRecord, AttributeRecord or mappings")
    for key, value in values.items():
        if not isinstance(key, str) or isinstance(value, bool) or not isinstance(value, (str, int)):
            raise TypeError(f"attribute {key!r} must be a string or int to be committed")
    return values


def snapshot_id_of(artifacts: serial.MultiOfflineArtifacts) -> str:
    """Identifier of B's offline snapshot (what escrowed tokens point into)."""

    h = hashlib.sha256(b"pfm.snapshot.v1\x00")
    for array in (artifacts.centroids, artifacts.cluster_matrix, artifacts.cluster_assignments):
        data = np.ascontiguousarray(array)
        h.update(str(data.shape).encode("ascii") + str(data.dtype).encode("ascii"))
        h.update(data.tobytes())
    return h.hexdigest()


def _dummy_like(template: dict[str, Any]) -> dict[str, Any]:
    alphabet = string.ascii_lowercase
    name = " ".join("".join(secrets.choice(alphabet) for _ in range(secrets.randbelow(5) + 4))
                    for _ in range(2))
    dummy = {"name": name}
    if "dob" in template:
        dummy["dob"] = f"19{secrets.randbelow(50) + 50}-0{secrets.randbelow(9) + 1}-1{secrets.randbelow(10)}"
    return dummy


def pad_batch(queries: Sequence[dict[str, Any]], size: int) -> list[dict[str, Any]]:
    """Append random dummy queries up to an agreed batch size.

    Dummy lanes are real queries to B (they cost budget) and A ignores their
    results; their only job is to keep the lane count uninformative.
    """

    out = [dict(q) for q in queries]
    if len(out) > size:
        raise ValueError("batch larger than the padded size")
    template = out[0] if out else {"name": ""}
    out += [_dummy_like(template) for _ in range(size - len(out))]
    return out


# ------------------------------------------------------------------- A + B run

@dataclass
class AccountableBatchResult:
    runs: list[HardenedRun]                 # real lanes only
    tokens: list[list[MatchToken]]          # per real lane: every hit slot
    record: QueryRecord = field(repr=False)
    receipts: list[dict[str, Any]] = field(repr=False)
    communication: dict[str, int] = field(default_factory=dict)


def run_accountable_batch(queries, *, artifacts: serial.MultiOfflineArtifacts,
                          querier: AccountableQuerier, responder: AccountableResponder,
                          case_ref: str, legal_basis: str, purpose: str, cfg: Any = None,
                          probes: int = 3, tau: float | None = None,
                          eps: float = MULTI_ATTRIBUTE_DECRYPT_EPS,
                          shuffle_groups: int | None = None) -> AccountableBatchResult:
    schema = resolve_schema(cfg)
    if artifacts.schema is not None and artifacts.schema != schema:
        raise ValueError("schema mismatch")
    real = [query_to_dict(q) for q in queries]
    if not real:
        raise ValueError("queries cannot be empty")
    lanes = querier.agreement.padded_size(len(real))
    padded = pad_batch(real, lanes)
    threshold = schema.similarity_threshold if tau is None else tau
    k = len(artifacts.centroids)
    p = serial._resolve_probes(probes, k)
    guard = responder.guard

    # A: fresh CKKS key for this batch; B loads the public half.
    session = serial.create_multi_client_session()
    public_session = serial.accept_multi_public_session(session.public_context_bytes)

    cluster, match = encode_record_vectors(padded, schema)
    standardized = (cluster - artifacts.scaler_mean) / artifacts.scaler_scale
    first_layout = make_slot_tile_layout(lanes)
    second_layout = make_slot_tile_layout(lanes * p)
    round1_blobs = list(batched._encrypt_features(standardized, session.secret_context, first_layout))
    record = querier.authorize_round1(case_ref=case_ref, legal_basis=legal_basis, purpose=purpose,
                                      queries=padded, real_lanes=len(real),
                                      context_id=session.context_id,
                                      payload_digest=stream_digest(round1_blobs, D_ROUND1))

    def compute1(blobs, principal):
        stream = batched.FeatureStream(session.context_id, first_layout, schema.cluster_dim, blobs)
        return hardened_compare_batch_centroids(stream, artifacts.centroids, public_session,
                                                guard=guard, principal=principal, probes=p,
                                                shuffle_groups=shuffle_groups)

    response1, ticket_id, receipt1 = responder.round1(record.authorization, iter(round1_blobs), compute1)
    responder.record_cosignature(record.request_id, querier.accept_receipt(
        receipt1, round_=1, response_digest=stream_digest(response1, D_RESPONSE1)))

    masked = batched._decrypt_tiles(response1, session.secret_context, first_layout, k)
    order = np.argsort(masked, axis=1)[:, ::-1][:, :p]                 # positions, not clusters
    selector_matrix = np.zeros((lanes * p, k))
    selector_matrix[np.arange(lanes * p), order.reshape(-1)] = 1.0
    select_blobs = list(batched._encrypt_features(selector_matrix, session.secret_context, second_layout))
    match_blobs = list(batched._encrypt_features(np.repeat(pad_unit_norm(match), p, axis=0),
                                                 session.secret_context, second_layout))
    auth2 = querier.authorize_round2(record.request_id, ticket_id=ticket_id, probes=p,
                                     match_digest=stream_digest(match_blobs, D_ROUND2_MATCH),
                                     selector_digest=stream_digest(select_blobs, D_ROUND2_SELECT))

    def compute2(match_stream, selector_stream, principal, ticket):
        second = batched.FeatureStream(session.context_id, second_layout, schema.match_dim + 1,
                                       match_stream)
        selectors = batched.FeatureStream(session.context_id, second_layout, k, selector_stream)
        return hardened_match_batch(second, selectors, artifacts.cluster_matrix, public_session,
                                    guard=guard, principal=principal, ticket_id=ticket, probes=p,
                                    tau=threshold)

    response2, receipt2 = responder.round2(auth2, iter(match_blobs), iter(select_blobs), compute2,
                                           ticket_id=ticket_id)
    responder.record_cosignature(record.request_id, querier.accept_receipt(
        receipt2, round_=2, response_digest=stream_digest(response2, D_RESPONSE2)))

    values = batched._decrypt_tiles(response2, session.secret_context, second_layout, artifacts.max_size)
    hits = (values > eps).reshape(lanes, p, artifacts.max_size)
    runs, tokens = [], []
    for lane in range(len(real)):                        # dummy lanes are dropped here
        found = np.argwhere(hits[lane])
        first = tuple(map(int, found[0])) if len(found) else (None, None)
        runs.append(HardenedRun(bool(len(found)), p * artifacts.max_size,
                                tuple(map(int, order[lane])), first[0], first[1]))
        # Tokens hold only indices A chose or observed; no decrypted value.
        tokens.append([MatchToken(record.request_id, lane, int(probe), int(order[lane, probe]),
                                  int(column)) for probe, column in found])
    del values, masked
    communication = dict(context_bytes=len(session.public_context_bytes),
                         up1_bytes=sum(map(len, round1_blobs)), down1_bytes=sum(map(len, response1)),
                         up2_bytes=sum(map(len, match_blobs)) + sum(map(len, select_blobs)),
                         down2_bytes=sum(map(len, response2)))
    communication["total_bytes"] = sum(communication.values())
    return AccountableBatchResult(runs, tokens, record, [receipt1, receipt2], communication)


# ------------------------------------------------- three-way output (A + B)

@dataclass
class AccountableThreeWayResult:
    runs: list[ThreeWayRun]                 # real lanes only
    tokens: list[BucketToken | None]        # per real lane: None for a miss
    aborted: bool
    record: QueryRecord = field(repr=False)
    receipts: list[dict[str, Any]] = field(repr=False)
    communication: dict[str, int] = field(default_factory=dict)


def run_accountable_threeway_batch(queries, *, artifacts: serial.MultiOfflineArtifacts,
                                   querier: AccountableQuerier, responder: AccountableResponder,
                                   thresholds: ThreeWayThresholds, case_ref: str, legal_basis: str,
                                   purpose: str, cfg: Any = None, probes: int = 3,
                                   shuffle_groups: int | None = None) -> AccountableThreeWayResult:
    """Accountable batch whose querier sees only hit / gray / miss per lane.

    Rounds 1 and 2 are signed, logged and receipted as in
    ``run_accountable_batch``. After Round 2, B commits to the garbled
    comparison in the log (label digests sealed to compliance, thresholds,
    payload digest) before A gets the tables; A then evaluates, and sends a
    signed completion carrying the circuit's ``ok`` label. Tokens carry the
    output label of the lane's bucket instead of any slot index.
    """

    if responder.agreement.output_mode != "three_way":
        raise ValueError("the agreement must set output_mode='three_way'")
    schema = resolve_schema(cfg)
    if artifacts.schema is not None and artifacts.schema != schema:
        raise ValueError("schema mismatch")
    real = [query_to_dict(q) for q in queries]
    if not real:
        raise ValueError("queries cannot be empty")
    lanes = querier.agreement.padded_size(len(real))
    padded = pad_batch(real, lanes)
    k = len(artifacts.centroids)
    p = serial._resolve_probes(probes, k)
    guard = responder.guard

    session = create_threeway_client_session()
    public_session = serial.accept_multi_public_session(session.public_context_bytes)
    cluster, match = encode_record_vectors(padded, schema)
    standardized = (cluster - artifacts.scaler_mean) / artifacts.scaler_scale
    first_layout = make_slot_tile_layout(lanes)
    second_layout = make_slot_tile_layout(lanes * p)
    round1_blobs = list(batched._encrypt_features(standardized, session.secret_context, first_layout))
    record = querier.authorize_round1(case_ref=case_ref, legal_basis=legal_basis, purpose=purpose,
                                      queries=padded, real_lanes=len(real),
                                      context_id=session.context_id,
                                      payload_digest=stream_digest(round1_blobs, D_ROUND1))

    def compute1(blobs, principal):
        stream = batched.FeatureStream(session.context_id, first_layout, schema.cluster_dim, blobs)
        return hardened_compare_batch_centroids(stream, artifacts.centroids, public_session,
                                                guard=guard, principal=principal, probes=p,
                                                shuffle_groups=shuffle_groups)

    response1, ticket_id, receipt1 = responder.round1(record.authorization, iter(round1_blobs), compute1)
    responder.record_cosignature(record.request_id, querier.accept_receipt(
        receipt1, round_=1, response_digest=stream_digest(response1, D_RESPONSE1)))
    masked = batched._decrypt_tiles(response1, session.secret_context, first_layout, k)
    order = np.argsort(masked, axis=1)[:, ::-1][:, :p]
    selector_matrix = np.zeros((lanes * p, k))
    selector_matrix[np.arange(lanes * p), order.reshape(-1)] = 1.0
    select_blobs = list(batched._encrypt_features(selector_matrix, session.secret_context, second_layout))
    match_blobs = list(batched._encrypt_features(np.repeat(pad_unit_norm(match), p, axis=0),
                                                 session.secret_context, second_layout))
    auth2 = querier.authorize_round2(record.request_id, ticket_id=ticket_id, probes=p,
                                     match_digest=stream_digest(match_blobs, D_ROUND2_MATCH),
                                     selector_digest=stream_digest(select_blobs, D_ROUND2_SELECT))
    b_state = {}

    def compute2(match_stream, selector_stream, principal, ticket):
        second = batched.FeatureStream(session.context_id, second_layout, schema.match_dim + 1,
                                       match_stream)
        selectors = batched.FeatureStream(session.context_id, second_layout, k, selector_stream)
        shares, b_state["garbler"] = threeway_round2(
            second, selectors, artifacts.cluster_matrix, public_session, guard=guard,
            principal=principal, ticket_id=ticket, probes=p, thresholds=thresholds)
        return shares

    response2, receipt2 = responder.round2(auth2, iter(match_blobs), iter(select_blobs), compute2,
                                           ticket_id=ticket_id)
    responder.record_cosignature(record.request_id, querier.accept_receipt(
        receipt2, round_=2, response_digest=stream_digest(response2, D_RESPONSE2)))

    # B garbles and commits to the comparison before A sees any table.
    nonce = comparison_nonce(session.context_id, ticket_id)
    b_side = ComparisonGarbler(b_state.pop("garbler"), nonce)
    batch, escrow = b_side.garble()
    garbled_digest = stream_digest(batch.payload(), D_GARBLED)
    responder.comparison(record.request_id, garbled_digest=garbled_digest, hit_digests=escrow.hit,
                         gray_digests=escrow.gray, ok_digest=escrow.ok,
                         thresholds_micro=thresholds.micro())
    del escrow

    a_values, c_values = decrypt_shares(response2, session.secret_context, second_layout,
                                        artifacts.max_size)
    a_side = ComparisonEvaluator(a_values, c_values, nonce)
    del a_values, c_values, masked
    outcome, sizes = run_comparison(b_side, a_side, batch)
    completion = querier.complete_comparison(record.request_id, ok=outcome.ok,
                                             ok_label=outcome.ok_label if outcome.ok else None)
    receipt3 = responder.complete(completion)
    responder.record_cosignature(record.request_id, querier.accept_receipt(
        receipt3, round_=3, response_digest=stream_digest(batch.payload(), D_GARBLED)))

    runs, tokens = [], []
    for lane in range(len(real)):                        # dummy lanes are dropped here
        runs.append(ThreeWayRun(outcome.bucket(lane), tuple(map(int, order[lane]))))
        proof = outcome.proof(lane)
        tokens.append(None if proof is None else
                      BucketToken(record.request_id, lane, proof[0], proof[1].hex()))
    communication = dict(context_bytes=len(session.public_context_bytes),
                         up1_bytes=sum(map(len, round1_blobs)), down1_bytes=sum(map(len, response1)),
                         up2_bytes=sum(map(len, match_blobs)) + sum(map(len, select_blobs)),
                         down2_bytes=sum(map(len, response2)), **sizes)
    communication["total_bytes"] = sum(communication.values())
    return AccountableThreeWayResult(runs, tokens, not outcome.ok, record,
                                     [receipt1, receipt2, receipt3], communication)


# -------------------------------------------------------- B compliance verifier

class ArtifactHitVerifier:
    """Plaintext re-check against B's own offline snapshot (compliance only).

    ``records`` are B's database records in the order passed to
    ``prepare_party_b_multi_offline``.
    """

    def __init__(self, artifacts: serial.MultiOfflineArtifacts, records: Sequence[Any], *,
                 cfg: Any = None, tau: float | None = None):
        self.artifacts = artifacts
        self.records = list(records)
        self.schema = resolve_schema(cfg)
        self.tau = self.schema.similarity_threshold if tau is None else float(tau)
        self.snapshot_id = snapshot_id_of(artifacts)
        assignments = np.asarray(artifacts.cluster_assignments)
        if len(assignments) != len(self.records):
            raise ValueError("records do not match the snapshot's assignments")
        self._members = [np.flatnonzero(assignments == c) for c in range(len(artifacts.centroids))]

    def _check(self, snapshot_id: str) -> None:
        if snapshot_id != self.snapshot_id:
            raise ValueError("token refers to another database snapshot")

    def record_at(self, snapshot_id: str, cluster: int, column: int) -> str | None:
        self._check(snapshot_id)
        if not 0 <= cluster < len(self._members) or not 0 <= column < len(self._members[cluster]):
            return None
        return f"{cluster}:{column}:{int(self._members[cluster][column])}"

    def recheck(self, snapshot_id: str, query: dict[str, Any], cluster: int, record_key: str,
                probes: int, margin: float) -> bool:
        self._check(snapshot_id)
        c, column, _ = map(int, record_key.split(":"))
        if c != cluster:
            return False
        vectors, match = encode_record_vectors([query], self.schema)
        standardized = (vectors[0] - self.artifacts.scaler_mean) / self.artifacts.scaler_scale
        top = np.argsort(self.artifacts.centroids @ standardized)[::-1][:probes]
        if cluster not in top:
            return False
        return float(self.artifacts.cluster_matrix[cluster, column] @ match[0]) >= self.tau - margin

    def rescore(self, snapshot_id: str, query: dict[str, Any], probes: int, threshold: float,
                margin: float, limit: int) -> list[str]:
        self._check(snapshot_id)
        vectors, match = encode_record_vectors([query], self.schema)
        standardized = (vectors[0] - self.artifacts.scaler_mean) / self.artifacts.scaler_scale
        top = np.argsort(self.artifacts.centroids @ standardized)[::-1][:probes]
        found = []
        for cluster in top:
            size = len(self._members[cluster])
            scores = self.artifacts.cluster_matrix[cluster, :size] @ match[0]
            found += [(float(score), int(cluster), column) for column, score in enumerate(scores)
                      if score >= threshold - margin]
        found.sort(key=lambda item: -item[0])
        return [f"{c}:{col}:{int(self._members[c][col])}" for _, c, col in found[:limit]]

    def fields(self, snapshot_id: str, record_key: str) -> dict[str, str]:
        self._check(snapshot_id)
        index = int(record_key.split(":")[2])
        record = self.records[index]
        values = query_to_dict(record)
        rid = getattr(record, "record_id", None)
        values["record_id"] = rid if rid is not None else f"row-{index}"
        return {key: str(value) for key, value in values.items()}


__all__ = ["AccountableBatchResult", "AccountableThreeWayResult", "ArtifactHitVerifier", "pad_batch",
           "query_to_dict", "run_accountable_batch", "run_accountable_threeway_batch",
           "snapshot_id_of"]
