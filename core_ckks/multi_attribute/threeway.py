"""Three-way output for the hardened batched path: hit / gray zone / miss per lane.

Reference implementation, not for production: see ``twopc/__init__.py`` and
the open items in docs/THREE_WAY_OUTPUT.md.

The hardened protocol (``hardened.py``) lets the querier A decrypt one masked
value ``m * (score - tau) + check`` per Round 2 slot. Its sign is the
decision, but A also sees every slot's magnitude up to the mask, and so learns
which probe and column were close, by how much, and how many records came
near. This module replaces that view with one of three buckets per lane:

* ``hit``   - some probed record scores >= ``tau_hi`` (auto-escalate),
* ``gray``  - no hit, but some record scores >= ``tau_lo`` (human review),
* ``miss``  - nothing reaches ``tau_lo``,

or ``aborted`` for the whole batch if A's comparison inputs fail B's checks.

Pipeline (one extra round trip after Round 2; Rounds 1 and 2 are unchanged
except for the masks):

1. Round 2 runs with unit masks, ``y = score - tau_hi + check``, on a CKKS
   chain with enough room at the bottom level for large additive masks
   (``THREEWAY_COEFF_MOD_BIT_SIZES``).
2. B adds a fresh uniform ``r`` to every real slot (|r| < 2^32 >> |y|) and
   also returns ``c = alpha * y + beta`` (alpha per batch, beta per slot). A
   decrypts ``a = y + r`` and ``c``: both are statistically independent of y.
3. A and B run a small garbled circuit (``twopc.bucket``): B garbles, A gets
   its input labels by OT. The circuit unmasks y, checks A's inputs (range and
   MAC), compares with both thresholds and ORs over the lane's slots. A
   learns three bits per lane plus an ``ok`` bit and holds output labels it
   can show compliance later; B learns nothing.

The circuit's work and messages depend only on the public batch shape, never
on the outcome. See docs/THREE_WAY_OUTPUT.md for the security argument,
costs and what remains open.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Callable

import numpy as np
import tenseal as ts

from ckks.tiling import make_slot_tile_layout
from config.params import THREEWAY_COEFF_MOD_BIT_SIZES
from hardening.guard import QueryGuard
from hardening.masking import pad_unit_norm
from twopc.bucket import (BucketGarbler, BucketOutcome, BucketParams, EscrowLabels, GarbledBatch,
                          evaluate, evaluator_choice_bits)
from twopc.ot import OTReceiver, OTSender

from . import batched_protocol as batched
from . import protocol as serial
from .encoder import encode_record_vectors
from .hardened import hardened_compare_batch_centroids, hardened_round2_tiles
from .schema import resolve_schema

BUCKETS = ("hit", "gray", "miss")


@dataclass(frozen=True)
class ThreeWayThresholds:
    """``tau_lo <= tau_hi``; ``tau_lo == tau_hi`` gives plain hit / miss."""

    tau_lo: float
    tau_hi: float

    def __post_init__(self):
        lo, hi = float(self.tau_lo), float(self.tau_hi)
        if not (np.isfinite(lo) and np.isfinite(hi) and 0 < lo <= hi <= 1):
            raise ValueError("thresholds must satisfy 0 < tau_lo <= tau_hi <= 1")
        object.__setattr__(self, "tau_lo", lo)
        object.__setattr__(self, "tau_hi", hi)

    @property
    def gap(self) -> float:
        return self.tau_hi - self.tau_lo

    def micro(self) -> dict[str, int]:
        """Integer form for logs and signed messages (they refuse floats)."""
        return {"tau_lo_micro": int(round(self.tau_lo * 1e6)),
                "tau_hi_micro": int(round(self.tau_hi * 1e6))}

    def bucket_of(self, score: float) -> str:
        return "hit" if score >= self.tau_hi else "gray" if score >= self.tau_lo else "miss"


def create_threeway_client_session() -> serial.MultiClientSession:
    """A: fresh CKKS key on the chain that can carry the additive masks."""
    return serial.create_multi_client_session(THREEWAY_COEFF_MOD_BIT_SIZES)


def comparison_nonce(context_id: str, ticket_id: str) -> bytes:
    """Binds the OT/GC session to this batch's key and ticket."""
    return hashlib.sha256(b"pfm.threeway.nonce.v1\x00" + context_id.encode("ascii") + b"\x00"
                          + ticket_id.encode("ascii")).digest()[:16]


def _times_int(vector: ts.CKKSVector, factor: int) -> ts.CKKSVector:
    """``factor * vector`` by double-and-add: ciphertext additions only, no level."""
    if factor <= 0:
        raise ValueError("factor must be positive")
    result, addend = None, vector
    while factor:
        if factor & 1:
            result = addend if result is None else result + addend
        factor >>= 1
        if factor:
            addend = addend + addend
    return result


# ----------------------------------------------------------------- B: Round 2

def threeway_round2(request: batched.FeatureStream, selectors: batched.FeatureStream,
                    cluster_matrix: np.ndarray, session: serial.MultiPublicSession, *,
                    guard: QueryGuard, principal: str, ticket_id: str, probes: int,
                    thresholds: ThreeWayThresholds, params: BucketParams = BucketParams(),
                    progress: Callable | None = None) -> tuple[list[bytes], BucketGarbler]:
    """B: Round 2 with additive masks. Returns ``(a tiles + c tiles, garbler state)``.

    The garbler state holds r, beta, alpha until ``garble()`` is called and is
    kept by B only.
    """

    matrix = np.asarray(cluster_matrix, dtype=np.float64)
    k, max_size, _ = matrix.shape
    y_tiles = hardened_round2_tiles(request, selectors, matrix, session, guard=guard,
                                    principal=principal, ticket_id=ticket_id, probes=probes,
                                    tau=thresholds.tau_hi, unit_mask=True, progress=progress)
    rows, width = request.layout.batch_size, request.layout.tile_width
    lanes = rows // probes
    garbler = BucketGarbler(lanes, probes * max_size, gap=thresholds.gap, params=params)
    r, beta, alpha = garbler.mask_values()            # slot order (lane, probe, column)
    r, beta = r.reshape(rows, max_size), beta.reshape(rows, max_size)
    a_out, c_out = [], []
    for tile, y in enumerate(y_tiles):
        start = tile * width
        valid = min(width, max_size - start)
        r_plain, b_plain = np.zeros((rows, width)), np.zeros((rows, width))
        r_plain[:, :valid] = r[:, start:start + valid]
        b_plain[:, :valid] = beta[:, start:start + valid]
        # Slots past max_size are padding and are not compared, but A can still
        # decrypt them. Unmasked, the c tile would show alpha * (check - tau_hi)
        # there, i.e. the MAC key. Give them fresh masks of the same size.
        if valid < width:
            pad_r, pad_b = garbler.filler_masks(rows * (width - valid))
            r_plain[:, valid:] = pad_r.reshape(rows, width - valid)
            b_plain[:, valid:] = pad_b.reshape(rows, width - valid)
        a_out.append((y + r_plain.reshape(-1).tolist()).serialize())
        c_out.append((_times_int(y, alpha) + b_plain.reshape(-1).tolist()).serialize())
    del r, beta, alpha
    return a_out + c_out, garbler


def decrypt_shares(blobs: list[bytes], context: ts.Context, layout, max_size: int):
    """A: decrypt ``a`` and ``c`` in comparison slot order (lane, probe, column)."""
    half = len(blobs) // 2
    if len(blobs) % 2:
        raise ValueError("expected a and c tiles")
    a = batched._decrypt_tiles(blobs[:half], context, layout, max_size)
    c = batched._decrypt_tiles(blobs[half:], context, layout, max_size)
    return a.reshape(-1), c.reshape(-1)


# --------------------------------------------------------- Round 3: comparison

class ComparisonGarbler:
    """B's side of the comparison. Message order mirrors ``ComparisonEvaluator``."""

    def __init__(self, garbler: BucketGarbler, nonce: bytes):
        self.garbler = garbler
        self.ot = OTSender(nonce)
        self.batch: GarbledBatch | None = None
        self.escrow: EscrowLabels | None = None

    def garble(self) -> tuple[GarbledBatch, EscrowLabels]:
        self.batch, self.escrow = self.garbler.garble()
        return self.batch, self.escrow

    def base(self, s_value: int) -> list[int]:
        return self.ot.base_respond(s_value)

    def challenge(self, u_packed: np.ndarray) -> bytes:
        return self.ot.challenge(u_packed, self.garbler.input_bits)

    def deliver(self, proof: tuple[int, int]):
        self.ot.verify(proof)                       # raises OTError: abort, nothing sent
        m0, m1 = self.garbler.ot_messages()
        return self.ot.send(m0, m1)


class ComparisonEvaluator:
    """A's side: holds the decrypted shares, ends with a ``BucketOutcome``."""

    def __init__(self, a_values: np.ndarray, c_values: np.ndarray, nonce: bytes,
                 params: BucketParams = BucketParams()):
        self.params = params
        self._choices = evaluator_choice_bits(a_values, c_values, params)
        self.ot = OTReceiver(nonce)

    def start(self) -> int:
        return self.ot.base_start()

    def extend(self, responses: list[int]) -> np.ndarray:
        self.ot.base_finish(responses)
        return self.ot.extend(self._choices)

    def prove(self, seed: bytes) -> tuple[int, int]:
        return self.ot.prove(seed)

    def finish(self, batch: GarbledBatch, key: bytes, y0: np.ndarray, y1: np.ndarray) -> BucketOutcome:
        labels = self.ot.receive(key, y0, y1)
        self._choices = None
        return evaluate(batch, labels, self.params)


def _element_bytes(values) -> int:
    return sum((int(v).bit_length() + 7) // 8 for v in values)


def run_comparison(garbler: ComparisonGarbler, evaluator: ComparisonEvaluator,
                   batch: GarbledBatch | None = None) -> tuple[BucketOutcome, dict[str, int]]:
    """Drive the comparison messages in-process; returns outcome and byte counts."""
    if batch is None:
        batch, _ = garbler.garble()
    s_value = evaluator.start()
    responses = garbler.base(s_value)
    u_packed = evaluator.extend(responses)
    seed = garbler.challenge(u_packed)
    proof = evaluator.prove(seed)
    key, y0, y1 = garbler.deliver(proof)
    outcome = evaluator.finish(batch, key, y0, y1)
    sizes = dict(ot_base_bytes=384 + 384 * len(responses), garbled_bytes=batch.nbytes,
                 ot_extension_bytes=u_packed.nbytes + len(seed) + 32 + y0.nbytes + y1.nbytes + len(key))
    return outcome, sizes


# ------------------------------------------------------------- in-process run

@dataclass
class ThreeWayRun:
    bucket: str                                  # hit / gray / miss / aborted
    probed_positions: tuple[int, ...]
    proof: tuple[str, bytes] | None = field(default=None, repr=False)


def run_threeway_batch(queries, *, artifacts: serial.MultiOfflineArtifacts, guard: QueryGuard,
                       principal: str, thresholds: ThreeWayThresholds, cfg: Any = None,
                       probes: int = 3, shuffle_groups: int | None = None,
                       params: BucketParams = BucketParams(),
                       progress: Callable | None = None) -> dict[str, Any]:
    """Both parties in one process, for tests and benchmarks (like the hardened runner)."""

    start = perf_counter()
    schema = resolve_schema(cfg)
    if artifacts.schema is not None and artifacts.schema != schema:
        raise ValueError("schema mismatch")
    queries = list(queries)
    if not queries:
        raise ValueError("queries cannot be empty")
    k = len(artifacts.centroids)
    p = serial._resolve_probes(probes, k)
    first_layout = make_slot_tile_layout(len(queries))
    second_layout = make_slot_tile_layout(len(queries) * p)
    session = create_threeway_client_session()
    public_session = serial.accept_multi_public_session(session.public_context_bytes)
    comm = dict(context_bytes=len(session.public_context_bytes), up1_bytes=0, down1_bytes=0,
                up2_bytes=0, down2_bytes=0)
    cluster, match = encode_record_vectors(queries, schema)
    standardized = (cluster - artifacts.scaler_mean) / artifacts.scaler_scale

    def stream(matrix, layout, direction):
        for blob in batched._encrypt_features(matrix, session.secret_context, layout):
            comm[direction] += len(blob)
            yield blob

    first = batched.FeatureStream(session.context_id, first_layout, schema.cluster_dim,
                                  stream(standardized, first_layout, "up1_bytes"))
    response, ticket_id = hardened_compare_batch_centroids(
        first, artifacts.centroids, public_session, guard=guard, principal=principal, probes=p,
        shuffle_groups=shuffle_groups, progress=progress)
    comm["down1_bytes"] = sum(map(len, response))
    first_done = perf_counter()
    masked = batched._decrypt_tiles(response, session.secret_context, first_layout, k)
    order = np.argsort(masked, axis=1)[:, ::-1][:, :p]
    selector_matrix = np.zeros((len(queries) * p, k))
    selector_matrix[np.arange(len(selector_matrix)), order.reshape(-1)] = 1.0
    selectors = batched.FeatureStream(session.context_id, second_layout, k,
                                      stream(selector_matrix, second_layout, "up2_bytes"))
    second = batched.FeatureStream(session.context_id, second_layout, schema.match_dim + 1,
                                   stream(np.repeat(pad_unit_norm(match), p, axis=0), second_layout,
                                          "up2_bytes"))
    shares, garbler = threeway_round2(second, selectors, artifacts.cluster_matrix, public_session,
                                      guard=guard, principal=principal, ticket_id=ticket_id,
                                      probes=p, thresholds=thresholds, params=params,
                                      progress=progress)
    comm["down2_bytes"] = sum(map(len, shares))
    second_done = perf_counter()
    a_values, c_values = decrypt_shares(shares, session.secret_context, second_layout,
                                        artifacts.max_size)
    nonce = comparison_nonce(session.context_id, ticket_id)
    b_side = ComparisonGarbler(garbler, nonce)
    a_side = ComparisonEvaluator(a_values, c_values, nonce, params)
    del a_values, c_values
    garble_start = perf_counter()
    batch, _ = b_side.garble()
    garble_done = perf_counter()
    outcome, sizes = run_comparison(b_side, a_side, batch)
    comm.update(sizes)
    comm["total_bytes"] = sum(v for key, v in comm.items() if key != "context_bytes") + comm["context_bytes"]
    finished = perf_counter()
    runs = [ThreeWayRun(outcome.bucket(i), tuple(map(int, order[i])), outcome.proof(i))
            for i in range(len(queries))]
    return dict(runs=runs, outcome=outcome, communication=comm,
                timings=dict(round1_seconds=first_done - start,
                             round2_seconds=second_done - first_done,
                             garble_seconds=garble_done - garble_start,
                             comparison_seconds=finished - garble_done,
                             total_seconds=finished - start),
                circuit=dict(and_gates=garbler.and_gates, slots=garbler.n,
                             and_per_slot=garbler.and_gates / garbler.n))


__all__ = ["BUCKETS", "ComparisonEvaluator", "ComparisonGarbler", "ThreeWayRun",
           "ThreeWayThresholds", "comparison_nonce", "create_threeway_client_session",
           "decrypt_shares", "run_comparison", "run_threeway_batch", "threeway_round2"]
