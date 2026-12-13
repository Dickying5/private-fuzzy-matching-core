"""Querier-hardened two-round multi-attribute protocol (serial and batched).

Same matching semantics as ``protocol.py`` / ``batched_protocol.py``; what
changes is what a *dishonest* querier (Party A) can extract. See
docs/QUERIER_HARDENING.md for the full argument and the residual leakage.

Changes against the legacy path:

1. Round 1 returns rank-only scores. For every query (every batched lane) B
   draws a fresh centroid permutation and a positive affine map, so A decrypts
   ``a * <q, c_perm[j]> + b`` at position ``j``. Top-p positions are exactly
   the legacy top-p clusters, but A no longer learns raw centroid
   similarities, and positions from different queries cannot be aligned.
   A therefore also no longer learns cluster IDs.
2. Round 2 selectors are one-hot over *positions*; B maps positions back to
   clusters with the permutation it kept in the Round 1 ticket. In the serial
   path this is free (rows are re-ordered); in the batched path every lane has
   its own permutation, so the sparse cluster-skipping of the legacy kernel is
   replaced by a dense per-position loop (cost: k ct-pt products per feature
   and tile, see ``hardened_batch_cost``).
3. Round 2 outputs carry validity-check terms (fresh random weight per output
   slot): selector entries must be 0/1 and sum to 1, and the match query must
   have unit norm after A appends a slack coordinate. Honest inputs make those
   terms CKKS noise; amplified or non-one-hot inputs turn every output into
   noise of random sign.
4. Every request goes through a ``QueryGuard``: per-principal budget, probe
   cap, single-use Round 1 -> Round 2 ticket, hash-chained audit log.

Not achieved (needs ZK proofs or malicious-secure 2PC; see the design note):
proof that a query is the encoding of a real record, and protection against
many *valid-looking* queries chosen adaptively. The budget is the control
for the latter.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Callable

import numpy as np
import tenseal as ts

from ckks.keys import encrypt
from ckks.tiling import make_slot_tile_layout
from config.params import MULTI_ATTRIBUTE_DECRYPT_EPS, RANDOM_MASK_MAX, RANDOM_MASK_MIN
from hardening.guard import GuardError, QueryGuard
from hardening.masking import RankMask, check_masks, pad_unit_norm, sample_rank_mask

from . import batched_protocol as batched
from . import protocol as serial
from .encoder import encode_record_vectors
from .schema import resolve_schema


# --------------------------------------------------------------------- serial

@dataclass(frozen=True)
class HardenedFirstRoundResponse:
    ticket_id: str
    masked_scores: tuple[bytes, ...]  # position order; one encrypted scalar each


@dataclass
class HardenedPartyAState:
    secret_context: ts.Context = field(repr=False)
    encrypted_match_query: ts.CKKSVector = field(repr=False)
    context_id: str = ""


@dataclass(frozen=True)
class HardenedSecondRoundRequest:
    ticket_id: str
    encrypted_match_query: bytes            # match_dim + 1 slots (unit norm)
    encrypted_selectors: tuple[bytes, ...]  # one-hot over k positions, per probe
    context_id: str


@dataclass
class HardenedRun:
    catch: bool
    checked_columns: int
    probed_positions: tuple[int, ...]
    first_positive_probe: int | None
    first_positive_column: int | None
    communication: dict[str, int] = field(default_factory=dict)


def _require_bound_session(public_session: Any) -> None:
    if not isinstance(public_session, serial.MultiPublicSession):
        raise ValueError("hardened path needs a bound MultiPublicSession (context_id binding)")


def hardened_prepare_query(query: Any, artifacts: serial.MultiOfflineArtifacts, *,
                           cfg: Any = None, session: serial.MultiClientSession):
    """A: encrypt the standardized cluster vector and the unit-norm padded match vector."""

    schema = resolve_schema(cfg)
    if artifacts.schema is not None and artifacts.schema != schema:
        raise ValueError("schema mismatch between Party A query and Party B artifacts")
    if not session.secret_context.is_private():
        raise ValueError("Party A session must contain a secret key")
    cluster, match = encode_record_vectors([query], schema)
    standardized = (cluster[0] - artifacts.scaler_mean) / artifacts.scaler_scale
    enc_cluster = encrypt(standardized, session.secret_context)
    enc_match = encrypt(pad_unit_norm(match[0]), session.secret_context)
    return (serial.MultiFirstRoundRequest(b"", enc_cluster.serialize(), session.context_id),
            HardenedPartyAState(session.secret_context, enc_match, session.context_id))


def hardened_compare_to_centroids(request: serial.MultiFirstRoundRequest,
                                  centroids: np.ndarray, *,
                                  public_session: serial.MultiPublicSession,
                                  guard: QueryGuard, principal: str,
                                  probes: int) -> HardenedFirstRoundResponse:
    """B: rank-only Round 1 for one query; charges one query to ``principal``."""

    _require_bound_session(public_session)
    matrix = np.asarray(centroids, dtype=np.float64)
    if matrix.ndim != 2 or not matrix.size or not np.isfinite(matrix).all():
        raise ValueError("centroids must be a nonempty finite matrix")
    ctx = serial._request_context(public_session, request.context_id)
    enc_query = serial._load_cipher(request.encrypted_cluster_query, ctx)
    if enc_query.size() != matrix.shape[1]:
        raise ValueError("query dim does not match centroid dim")
    mask = sample_rank_mask(matrix.shape[0])
    ticket = guard.admit_round1(principal, request.context_id, 1, secret=(mask,), max_probes=probes)
    out = []
    for cluster in mask.perm:
        # Fold a into the plaintext: a second plaintext multiply after the
        # ct-pt product would exceed the modulus chain.
        value = (enc_query * (mask.scale * matrix[cluster]).tolist()).sum() + [mask.shift]
        out.append(value.serialize())
    return HardenedFirstRoundResponse(ticket.ticket_id, tuple(out))


def hardened_choose_positions(response: HardenedFirstRoundResponse,
                              state: HardenedPartyAState, *, probes: int):
    """A: decrypt masked scores and select the top-``probes`` positions."""

    scores = serial._decrypt_centroid_scores(list(response.masked_scores),
                                             serial.MultiPartyAState(state.secret_context, None))
    p = serial._resolve_probes(probes, scores.size)
    positions = tuple(int(j) for j in np.argsort(scores)[::-1][:p])
    selectors = []
    for position in positions:
        one_hot = np.zeros(scores.size)
        one_hot[position] = 1.0
        selectors.append(encrypt(one_hot, state.secret_context).serialize())
    return HardenedSecondRoundRequest(response.ticket_id, state.encrypted_match_query.serialize(),
                                      tuple(selectors), state.context_id), positions


def hardened_column_matching(cluster_matrix: np.ndarray, request: HardenedSecondRoundRequest, *,
                             public_session: serial.MultiPublicSession, guard: QueryGuard,
                             principal: str, tau: float):
    """B: returns an iterator of ``(probe, column, ciphertext)`` with check terms added.

    The ticket is redeemed and inputs are validated when this is called, not
    when the iterator is first advanced. Every probe scans all ``max_size``
    columns (no secret-dependent stop on B).
    """

    _require_bound_session(public_session)
    matrix = np.asarray(cluster_matrix, dtype=np.float64)
    if matrix.ndim != 3 or not np.isfinite(matrix).all():
        raise ValueError("cluster_matrix must be a finite 3-D array")
    if not np.isfinite(tau) or not 0 < tau <= 1:
        raise ValueError("tau must be finite and in (0, 1]")
    k, max_size, d = matrix.shape
    selectors = tuple(request.encrypted_selectors)
    if not selectors:
        raise ValueError("at least one selector is required")
    ticket = guard.redeem_round2(principal, request.ticket_id, request.context_id,
                                 lanes=1, probes=len(selectors))
    (mask,) = ticket.secret
    ctx = serial._request_context(public_session, request.context_id)
    enc_query = serial._load_cipher(request.encrypted_match_query, ctx)
    if enc_query.size() != d + 1:
        raise ValueError("hardened match query must carry match_dim + 1 slots")
    # Compute the norm term BEFORE the query takes part in a deeper product:
    # TenSEAL mod-switches a lower-level operand in place.
    norm_dev = (enc_query * enc_query).sum() + [-1.0]
    # Position j holds cluster perm[j]; slack column is zero on B's side.
    by_position = np.concatenate([matrix[mask.perm], np.zeros((k, max_size, 1))], axis=2)
    loaded = []
    for blob in selectors:
        enc_selector = serial._load_cipher(blob, ctx)
        if enc_selector.size() != k:
            raise ValueError(f"selector dim {enc_selector.size()} != k={k}")
        binary = enc_selector * (enc_selector + [-1.0] * k)   # s_c (s_c - 1), level 1
        total = enc_selector.sum() + [-1.0]
        loaded.append((enc_selector, binary, total * total))

    def scan():
        for probe, (enc_selector, binary, sum_dev) in enumerate(loaded):
            for column in range(max_size):
                m = serial._RNG.uniform(RANDOM_MASK_MIN, RANDOM_MASK_MAX)
                candidate = enc_selector.matmul((m * by_position[:, column, :]).tolist())
                score = candidate.dot(enc_query)
                r = check_masks(k + 2)
                check = ((binary * r[:k].tolist()).sum() + sum_dev * [float(r[k])]
                         + norm_dev * [float(r[k + 1])])
                yield probe, column, (score + check + [-m * float(tau)]).serialize()

    # Admission and input checks above run eagerly; only the scan is lazy.
    return scan()


def run_hardened_multi_attribute_protocol(query: Any, *, artifacts: serial.MultiOfflineArtifacts,
                                          guard: QueryGuard, principal: str, cfg: Any = None,
                                          probes: int = 1, tau: float | None = None,
                                          eps: float = MULTI_ATTRIBUTE_DECRYPT_EPS,
                                          session: serial.MultiClientSession | None = None,
                                          public_session: serial.MultiPublicSession | None = None,
                                          early_stop: bool = True) -> HardenedRun:
    schema = resolve_schema(cfg)
    if (session is None) != (public_session is None):
        raise ValueError("provide both client and public sessions, or neither")
    communication = dict(context_bytes=0)
    if session is None:
        session = serial.create_multi_client_session()
        public_session = serial.accept_multi_public_session(session.public_context_bytes)
        communication["context_bytes"] = len(session.public_context_bytes)
    first, state = hardened_prepare_query(query, artifacts, cfg=schema, session=session)
    response = hardened_compare_to_centroids(first, artifacts.centroids, public_session=public_session,
                                             guard=guard, principal=principal, probes=probes)
    second, positions = hardened_choose_positions(response, state, probes=probes)
    stream = hardened_column_matching(artifacts.cluster_matrix, second, public_session=public_session,
                                      guard=guard, principal=principal,
                                      tau=schema.similarity_threshold if tau is None else tau)
    communication.update(
        up1_bytes=communication["context_bytes"] + len(first.encrypted_cluster_query),
        down1_bytes=sum(map(len, response.masked_scores)),
        up2_bytes=len(second.encrypted_match_query) + sum(map(len, second.encrypted_selectors)),
        down2_bytes=0)

    def counted():
        for probe, column, blob in stream:
            communication["down2_bytes"] += len(blob)
            yield probe, column, blob
    try:
        catch, checked, column, probe = serial.decrypt_multi_probe(
            counted(), serial.MultiPartyAState(state.secret_context, None), eps=eps,
            early_stop=early_stop)
    finally:
        stream.close()
    communication["total_bytes"] = sum(communication[key] for key in
                                        ("up1_bytes", "down1_bytes", "up2_bytes", "down2_bytes"))
    return HardenedRun(catch, checked, positions, probe, column, communication)


# -------------------------------------------------------------------- batched

def _lane_masks(k: int, lanes: int, shuffle_groups: int | None) -> list[RankMask]:
    if shuffle_groups is None:
        return [sample_rank_mask(k) for _ in range(lanes)]
    if isinstance(shuffle_groups, bool) or not isinstance(shuffle_groups, int) or shuffle_groups <= 0:
        raise ValueError("shuffle_groups must be a positive int or None")
    groups = min(shuffle_groups, lanes)
    shared = [sample_rank_mask(k).perm for _ in range(groups)]
    out = []
    for lane in range(lanes):
        own = sample_rank_mask(k)                     # fresh affine map per lane
        out.append(RankMask(shared[lane * groups // lanes], own.scale, own.shift))
    return out


def hardened_compare_batch_centroids(request: batched.FeatureStream, centroids: np.ndarray,
                                     session: serial.MultiPublicSession, *, guard: QueryGuard,
                                     principal: str, probes: int,
                                     shuffle_groups: int | None = None,
                                     progress: Callable | None = None) -> tuple[list[bytes], str]:
    """B: rank-only Round 1 for a batch.

    Every lane gets its own affine map. ``shuffle_groups`` is B's policy, not
    the querier's choice: ``None`` (default) gives every lane its own
    permutation; ``G`` splits the lanes into G contiguous groups that share one
    permutation per group. Fewer groups let Round 2 skip more empty database
    blocks (faster) but let a querier line up the answers of lanes in the same
    group; see docs/QUERIER_HARDENING.md section 3.4.
    """

    matrix = np.asarray(centroids, dtype=np.float64)
    if matrix.ndim != 2 or not matrix.size or not np.isfinite(matrix).all():
        raise ValueError("centroids must be a nonempty finite matrix")
    batched._validate_layout(request.layout)
    k, d = matrix.shape
    m, width = request.layout.batch_size, request.layout.tile_width
    if request.feature_count != d:
        raise ValueError("feature count mismatch")
    serial._request_context(session, request.context_id)
    masks = _lane_masks(k, m, shuffle_groups)
    ticket = guard.admit_round1(principal, request.context_id, m, secret=tuple(masks),
                                max_probes=probes)
    perms = np.stack([mask.perm for mask in masks])           # (m, k)
    scales = np.asarray([mask.scale for mask in masks])[:, None]
    shifts = np.asarray([mask.shift for mask in masks])[:, None]
    tiles = (k + width - 1) // width
    acc = [None] * tiles
    for f, query in enumerate(batched._load_features(request, session, d)):
        by_lane = scales * matrix[:, f][perms]                 # (m, k): lane q, position j
        for tile in range(tiles):
            start = tile * width
            valid = min(width, k - start)
            values = np.zeros((m, width))
            values[:, :valid] = by_lane[:, start:start + valid]
            if not np.any(values):
                continue
            term = query * values.reshape(-1).tolist()
            acc[tile] = term if acc[tile] is None else acc[tile] + term
        batched._report(progress, "hardened_round1_features", f + 1, d)
    out = []
    for value in acc:
        shift = np.broadcast_to(shifts, (m, width)).reshape(-1).tolist()
        out.append((ts.ckks_vector(session.context, shift) if value is None else value + shift).serialize())
    return out, ticket.ticket_id


def hardened_batch_cost(artifacts: serial.MultiOfflineArtifacts, batch_size: int, probes: int) -> dict:
    """Exact upper-bound operation counts of the hardened batched kernel."""

    k, max_size, d = artifacts.cluster_matrix.shape
    second = make_slot_tile_layout(batch_size * probes)
    tiles = (max_size + second.tile_width - 1) // second.tile_width
    return dict(backend="hardened-dense-position-simd-v1", k=k, match_dim=d, round2_tiles=tiles,
                round2_ct_pt_upper_bound=k * d * tiles, round2_ct_ct=d * tiles + (d + 1) + k + 1,
                check_ct_pt=(k + 2) * tiles)


def hardened_match_batch(request: batched.FeatureStream, selectors: batched.FeatureStream,
                         cluster_matrix: np.ndarray, session: serial.MultiPublicSession, *,
                         guard: QueryGuard, principal: str, ticket_id: str, probes: int,
                         tau: float, progress: Callable | None = None) -> list[bytes]:
    """B: Round 2 for a batch. ``request`` carries match_dim + 1 features (slack last)."""

    return [value.serialize() for value in hardened_round2_tiles(
        request, selectors, cluster_matrix, session, guard=guard, principal=principal,
        ticket_id=ticket_id, probes=probes, tau=tau, progress=progress)]


def hardened_round2_tiles(request: batched.FeatureStream, selectors: batched.FeatureStream,
                          cluster_matrix: np.ndarray, session: serial.MultiPublicSession, *,
                          guard: QueryGuard, principal: str, ticket_id: str, probes: int,
                          tau: float, unit_mask: bool = False,
                          progress: Callable | None = None) -> list[ts.CKKSVector]:
    """Round 2 kernel, returning ciphertexts (one per column tile).

    Slot (row, column) holds ``m * (score - tau) + check``. ``unit_mask=True``
    sets every ``m`` to 1, for callers that hide the value with an additive
    mask and a secure comparison instead (``threeway.py``).
    """

    if not np.isfinite(tau) or not 0 < tau <= 1:
        raise ValueError("tau must be finite and in (0, 1]")
    matrix = np.asarray(cluster_matrix, dtype=np.float64)
    if matrix.ndim != 3 or min(matrix.shape) <= 0 or not np.isfinite(matrix).all():
        raise ValueError("invalid cluster matrix")
    k, max_size, d = matrix.shape
    if request.layout != selectors.layout or request.context_id != selectors.context_id:
        raise ValueError("query/selector layout or context mismatch")
    rows = request.layout.batch_size
    lanes = rows // probes if isinstance(probes, int) and probes > 0 and rows % probes == 0 else -1
    ticket = guard.redeem_round2(principal, ticket_id, request.context_id, lanes=lanes, probes=probes)
    perms = np.repeat(np.stack([mask.perm for mask in ticket.secret]), probes, axis=0)  # (rows, k)
    width, active = request.layout.tile_width, request.layout.active_slots
    tiles = (max_size + width - 1) // width

    sels = list(batched._load_features(selectors, session, k))
    binary = [s * (s + [-1.0] * active) for s in sels]
    total = sels[0] + [-1.0] * active
    for s in sels[1:]:
        total = total + s
    sum_dev = total * total

    if unit_mask:
        masks = [np.ones((rows, width)) for _ in range(tiles)]
    else:
        masks = [np.fromiter((serial._RNG.uniform(RANDOM_MASK_MIN, RANDOM_MASK_MAX)
                              for _ in range(rows * width)), dtype=np.float64).reshape(rows, width)
                 for _ in range(tiles)]
    scores = [None] * tiles
    norm_sq = None
    for f, query in enumerate(batched._load_features(request, session, d + 1)):
        square = query * query   # before the in-place mod switch below
        norm_sq = square if norm_sq is None else norm_sq + square
        if f == d:
            break                # slack feature: norm only
        for tile in range(tiles):
            start = tile * width
            valid = min(width, max_size - start)
            column_block = matrix[:, start:start + valid, f]          # (k, valid)
            nonzero = column_block.any(axis=1)                         # per cluster
            if not nonzero.any():
                continue          # public database sparsity only
            # Position j is needed iff some lane's cluster at j has data here.
            # Fewer shuffle groups -> fewer distinct clusters per position.
            needed = np.flatnonzero(nonzero[perms].any(axis=0))
            candidate = None
            plain = np.zeros((rows, width))
            for position in needed:
                plain[:, :valid] = column_block[perms[:, position]] * masks[tile][:, :valid]
                term = sels[position] * plain.reshape(-1).tolist()
                candidate = term if candidate is None else candidate + term
            if candidate is None:
                continue
            term = candidate * query
            scores[tile] = term if scores[tile] is None else scores[tile] + term
        batched._report(progress, "hardened_round2_features", f + 1, d + 1)
    norm_dev = norm_sq + [-1.0] * active
    output = []
    for tile in range(tiles):
        r = check_masks((k + 2) * active).reshape(k + 2, active)
        check = sum_dev * r[k].tolist() + norm_dev * r[k + 1].tolist()
        for position in range(k):
            check = check + binary[position] * r[position].tolist()
        value = check if scores[tile] is None else scores[tile] + check
        value = value + (-float(tau) * masks[tile]).reshape(-1).tolist()
        output.append(value)
    return output


def run_hardened_multi_attribute_batch(queries, *, artifacts: serial.MultiOfflineArtifacts,
                                       guard: QueryGuard, principal: str, cfg: Any = None,
                                       probes: int = 3, tau: float | None = None,
                                       eps: float = MULTI_ATTRIBUTE_DECRYPT_EPS,
                                       session: serial.MultiClientSession | None = None,
                                       public_session: serial.MultiPublicSession | None = None,
                                       shuffle_groups: int | None = None,
                                       progress: Callable | None = None):
    start = perf_counter()
    schema = resolve_schema(cfg)
    if artifacts.schema is not None and artifacts.schema != schema:
        raise ValueError("schema mismatch")
    queries = list(queries)
    if not queries:
        raise ValueError("queries cannot be empty")
    threshold = schema.similarity_threshold if tau is None else tau
    k = len(artifacts.centroids)
    p = serial._resolve_probes(probes, k)
    first_layout = make_slot_tile_layout(len(queries))
    second_layout = make_slot_tile_layout(len(queries) * p)
    if (session is None) != (public_session is None):
        raise ValueError("provide both client and public sessions, or neither")
    communication = dict(context_bytes=0, up1_bytes=0, down1_bytes=0, up2_bytes=0, down2_bytes=0)
    if session is None:
        session = serial.create_multi_client_session()
        public_session = serial.accept_multi_public_session(session.public_context_bytes)
        communication["context_bytes"] = communication["up1_bytes"] = len(session.public_context_bytes)
    cluster, match = encode_record_vectors(queries, schema)
    standardized = (cluster - artifacts.scaler_mean) / artifacts.scaler_scale
    padded = pad_unit_norm(match)

    def stream(matrix, layout, direction):
        for blob in batched._encrypt_features(matrix, session.secret_context, layout):
            communication[direction] += len(blob)
            yield blob

    first = batched.FeatureStream(session.context_id, first_layout, schema.cluster_dim,
                                  stream(standardized, first_layout, "up1_bytes"))
    response, ticket_id = hardened_compare_batch_centroids(
        first, artifacts.centroids, public_session, guard=guard, principal=principal,
        probes=p, shuffle_groups=shuffle_groups, progress=progress)
    communication["down1_bytes"] = sum(map(len, response))
    first_done = perf_counter()
    masked = batched._decrypt_tiles(response, session.secret_context, first_layout, k)
    order = np.argsort(masked, axis=1)[:, ::-1][:, :p]          # positions, not clusters
    selector_matrix = np.zeros((len(queries) * p, k))
    selector_matrix[np.arange(len(selector_matrix)), order.reshape(-1)] = 1.0
    selectors = batched.FeatureStream(session.context_id, second_layout, k,
                                      stream(selector_matrix, second_layout, "up2_bytes"))
    second = batched.FeatureStream(session.context_id, second_layout, schema.match_dim + 1,
                                   stream(np.repeat(padded, p, axis=0), second_layout, "up2_bytes"))
    response = hardened_match_batch(second, selectors, artifacts.cluster_matrix, public_session,
                                    guard=guard, principal=principal, ticket_id=ticket_id,
                                    probes=p, tau=threshold, progress=progress)
    communication["down2_bytes"] = sum(map(len, response))
    second_done = perf_counter()
    values = batched._decrypt_tiles(response, session.secret_context, second_layout, artifacts.max_size)
    hits = (values > eps).reshape(len(queries), p, artifacts.max_size)
    runs = []
    for i, query_hits in enumerate(hits):
        found = np.argwhere(query_hits)
        probe, column = (map(int, found[0]) if len(found) else (None, None))
        runs.append(HardenedRun(bool(len(found)), p * artifacts.max_size,
                                tuple(map(int, order[i])), probe, column))
    communication["total_bytes"] = sum(communication[key] for key in
                                        ("up1_bytes", "down1_bytes", "up2_bytes", "down2_bytes"))
    finished = perf_counter()
    return dict(runs=runs, communication=communication,
                timings=dict(round1_seconds=first_done - start, round2_seconds=second_done - first_done,
                             total_seconds=finished - start),
                plan=hardened_batch_cost(artifacts, len(queries), p))


__all__ = [
    "GuardError", "HardenedFirstRoundResponse", "HardenedPartyAState", "HardenedRun",
    "HardenedSecondRoundRequest", "hardened_batch_cost", "hardened_choose_positions",
    "hardened_column_matching", "hardened_compare_batch_centroids",
    "hardened_compare_to_centroids", "hardened_match_batch", "hardened_prepare_query",
    "hardened_round2_tiles",
    "run_hardened_multi_attribute_batch", "run_hardened_multi_attribute_protocol",
]
