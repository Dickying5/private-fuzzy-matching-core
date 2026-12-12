"""Streaming, sparse query-by-candidate SIMD for arbitrary attribute schemas.

No new approximation: each lane evaluates the same weighted dot product as the
serial protocol.  Round 2 expands query x probe into independent rows; it never
sums scores across probes.  All probes scan the same public padded width.

The feature stream avoids materializing thousands of ciphertexts at once. B
keeps only k selector ciphertexts and one accumulator per result tile. Skipping
zero *database* blocks is independent of the encrypted query/selected cluster.
This is a full-scan throughput backend, not a per-query early-stop backend.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable, Iterable, Iterator
from time import perf_counter

import numpy as np
from scipy.sparse import csc_matrix
import tenseal as ts

from ckks.tiling import make_slot_tile_layout
from config.params import MULTI_ATTRIBUTE_DECRYPT_EPS, RANDOM_MASK_MIN, RANDOM_MASK_MAX
from protocol.types import SlotTileLayout
from .encoder import encode_record_vectors
from .schema import resolve_schema
from . import protocol as serial


@dataclass(frozen=True)
class FeatureStream:
    """Wire metadata and ciphertext bytes only; no A context or plaintext."""

    context_id: str
    layout: SlotTileLayout
    feature_count: int
    ciphertexts: Iterable[bytes]


@dataclass
class MultiBatchRun:
    runs: list[serial.MultiProtocolRun]
    communication: dict[str, int]
    timings: dict[str, float]
    plan: dict[str, int | str]


def _validate_layout(layout: SlotTileLayout) -> None:
    if not isinstance(layout, SlotTileLayout) or layout != make_slot_tile_layout(layout.batch_size):
        raise ValueError("noncanonical SIMD layout")


def _encrypt_features(matrix: np.ndarray, context: ts.Context,
                      layout: SlotTileLayout) -> Iterator[bytes]:
    _validate_layout(layout)
    if matrix.ndim != 2 or len(matrix) != layout.batch_size or not np.isfinite(matrix).all():
        raise ValueError("feature matrix must have finite values and match the layout")
    for feature in matrix.T:
        # slot(q, t) = q*T+t; encryption is fresh even for a zero feature.
        yield ts.ckks_vector(context, np.repeat(feature, layout.tile_width).tolist()).serialize()


def _load_features(request: FeatureStream, session: serial.MultiPublicSession,
                   feature_count: int) -> Iterator[ts.CKKSVector]:
    _validate_layout(request.layout)
    if request.feature_count != feature_count or feature_count <= 0:
        raise ValueError("feature count mismatch")
    context = serial._request_context(session, request.context_id)
    count = 0
    for blob in request.ciphertexts:
        if count >= feature_count or not isinstance(blob, bytes):
            raise ValueError("invalid feature stream length or ciphertext type")
        vector = ts.ckks_vector_from(context, blob)
        if vector.size() != request.layout.active_slots:
            raise ValueError("feature ciphertext slot count mismatch")
        count += 1
        yield vector
    if count != feature_count:
        raise ValueError("truncated feature stream")


def _report(progress, stage, completed, total):
    if progress is not None and (completed == total or completed % 256 == 0):
        progress(stage, completed, total)


def compare_batch_centroids(request: FeatureStream, centroids: np.ndarray,
                             session: serial.MultiPublicSession, *, progress=None,
                             offsets: np.ndarray | None = None) -> list[bytes]:
    """B: stream one feature at a time, accumulate all centroid score tiles.

    ``offsets`` are B's per-centroid constants from scaler folding.
    """
    matrix = np.asarray(centroids, dtype=np.float64)
    if matrix.ndim != 2 or not matrix.size or not np.isfinite(matrix).all():
        raise ValueError("centroids must be a nonempty finite matrix")
    k, d = matrix.shape
    if offsets is not None:
        offsets = np.asarray(offsets, dtype=np.float64)
        if offsets.shape != (k,) or not np.isfinite(offsets).all():
            raise ValueError("offsets must be a finite vector with one entry per centroid")
    m, width = request.layout.batch_size, request.layout.tile_width
    acc = [None] * ((k + width - 1) // width)
    for f, query in enumerate(_load_features(request, session, d)):
        for tile in range(len(acc)):
            start = tile * width
            values = np.zeros(width)
            values[:min(width, k - start)] = matrix[start:start + width, f]
            if not np.any(values):
                continue
            term = query * np.tile(values, m)
            if acc[tile] is None:
                acc[tile] = term
            else:
                acc[tile] += term
        _report(progress, "round1_features", f + 1, d)
    acc = [value if value is not None else ts.ckks_vector(
        session.context, [0.0] * request.layout.active_slots) for value in acc]
    if offsets is not None:
        for tile in range(len(acc)):
            start = tile * width
            values = np.zeros(width)
            values[:min(width, k - start)] = offsets[start:start + width]
            acc[tile] = acc[tile] + np.tile(values, m).tolist()
    return [value.serialize() for value in acc]


def _decrypt_tiles(blobs: Iterable[bytes], context: ts.Context,
                   layout: SlotTileLayout, logical_width: int) -> np.ndarray:
    _validate_layout(layout)
    if logical_width <= 0:
        raise ValueError("logical width must be positive")
    count = (logical_width + layout.tile_width - 1) // layout.tile_width
    out = np.empty((layout.batch_size, logical_width))
    seen = 0
    for tile, blob in enumerate(blobs):
        if tile >= count or not isinstance(blob, bytes):
            raise ValueError("invalid score tile count or ciphertext type")
        vec = ts.ckks_vector_from(context, blob)
        if vec.size() != layout.active_slots:
            raise ValueError("score tile slot count mismatch")
        values = np.asarray(vec.decrypt(), dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("score tile contains nonfinite values")
        start = tile * layout.tile_width
        valid = min(layout.tile_width, logical_width - start)
        out[:, start:start + valid] = values.reshape(layout.batch_size, layout.tile_width)[:, :valid]
        seen += 1
    if seen != count:
        raise ValueError("truncated score tiles")
    return out


def _sparse_database(artifacts: serial.MultiOfflineArtifacts) -> csc_matrix:
    matrix = artifacts.cluster_matrix
    if matrix.ndim != 3 or min(matrix.shape) <= 0:
        raise ValueError("cluster matrix must be nonempty and 3-D")
    sparse = csc_matrix(matrix.reshape(-1, matrix.shape[-1]))
    if not np.isfinite(sparse.data).all():
        raise ValueError("database matrix contains nonfinite values")
    return sparse


def _feature_groups(sparse: csc_matrix, f: int, logical_width: int,
                    tile_width: int, k: int):
    start, end = sparse.indptr[f:f + 2]
    rows = sparse.indices[start:end]
    values = sparse.data[start:end]
    cluster, column = rows // logical_width, rows % logical_width
    group = (column // tile_width) * k + cluster
    order = np.argsort(group, kind="stable")
    group, column, values = group[order], column[order], values[order]
    boundaries = np.r_[0, np.flatnonzero(np.diff(group)) + 1, len(group)]
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        if left == right:
            continue
        key = int(group[left])
        plain = np.zeros(tile_width)
        plain[column[left:right] % tile_width] = values[left:right]
        yield key // k, key % k, plain


def batch_cost_plan(artifacts: serial.MultiOfflineArtifacts, batch_size: int,
                    probes: int | str = 3, *, sparse: csc_matrix | None = None) -> dict:
    """Exact operation counts for this sparse SoA kernel, not a time estimate."""
    k, logical_width, d = artifacts.cluster_matrix.shape
    p = serial._resolve_probes(probes, k)
    first = make_slot_tile_layout(batch_size)
    second = make_slot_tile_layout(batch_size * p)
    sparse = _sparse_database(artifacts) if sparse is None else sparse
    ct_pt = ct_ct = 0
    for f in range(d):
        tiles = set()
        for tile, _, _ in _feature_groups(sparse, f, logical_width, second.tile_width, k):
            ct_pt += 1
            tiles.add(tile)
        ct_ct += len(tiles)
    r1_tiles = (k + first.tile_width - 1) // first.tile_width
    r2_tiles = (logical_width + second.tile_width - 1) // second.tile_width
    r1_nonzero = sum(int(np.count_nonzero(np.any(
        artifacts.centroids[start:start + first.tile_width], axis=0)))
        for start in range(0, k, first.tile_width))
    return dict(backend="streamed-sparse-simd-v1", batch_size=batch_size, probes=p,
                expanded_queries=batch_size * p, cluster_dim=artifacts.centroids.shape[1],
                match_dim=d, k=k, max_size=logical_width,
                round1_tile_width=first.tile_width, round2_tile_width=second.tile_width,
                round1_result_ciphertexts=r1_tiles, round2_result_ciphertexts=r2_tiles,
                round1_query_ciphertexts=artifacts.centroids.shape[1],
                round2_query_ciphertexts=d, selector_ciphertexts=k,
                round1_ct_pt_upper_bound=r1_tiles * artifacts.centroids.shape[1],
                round1_ct_pt=r1_nonzero,
                round2_ct_pt=ct_pt, round2_ct_ct=ct_ct,
                round2_dense_ct_pt=k * d * r2_tiles,
                sparse_database_bytes=int(sparse.data.nbytes + sparse.indices.nbytes + sparse.indptr.nbytes),
                scan_policy="all-padded-columns-no-early-stop")


def match_batch(request: FeatureStream, selectors: FeatureStream, sparse: csc_matrix,
                shape: tuple[int, int, int], session: serial.MultiPublicSession, *,
                tau: float, progress=None) -> list[bytes]:
    """B-only sparse round 2. Mask sampling is independent for every lane."""
    if not np.isfinite(tau) or not 0 < tau <= 1:
        raise ValueError("tau must be finite and in (0, 1]")
    k, logical_width, d = shape
    if min(shape) <= 0 or sparse.shape != (k * logical_width, d) or not np.isfinite(sparse.data).all():
        raise ValueError("invalid sparse database shape or values")
    if request.layout != selectors.layout or request.context_id != selectors.context_id:
        raise ValueError("query/selector layout or context mismatch")
    encrypted_selectors = list(_load_features(selectors, session, k))
    m, width = request.layout.batch_size, request.layout.tile_width
    tile_count = (logical_width + width - 1) // width
    masks = [np.fromiter((serial._RNG.uniform(RANDOM_MASK_MIN, RANDOM_MASK_MAX)
                         for _ in range(m * width)), dtype=np.float64).reshape(m, width)
             for _ in range(tile_count)]
    scores = [None] * tile_count
    for f, query in enumerate(_load_features(request, session, d)):
        current_tile, selected = None, None

        def accumulate(tile, candidate):
            if candidate is None:
                return
            term = candidate * query
            if scores[tile] is None:
                scores[tile] = term
            else:
                scores[tile] += term

        for tile, cluster, values in _feature_groups(sparse, f, logical_width, width, k):
            if tile != current_tile:
                accumulate(current_tile, selected)
                current_tile, selected = tile, None
            term = encrypted_selectors[cluster] * (masks[tile] * values).reshape(-1)
            if selected is None:
                selected = term
            else:
                selected += term
        accumulate(current_tile, selected)
        _report(progress, "round2_features", f + 1, d)
    output = []
    for value, mask in zip(scores, masks):
        threshold = (-tau * mask).reshape(-1).tolist()
        if value is None:
            value = ts.ckks_vector(session.context, threshold)
        else:
            value += threshold
        output.append(value.serialize())
    return output


def run_multi_attribute_batch(queries, *, artifacts: serial.MultiOfflineArtifacts,
                              cfg=None, probes=3, session=None, public_session=None,
                              tau=None, eps=MULTI_ATTRIBUTE_DECRYPT_EPS,
                              progress: Callable | None = None) -> MultiBatchRun:
    """Full two-round batch, with real wire-byte and wall-clock accounting.

    Stage timings include streamed A encryption/serialization inside B stages;
    they are pipeline wall times, NOT isolated server compute measurements.
    Setup is counted here only when no caller-owned sessions are supplied.
    """
    start = perf_counter()
    schema = resolve_schema(cfg)
    if artifacts.schema is not None and artifacts.schema != schema:
        raise ValueError("schema mismatch")
    if not np.isfinite(eps) or eps < 0:
        raise ValueError("eps must be finite and nonnegative")
    threshold = schema.similarity_threshold if tau is None else tau
    if not np.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError("tau must be finite and in (0, 1]")
    queries = list(queries)
    if not queries:
        raise ValueError("queries cannot be empty")
    k = len(artifacts.centroids)
    if artifacts.cluster_matrix.shape[:2] != (k, artifacts.max_size):
        raise ValueError("artifact cluster count or padded width mismatch")
    p = serial._resolve_probes(probes, k)
    first_layout = make_slot_tile_layout(len(queries))
    second_layout = make_slot_tile_layout(len(queries) * p)
    if artifacts.centroids.shape[1] != schema.cluster_dim or artifacts.cluster_matrix.shape[2] != schema.match_dim:
        raise ValueError("artifact feature dimensions do not match schema")
    if (session is None) != (public_session is None):
        raise ValueError("provide both client and public sessions, or neither")
    communication = dict(context_bytes=0, up1_bytes=0, down1_bytes=0, up2_bytes=0, down2_bytes=0)
    if session is None:
        session = serial.create_multi_client_session()
        public_session = serial.accept_multi_public_session(session.public_context_bytes)
        communication["context_bytes"] = len(session.public_context_bytes)
        communication["up1_bytes"] += communication["context_bytes"]
    if not session.secret_context.is_private():
        raise ValueError("Party A must hold a private context")
    serial._request_context(public_session, session.context_id)
    setup_done = perf_counter()
    cluster, match = encode_record_vectors(queries, schema)
    standardized = (cluster - artifacts.scaler_mean) / artifacts.scaler_scale
    sparse = _sparse_database(artifacts)
    plan = batch_cost_plan(artifacts, len(queries), p, sparse=sparse)
    prepared = perf_counter()

    def stream(matrix, layout, direction):
        for blob in _encrypt_features(matrix, session.secret_context, layout):
            communication[direction] += len(blob)
            yield blob

    communication["up1_bytes"] += len(session.context_id.encode("ascii"))
    first = FeatureStream(session.context_id, first_layout, schema.cluster_dim,
                          stream(standardized, first_layout, "up1_bytes"))
    response = compare_batch_centroids(first, artifacts.centroids, public_session, progress=progress,
                                       offsets=artifacts.centroid_offsets)
    communication["down1_bytes"] = sum(map(len, response))
    first_done = perf_counter()
    centroid_scores = _decrypt_tiles(response, session.secret_context, first_layout, k)
    order = np.argsort(centroid_scores, axis=1)[:, ::-1][:, :p]
    selector_matrix = np.zeros((len(queries) * p, k))
    selector_matrix[np.arange(len(selector_matrix)), order.reshape(-1)] = 1.0
    repeated_match = np.repeat(match, p, axis=0)
    communication["up2_bytes"] += len(session.context_id.encode("ascii"))
    selectors = FeatureStream(session.context_id, second_layout, k,
                              stream(selector_matrix, second_layout, "up2_bytes"))
    second = FeatureStream(session.context_id, second_layout, schema.match_dim,
                           stream(repeated_match, second_layout, "up2_bytes"))
    selected = perf_counter()
    response = match_batch(second, selectors, sparse, artifacts.cluster_matrix.shape,
                           public_session, tau=threshold, progress=progress)
    communication["down2_bytes"] = sum(map(len, response))
    second_done = perf_counter()
    values = _decrypt_tiles(response, session.secret_context, second_layout, artifacts.max_size)
    hits = (values > eps).reshape(len(queries), p, artifacts.max_size)
    runs = []
    for i, query_hits in enumerate(hits):
        positions = np.argwhere(query_hits)
        found = len(positions) > 0
        probe, column = map(int, positions[0]) if found else (None, None)
        runs.append(serial.MultiProtocolRun(
            catch=found, selected_cluster=int(order[i, 0]),
            checked_columns=p * artifacts.max_size, first_positive_column=column,
            artifacts=artifacts, probed_clusters=tuple(map(int, order[i])),
            first_positive_cluster=int(order[i, probe]) if found else None,
            scanned_columns=p * artifacts.max_size,
        ))
    communication["total_bytes"] = sum(communication[key] for key in
                                        ("up1_bytes", "down1_bytes", "up2_bytes", "down2_bytes"))
    finished = perf_counter()
    return MultiBatchRun(runs, communication, dict(
        setup_seconds=setup_done - start, encode_and_plan_seconds=prepared - setup_done,
        round1_pipeline_seconds=first_done - prepared, choose_seconds=selected - first_done,
        round2_pipeline_seconds=second_done - selected, decrypt_seconds=finished - second_done,
        total_seconds=finished - start), plan)
