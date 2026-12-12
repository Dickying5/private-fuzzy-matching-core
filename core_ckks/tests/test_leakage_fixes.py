"""Regression tests for two engineering leaks found in the leakage review.

1. Scaler exposure: Party B used to hand its StandardScaler ``mean_``/``scale_``
   (per-feature statistics of B's database) to Party A. B now folds them into
   its centroids; A sees an identity transform, and Round-1 scores and cluster
   rankings must be unchanged.
2. Early stop: B's Round-2 responders are lazy generators, and the drivers used
   to stop pulling them as soon as A found a hit, so B's work revealed whether
   (and where) A's query matched. B must now run the full public schedule.

Run with ``python core_ckks/tests/test_leakage_fixes.py`` (pytest also works).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

CORE = Path(__file__).resolve().parents[1]
if str(CORE) not in sys.path:
    sys.path.insert(0, str(CORE))

from ckks.batching import decrypt_score_batch  # noqa: E402
from clustering.kmeans_cosine import run_cosine_kmeans  # noqa: E402
from config.params import (  # noqa: E402
    KMEANS_ITERATIONS,
    NUM_PERMUTATIONS_CLUSTER,
    choose_k,
)
from minhash.encoder import batch_encode  # noqa: E402
from multi_attribute import batched_protocol  # noqa: E402
from multi_attribute import protocol as multi  # noqa: E402
from multi_attribute.encoder import encode_record_vectors  # noqa: E402
from multi_attribute.model import AttributeRecord  # noqa: E402
from multi_attribute.schema import resolve_schema  # noqa: E402
from party_a.local_prep import (  # noqa: E402
    prepare_encrypted_query,
    prepare_encrypted_query_batch,
)
from party_a.online_querier import decrypt_sim_scores  # noqa: E402
from party_b.offline_prep import fit_scaler, prepare_party_b_offline  # noqa: E402
from party_b.online_responder import (  # noqa: E402
    compare_batch_to_centroids,
    compare_to_centroids,
)
from preprocessing.normalizer import fold_standardization, l2_normalize  # noqa: E402
from protocol import orchestrator  # noqa: E402

ROUND1_TOL = 1e-4  # CKKS noise on Round-1 scores is ~1e-6; folded operands are larger

FIRST = ["Wei", "Li", "Ahmed", "Maria", "John", "Olga", "Nguyen", "Priya", "Carlos", "Fatima"]
LAST = ["Zhang", "Chan", "Hassan", "Garcia", "Smith", "Ivanova", "Tran", "Sharma", "Lopez", "Khan"]
NAMES = [f"{f} {l}" for f in FIRST for l in LAST][:64]

SMALL_SCHEMA = {
    "similarity_threshold": 0.8,
    "name_attribute": "name",
    "standardize_cluster": True,
    "attributes": [
        {"name": "name", "kind": "fuzzy_text", "weight": 0.5, "cluster_dim": 200, "match_dim": 50},
        {"name": "dob", "kind": "date", "weight": 0.25, "blocks": 2, "buckets_per_block": 64,
         "seed": 11, "on_invalid": "missing"},
        {"name": "phone", "kind": "exact", "weight": 0.25, "blocks": 2, "buckets_per_block": 64,
         "seed": 12, "normalize": "digits"},
    ],
}


def _records() -> list[AttributeRecord]:
    rng = np.random.default_rng(5)
    out = []
    for i, name in enumerate(NAMES):
        dob = f"{rng.integers(1950, 2000)}-{rng.integers(1, 13):02d}-{rng.integers(1, 29):02d}"
        out.append(AttributeRecord({"name": name, "dob": dob, "phone": f"+44{7000000 + i}"}, f"r{i}"))
    return out


class _Spy:
    """Wrap a B-side generator factory and record whether B finished its schedule."""

    def __init__(self, factory):
        self.factory = factory
        self.yielded = 0
        self.finished = False

    def __call__(self, *args, **kwargs):
        def gen():
            for item in self.factory(*args, **kwargs):
                self.yielded += 1
                yield item
            self.finished = True

        return gen()


# --------------------------------------------------------------------------- 1. scaler


def test_fold_standardization_is_exact():
    rng = np.random.default_rng(0)
    X = rng.random((300, 40))
    mean, scale = X.mean(0), X.std(0) + 0.01
    C = rng.standard_normal((9, 40))
    folded, offsets = fold_standardization(C, mean, scale)
    q = rng.random((25, 40))
    np.testing.assert_allclose(q @ folded.T + offsets, ((q - mean) / scale) @ C.T, atol=1e-10)


def _single_reference():
    sig = l2_normalize(batch_encode(NAMES, NUM_PERMUTATIONS_CLUSTER))
    _, std, mean, scale = fit_scaler(sig)
    C, _ = run_cosine_kmeans(std, k=choose_k(len(NAMES)), iterations=KMEANS_ITERATIONS, random_state=42)
    return C, mean, scale


def test_single_attribute_round1_hides_scaler_and_keeps_scores():
    art = prepare_party_b_offline(NAMES)
    C_ref, mean, scale = _single_reference()
    # A-facing transform carries nothing about B's data.
    assert np.all(art.scaler_mean == 0) and np.all(art.scaler_scale == 1)
    np.testing.assert_allclose(art.centroids, C_ref / scale, atol=1e-12)

    for name in ["Wei Zhang", "Maria Garcia", "Totally Unknown"]:
        req, state = prepare_encrypted_query(name, art.scaler_mean, art.scaler_scale)
        enc = compare_to_centroids(req, art.centroids, offsets=art.centroid_offsets)
        got = decrypt_sim_scores(enc, state.secret_context)
        q = l2_normalize(batch_encode([name], NUM_PERMUTATIONS_CLUSTER))[0]
        want = ((q - mean) / scale) @ C_ref.T
        assert np.max(np.abs(got - want)) < ROUND1_TOL, np.max(np.abs(got - want))
        assert int(np.argmax(got)) == int(np.argmax(want))


def test_single_attribute_batch_round1_offsets():
    art = prepare_party_b_offline(NAMES)
    C_ref, mean, scale = _single_reference()
    queries = ["Wei Zhang", "Olga Smith", "Unknown Person"]
    req, state = prepare_encrypted_query_batch(queries, art.scaler_mean, art.scaler_scale)
    enc = compare_batch_to_centroids(req, art.centroids, offsets=art.centroid_offsets)
    got = decrypt_score_batch(enc, state.secret_context, output_count=len(C_ref), batch_size=len(queries))
    q = l2_normalize(batch_encode(queries, NUM_PERMUTATIONS_CLUSTER))
    want = ((q - mean) / scale) @ C_ref.T
    assert np.max(np.abs(got - want)) < ROUND1_TOL, np.max(np.abs(got - want))


def _multi_reference(schema, records):
    X, _ = encode_record_vectors(records, schema)
    scaler = StandardScaler().fit(X)
    C, _ = run_cosine_kmeans(scaler.transform(X), k=choose_k(len(records)),
                             iterations=KMEANS_ITERATIONS, random_state=42)
    return C, scaler.mean_, scaler.scale_


def test_multi_attribute_round1_hides_scaler_and_keeps_scores():
    schema = resolve_schema(SMALL_SCHEMA)
    records = _records()
    art = multi.prepare_party_b_multi_offline(records, cfg=schema)
    C_ref, mean, scale = _multi_reference(schema, records)
    assert np.all(art.scaler_mean == 0) and np.all(art.scaler_scale == 1)

    session = multi.create_multi_client_session()
    public = multi.accept_multi_public_session(session.public_context_bytes)
    probe_queries = [records[3], records[40], AttributeRecord({"name": "Nobody Here", "dob": "1999-09-09"})]
    for query in probe_queries:
        req, state = multi.prepare_party_a_multi_query(query, art, cfg=schema, session=session)
        enc = multi.compare_multi_to_centroids(
            req, art.centroids, public_session=public, offsets=art.centroid_offsets
        )
        got = multi._decrypt_centroid_scores(enc, state)
        x, _ = encode_record_vectors([query], schema)
        want = ((x[0] - mean) / scale) @ C_ref.T
        assert np.max(np.abs(got - want)) < ROUND1_TOL, np.max(np.abs(got - want))
        assert list(np.argsort(got)[::-1][:3]) == list(np.argsort(want)[::-1][:3])


# --------------------------------------------------------------------------- 2. early stop


def test_multi_attribute_b_schedule_is_independent_of_match():
    schema = resolve_schema(SMALL_SCHEMA)
    records = _records()
    art = multi.prepare_party_b_multi_offline(records, cfg=schema)
    probes = 2
    hit = multi.run_multi_attribute_protocol(records, records[3], cfg=schema, artifacts=art,
                                             probes=probes, early_stop=True)
    miss = multi.run_multi_attribute_protocol(
        records, AttributeRecord({"name": "Nobody Here", "dob": "1901-01-01"}),
        cfg=schema, artifacts=art, probes=probes, early_stop=True,
    )
    assert hit.catch and not miss.catch
    assert hit.scanned_columns == miss.scanned_columns == probes * art.max_size
    assert hit.checked_columns <= hit.scanned_columns
    # Ciphertext sizes are fixed per level; compressed serialization may differ
    # by a few bytes, so compare B's traffic with a tight relative tolerance.
    d_hit, d_miss = hit.communication["down2_bytes"], miss.communication["down2_bytes"]
    assert abs(d_hit - d_miss) <= 0.01 * d_miss, (d_hit, d_miss)


def test_multi_attribute_batched_backend_uses_offsets():
    schema = resolve_schema(SMALL_SCHEMA)
    records = _records()
    art = multi.prepare_party_b_multi_offline(records, cfg=schema)
    queries = [records[3], records[40]]
    batch = batched_protocol.run_multi_attribute_batch(queries, artifacts=art, cfg=schema, probes=2)
    for query, run in zip(queries, batch.runs):
        serial = multi.run_multi_attribute_protocol(records, query, cfg=schema, artifacts=art, probes=2)
        assert run.probed_clusters == serial.probed_clusters
        assert run.catch == serial.catch


def test_single_query_orchestrator_drains_b_stream():
    spy = _Spy(orchestrator.column_wise_matching)
    original = orchestrator.column_wise_matching
    orchestrator.column_wise_matching = spy
    try:
        run = orchestrator.run_single_query_protocol(NAMES, NAMES[0], early_stop=True)
    finally:
        orchestrator.column_wise_matching = original
    assert run.match_result.catch
    assert spy.finished and spy.yielded == run.artifacts.max_size


def test_tiled_orchestrator_drains_b_stream_and_ranks_like_reference():
    spy = _Spy(orchestrator.tiled_batch_matching)
    original = orchestrator.tiled_batch_matching
    orchestrator.tiled_batch_matching = spy
    queries = ["Wei Zhang", "Fatima Khan", "Unknown Person"]
    try:
        run = orchestrator.run_batch_query_protocol(NAMES, queries, early_stop=True)
    finally:
        orchestrator.tiled_batch_matching = original
    assert spy.finished
    C_ref, mean, scale = _single_reference()
    q = l2_normalize(batch_encode(queries, NUM_PERMUTATIONS_CLUSTER))
    want = np.argmax(((q - mean) / scale) @ C_ref.T, axis=1)
    got = np.asarray(run.batch_cluster_debug.selected_clusters).reshape(len(queries), -1)[:, 0]
    assert list(got) == list(want), (got, want)


if __name__ == "__main__":
    failures = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            t0 = time.perf_counter()
            try:
                fn()
                print(f"PASS {name} ({time.perf_counter() - t0:.1f}s)", flush=True)
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print(f"FAIL {name}: {type(exc).__name__}: {exc}", flush=True)
    sys.exit(1 if failures else 0)
