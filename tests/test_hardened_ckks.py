"""Hardened CKKS path: honest correctness and the three querier attacks.

Fixtures are synthetic (no dataset ships with this repository). Each attack
test first shows the attack working on the legacy path, then failing on the
hardened path, on the same data.
"""
import random

import numpy as np
import pytest

pytest.importorskip("tenseal")

from hardening import BudgetPolicy, GuardError, QueryGuard
from hardening.masking import pad_unit_norm
from ckks.keys import encrypt
from ckks.tiling import make_slot_tile_layout
from config.params import MULTI_ATTRIBUTE_DECRYPT_EPS as EPS
from multi_attribute import batched_protocol as batched
from multi_attribute import hardened as H
from multi_attribute import protocol as serial
from multi_attribute.encoder import encode_record_vectors
from multi_attribute.model import MatchRecord

FIRST = ["john", "mary", "ahmed", "li", "olga", "pedro", "yuki", "fatima", "ivan", "sara"]
LAST = ["smith", "garcia", "khan", "wang", "petrova", "silva", "tanaka", "ali", "ivanov", "jones"]
TAU = 0.8


@pytest.fixture(scope="module")
def world():
    rng = random.Random(7)
    db = [MatchRecord(f"{rng.choice(FIRST)} {rng.choice(LAST)} {i}",
                      f"19{rng.randint(50, 99)}-0{rng.randint(1, 9)}-1{rng.randint(0, 9)}")
          for i in range(40)]
    artifacts = serial.prepare_party_b_multi_offline(db, k_mode=4)
    session = serial.create_multi_client_session()
    public = serial.accept_multi_public_session(session.public_context_bytes)
    return db, artifacts, session, public


def guard():
    return QueryGuard(BudgetPolicy(max_queries_per_window=10_000, max_lanes_per_request=64, max_probes=4))


def plaintext_catch(artifacts, query, probes):
    cluster, match = encode_record_vectors([query], artifacts.schema)
    std = (cluster[0] - artifacts.scaler_mean) / artifacts.scaler_scale
    top = np.argsort(artifacts.centroids @ std)[::-1][:probes]
    return bool((artifacts.cluster_matrix[top] @ match[0] > TAU).any())


def queries(db):
    return [db[2], db[17], MatchRecord(db[5].name + "x", db[5].dob),
            MatchRecord("nobody at all", "1900-01-01"), MatchRecord(db[9].name)]


# ---------------------------------------------------------------- honest runs

def test_serial_matches_plaintext_reference(world):
    db, artifacts, session, public = world
    g = guard()
    for query in queries(db):
        run = H.run_hardened_multi_attribute_protocol(
            query, artifacts=artifacts, guard=g, principal="bank-a", probes=2,
            session=session, public_session=public, early_stop=False)
        assert run.catch == plaintext_catch(artifacts, query, 2)
        assert run.checked_columns == 2 * artifacts.max_size
    assert g.remaining("bank-a") == 10_000 - len(queries(db))


def test_batch_matches_plaintext_reference(world):
    db, artifacts, session, public = world
    batch = queries(db)
    out = H.run_hardened_multi_attribute_batch(batch, artifacts=artifacts, guard=guard(),
                                               principal="bank-a", probes=2,
                                               session=session, public_session=public)
    assert [r.catch for r in out["runs"]] == [plaintext_catch(artifacts, q, 2) for q in batch]


@pytest.mark.parametrize("groups", [1, 2])
def test_grouped_batch_matches_plaintext_reference(world, groups):
    db, artifacts, session, public = world
    batch = queries(db)
    out = H.run_hardened_multi_attribute_batch(batch, artifacts=artifacts, guard=guard(),
                                               principal="bank-a", probes=2, shuffle_groups=groups,
                                               session=session, public_session=public)
    assert [r.catch for r in out["runs"]] == [plaintext_catch(artifacts, q, 2) for q in batch]


def test_lane_masks_share_order_only_inside_a_group():
    k, lanes = 50, 6
    per_lane = H._lane_masks(k, lanes, None)
    assert len({tuple(m.perm) for m in per_lane}) == lanes
    grouped = H._lane_masks(k, lanes, 2)
    perms = [tuple(m.perm) for m in grouped]
    assert perms[0] == perms[1] == perms[2] and perms[3] == perms[4] == perms[5]
    assert perms[0] != perms[3]
    assert len({m.scale for m in grouped}) == lanes          # affine map stays per lane
    assert len({tuple(m.perm) for m in H._lane_masks(k, 3, 10)}) == 3   # groups capped at lanes
    for bad in (0, -1, 1.5, True, "2"):
        with pytest.raises(ValueError):
            H._lane_masks(k, lanes, bad)


def test_round2_requires_fresh_ticket_and_budget(world):
    db, artifacts, session, public = world
    g = QueryGuard(BudgetPolicy(max_queries_per_window=1, max_lanes_per_request=1, max_probes=1))
    first, state = H.hardened_prepare_query(db[0], artifacts, session=session)
    response = H.hardened_compare_to_centroids(first, artifacts.centroids, public_session=public,
                                               guard=g, principal="a", probes=1)
    second, _ = H.hardened_choose_positions(response, state, probes=1)
    H.hardened_column_matching(artifacts.cluster_matrix, second, public_session=public,
                               guard=g, principal="a", tau=TAU)
    with pytest.raises(GuardError):      # replay of Round 2
        H.hardened_column_matching(artifacts.cluster_matrix, second, public_session=public,
                                   guard=g, principal="a", tau=TAU)
    with pytest.raises(GuardError):      # budget of one query is spent
        H.hardened_compare_to_centroids(first, artifacts.centroids, public_session=public,
                                        guard=g, principal="a", probes=1)
    assert [e["decision"] for e in g.audit.entries()] == ["admitted", "admitted", "refused", "refused"]


# ------------------------------------------------- attack 1: centroid probing

def probe_vectors(dim, count):
    return [np.eye(dim)[i] for i in range(count)]


def test_legacy_round1_leaks_centroid_coordinates(world):
    _, artifacts, session, public = world
    recovered = []
    for e in probe_vectors(artifacts.centroids.shape[1], 6):
        request = serial.MultiFirstRoundRequest(b"", encrypt(e, session.secret_context).serialize(),
                                                session.context_id)
        scores = serial.compare_multi_to_centroids(request, artifacts.centroids, public_session=public)
        recovered.append([np.asarray(serial.ts.ckks_vector_from(session.secret_context, s).decrypt())[0]
                          for s in scores])
    assert np.allclose(np.asarray(recovered).T, artifacts.centroids[:, :6], atol=1e-4)


def test_hardened_round1_reveals_only_order(world):
    _, artifacts, session, public = world
    g = guard()
    k = len(artifacts.centroids)
    seen = []
    for e in probe_vectors(artifacts.centroids.shape[1], 6) * 2:
        request = serial.MultiFirstRoundRequest(b"", encrypt(e, session.secret_context).serialize(),
                                                session.context_id)
        response = H.hardened_compare_to_centroids(request, artifacts.centroids, public_session=public,
                                                   guard=g, principal="a", probes=1)
        values = np.array([np.asarray(serial.ts.ckks_vector_from(session.secret_context, s).decrypt())[0]
                           for s in response.masked_scores])
        mask = g._tickets[response.ticket_id].secret[0]       # test plays both roles
        truth = artifacts.centroids[:, int(np.argmax(e))]
        # Order is preserved through the permutation, so top-p is unchanged ...
        assert np.array_equal(mask.perm[np.argsort(values)], np.argsort(truth))
        # ... but raw values are not readable.
        assert np.abs(values - truth[mask.perm]).max() > 0.5
        seen.append(values)
    # Same probe twice gives different, unlinkable answers (fresh permutation + map).
    assert not any(np.allclose(seen[i], seen[i + 6], atol=1e-3) for i in range(6))
    assert k >= 3


# ------------------------------------ attacks 2 and 3: amplification in Round 2

def amplified_query(artifacts, cluster, column, factor):
    """Unit direction u with <u, V> = 0.5 for the target record V, scaled by ``factor``."""
    target = artifacts.cluster_matrix[cluster, column]
    target = target / np.linalg.norm(target)
    noise = np.random.default_rng(3).normal(size=target.size)
    noise -= noise.dot(target) * target
    noise /= np.linalg.norm(noise)
    return factor * (0.5 * target + np.sqrt(0.75) * noise), target


def legacy_decisions(artifacts, session, public, match_query, selector):
    request = serial.MultiSecondRoundRequest(encrypt(match_query, session.secret_context).serialize(),
                                             encrypt(selector, session.secret_context).serialize(),
                                             context_id=session.context_id)
    stream = serial.column_wise_multi_probe_matching(artifacts.cluster_matrix, request, public, tau=TAU)
    return [np.asarray(serial.ts.ckks_vector_from(session.secret_context, blob).decrypt())[0] > EPS
            for _, _, blob in stream]


def hardened_decisions(artifacts, session, public, cluster_query, match_query, cluster, selector_value):
    g = guard()
    request = serial.MultiFirstRoundRequest(b"", encrypt(cluster_query, session.secret_context).serialize(),
                                            session.context_id)
    response = H.hardened_compare_to_centroids(request, artifacts.centroids, public_session=public,
                                               guard=g, principal="a", probes=1)
    perm = g._tickets[response.ticket_id].secret[0].perm
    selector = np.zeros(len(perm))
    selector[int(np.flatnonzero(perm == cluster)[0])] = selector_value   # attacker knows its position
    second = H.HardenedSecondRoundRequest(response.ticket_id,
                                          encrypt(match_query, session.secret_context).serialize(),
                                          (encrypt(selector, session.secret_context).serialize(),),
                                          session.context_id)
    stream = H.hardened_column_matching(artifacts.cluster_matrix, second, public_session=public,
                                        guard=g, principal="a", tau=TAU)
    return [np.asarray(serial.ts.ckks_vector_from(session.secret_context, blob).decrypt())[0] > EPS
            for _, _, blob in stream]


def target_slot(artifacts):
    sizes = artifacts.cluster_sizes
    cluster = int(np.argmax(sizes))
    return cluster, 0


def assert_randomized(runs):
    runs = np.asarray(runs)
    disagreeing = (runs.min(axis=0) != runs.max(axis=0)).sum()
    # A deterministic answer would give 0; independent coin flips give ~70%.
    assert disagreeing >= runs.shape[1] // 4, runs


def test_norm_amplification(world):
    _, artifacts, session, public = world
    cluster, column = target_slot(artifacts)
    k = len(artifacts.centroids)
    attack, _ = amplified_query(artifacts, cluster, column, 2.0)      # true score 0.5, inflated to 1.0
    one_hot = np.eye(k)[cluster]
    assert legacy_decisions(artifacts, session, public, attack, one_hot)[column]
    cluster_query = artifacts.centroids[cluster]
    padded = np.append(attack, 0.0)              # ||attack|| = 2: no real slack can hide it
    runs = [hardened_decisions(artifacts, session, public, cluster_query, padded, cluster, 1.0)
            for _ in range(3)]
    assert_randomized(runs)


def test_selector_amplification(world):
    _, artifacts, session, public = world
    cluster, column = target_slot(artifacts)
    k = len(artifacts.centroids)
    unit, _ = amplified_query(artifacts, cluster, column, 1.0)          # valid unit query, score 0.5
    assert not legacy_decisions(artifacts, session, public, unit, np.eye(k)[cluster])[column]
    assert legacy_decisions(artifacts, session, public, unit, 2.0 * np.eye(k)[cluster])[column]
    padded = pad_unit_norm(unit)
    honest = hardened_decisions(artifacts, session, public, artifacts.centroids[cluster], padded, cluster, 1.0)
    assert not honest[column]
    runs = [hardened_decisions(artifacts, session, public, artifacts.centroids[cluster], padded, cluster, 2.0)
            for _ in range(3)]
    assert_randomized(runs)


def test_batched_round2_rejects_amplified_lane(world):
    """Batched path: one honest lane keeps its answer, an amplified lane turns to noise."""
    _, artifacts, session, public = world
    cluster, column = target_slot(artifacts)
    k, max_size, d = artifacts.cluster_matrix.shape
    unit, target = amplified_query(artifacts, cluster, column, 1.0)
    lanes_cluster = np.stack([artifacts.centroids[cluster]] * 2)
    layout = make_slot_tile_layout(2)
    decisions = []
    for _ in range(3):
        g = guard()
        first = batched.FeatureStream(session.context_id, layout, lanes_cluster.shape[1],
                                      batched._encrypt_features(lanes_cluster, session.secret_context, layout))
        response, ticket_id = H.hardened_compare_batch_centroids(first, artifacts.centroids, public,
                                                                 guard=g, principal="a", probes=1)
        perms = [mask.perm for mask in g._tickets[ticket_id].secret]
        selectors = np.zeros((2, k))
        for lane in range(2):
            selectors[lane, int(np.flatnonzero(perms[lane] == cluster)[0])] = 1.0
        selectors[1] *= 2.0                                     # lane 1 amplifies via the selector
        match = np.stack([pad_unit_norm(target), pad_unit_norm(unit)])
        sel_stream = batched.FeatureStream(session.context_id, layout, k,
                                           batched._encrypt_features(selectors, session.secret_context, layout))
        match_stream = batched.FeatureStream(session.context_id, layout, d + 1,
                                             batched._encrypt_features(match, session.secret_context, layout))
        out = H.hardened_match_batch(match_stream, sel_stream, artifacts.cluster_matrix, public, guard=g,
                                     principal="a", ticket_id=ticket_id, probes=1, tau=TAU)
        values = batched._decrypt_tiles(out, session.secret_context, layout, max_size)
        decisions.append(values > EPS)
    decisions = np.asarray(decisions)
    assert decisions[:, 0, column].all()                       # honest exact match still hits
    assert_randomized(decisions[:, 1, :])
