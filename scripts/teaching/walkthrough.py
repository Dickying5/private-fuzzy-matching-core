"""End-to-end walkthrough on an 8-record toy list, for the teaching deck.

Uses the repository's own code for every protocol step (encoder, scaler,
cosine k-means, legacy and hardened serial CKKS protocol, QueryGuard) with the
real TenSEAL parameters (N = 8192, [60, 40, 40, 60], scale 2^40). Randomness
that B draws inside the repo functions (masks, permutations) is recorded by
wrapping the samplers, so the deck can show the plaintext decomposition of
every decrypted number.

Run from the repository root:
    python scripts/teaching/walkthrough.py > scripts/teaching/out/walkthrough.json
"""

from __future__ import annotations

import hashlib
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core_ckks"))

import tenseal as ts  # noqa: E402

from ckks.keys import encrypt  # noqa: E402
from config import params  # noqa: E402
from hardening import masking  # noqa: E402
from hardening.guard import BudgetPolicy, QueryGuard  # noqa: E402
from minhash import encoder as mh  # noqa: E402
from multi_attribute import hardened  # noqa: E402
from multi_attribute import protocol as serial  # noqa: E402
from multi_attribute.encoder import (  # noqa: E402
    attribute_similarities, encode_attribute_matrix, encode_record_vectors)
from multi_attribute.hashing import normalize_dob  # noqa: E402
from multi_attribute.schema import resolve_schema  # noqa: E402
from preprocessing.text_cleaner import clean_name_unicode  # noqa: E402

TAU = params.MULTI_ATTRIBUTE_THRESHOLD
EPS = params.MULTI_ATTRIBUTE_DECRYPT_EPS
K = 3

DB = [
    ("B0", "Mohammed Al Rashid", "1975-03-14"),
    ("B1", "Mohammad Rashidi", "1980-07-02"),
    ("B2", "Vladimir Petrov", "1968-11-30"),
    ("B3", "Olga Petrova", "1972-05-21"),
    ("B4", "Zhang Wei", "1985-09-09"),
    ("B5", "Chen Xiaoming", "1990-01-17"),
    ("B6", "María González", "1979-12-05"),
    ("B7", "Juan Carlos Gómez", "1983-04-11"),
]
QUERIES = [
    ("Q1", "Wladimir Petrow", "30.11.1968", "B2", "same person, Polish/German spelling, DD.MM.YYYY birthday"),
    ("Q2", "Muhammad Al-Rasheed", "1975/03/14", "B0", "same person, another transliteration"),
    ("Q3", "Mohammed Rashidi", "1981-02-02", None, "not on the list; near-miss of B0 and B1"),
    ("Q4", "Gomez Juan", "1983-04-11", "B7", "same person, surname first, middle name dropped"),
]


def rec(name, dob):
    return {"name": name, "dob": dob}


def r6(x):
    return float(round(float(x), 6))


def arr(a, nd=6):
    return [float(round(float(v), nd)) for v in np.asarray(a).reshape(-1)]


# ------------------------------------------------------------- recording RNG
class RecordingRNG:
    def __init__(self, inner):
        self.inner, self.log = inner, []

    def uniform(self, a, b):
        v = self.inner.uniform(a, b)
        self.log.append(v)
        return v

    def __getattr__(self, name):
        return getattr(self.inner, name)


def main():
    out: dict = {}
    schema = resolve_schema(None)
    out["schema"] = dict(
        attributes=[dict(name=s.name, kind=s.kind, weight=s.weight, params=s.params) for s in schema.attributes],
        tau=TAU, eps=EPS, cluster_dim=schema.cluster_dim, match_dim=schema.match_dim,
        standardize_cluster=schema.standardize_cluster, k=K,
        ckks=dict(N=params.POLY_MODULUS_DEGREE, coeff_mod_bit_sizes=params.COEFF_MOD_BIT_SIZES,
                  scale_log2=40, slots=params.POLY_MODULUS_DEGREE // 2),
        minhash=dict(shingle=params.SHINGLE_SIZE, max_hash=params.MAX_HASH, seed=params.HASH_SEED,
                     cluster_perms=params.NUM_PERMUTATIONS_CLUSTER, match_perms=params.NUM_PERMUTATIONS_MATCH),
        mask=dict(round2_m=[params.RANDOM_MASK_MIN, params.RANDOM_MASK_MAX],
                  r1_scale=[masking.AFFINE_SCALE_MIN, masking.AFFINE_SCALE_MAX],
                  r1_shift=masking.AFFINE_SHIFT_MAX, check_max=masking.CHECK_MASK_MAX),
    )
    db_records = [rec(n, d) for _, n, d in DB]
    q_records = [rec(n, normalize_dob(d, day_first=True)) for _, n, d, _, _ in QUERIES]
    out["db"] = [dict(id=i, name=n, dob=d) for i, n, d in DB]
    out["queries"] = [dict(id=i, name=n, dob_raw=d, dob=q_records[j]["dob"], truth=t, note=note)
                      for j, (i, n, d, t, note) in enumerate(QUERIES)]

    # ------------------------------------------------------- 1. normalization
    names = {i: n for i, n, _ in DB} | {i: n for i, n, *_ in QUERIES}
    out["normalize"] = {i: clean_name_unicode(n) for i, n in names.items()}

    # ------------------------------------------------------- 2. trigrams + Jaccard
    def grams(name):
        return mh._generate_shingles(name, params.SHINGLE_SIZE)

    tri = {i: sorted(grams(n)) for i, n in names.items()}
    out["trigrams"] = tri

    def jac(a, b):
        A, B = set(tri[a]), set(tri[b])
        return len(A & B) / len(A | B), sorted(A & B), len(A | B)

    pairs = [("Q1", "B2"), ("Q2", "B0"), ("Q3", "B1"), ("Q3", "B0"), ("B2", "B3"), ("B0", "B6")]
    out["jaccard"] = {f"{a}-{b}": dict(j=r6(jac(a, b)[0]), common=jac(a, b)[1], union=jac(a, b)[2])
                      for a, b in pairs}

    # ------------------------------------------------------- 3. MinHash by hand (repo hash family)
    a_full, b_full = mh._hash_family(200)
    out["hash_family_first8"] = dict(a=[int(x) for x in a_full[:8]], b=[int(x) for x in b_full[:8]])
    hand = {}
    for who in ("Q1", "B2"):
        rows = []
        for g in tri[who]:
            h = mh._hash_shingle(g)
            rows.append(dict(gram=g, sha_mod=int(h),
                             perm=[int((int(a_full[k]) * h + int(b_full[k])) % params.MAX_HASH) for k in range(4)]))
        hand[who] = rows
    out["minhash_hand"] = hand
    sig200 = {i: mh.generate_signature(n, 200) for i, n in names.items()}
    out["sig_first8"] = {i: [int(v) for v in s[:8]] for i, s in sig200.items()}

    def equal_frac(a, b, k):
        return float(np.mean(sig200[a][:k] == sig200[b][:k]))

    def raw_cos(a, b, k):
        x, y = sig200[a][:k], sig200[b][:k]
        return float(x @ y / np.linalg.norm(x) / np.linalg.norm(y))

    conv = {}
    for a, b in [("Q1", "B2"), ("Q2", "B0"), ("B0", "B6")]:
        conv[f"{a}-{b}"] = dict(
            true=r6(jac(a, b)[0]),
            equal_frac={k: r6(equal_frac(a, b, k)) for k in (1, 5, 10, 25, 50, 100, 200)},
            raw_cos={k: r6(raw_cos(a, b, k)) for k in (50, 200)})
    out["minhash_convergence"] = conv

    # all DB-DB pairs: true jaccard vs equal-fraction(50) vs repo cosine(50)
    allp = []
    for (i, _, _), (j, _, _) in itertools.combinations(DB, 2):
        allp.append(dict(pair=f"{i}-{j}", jaccard=r6(jac(i, j)[0]), est50=r6(equal_frac(i, j, 50)),
                         repo_cos50=r6(raw_cos(i, j, 50))))
    out["all_db_pairs"] = allp
    out["all_db_pairs_summary"] = dict(
        repo_cos50_min=min(p["repo_cos50"] for p in allp), repo_cos50_median=r6(np.median([p["repo_cos50"] for p in allp])),
        repo_cos50_max=max(p["repo_cos50"] for p in allp),
        jaccard_max=max(p["jaccard"] for p in allp), est50_max=max(p["est50"] for p in allp))

    # ------------------------------------------------------- 4. vectors
    blocks_db = encode_attribute_matrix(db_records, schema)
    blocks_q = encode_attribute_matrix(q_records, schema)
    cl_db, ma_db = encode_record_vectors(db_records, schema)
    cl_q, ma_q = encode_record_vectors(q_records, schema)
    ids_db = [i for i, *_ in DB]
    ids_q = [i for i, *_ in QUERIES]

    def dob_buckets(vec):
        nz = np.flatnonzero(vec)
        return [int(x) for x in nz]

    out["vectors"] = dict(
        name_match_unit_first8={i: arr(blocks_db["name"].match[k][:8]) for k, i in enumerate(ids_db)}
        | {i: arr(blocks_q["name"].match[k][:8]) for k, i in enumerate(ids_q)},
        dob_nonzero={i: dob_buckets(blocks_db["dob"].match[k]) for k, i in enumerate(ids_db)}
        | {i: dob_buckets(blocks_q["dob"].match[k]) for k, i in enumerate(ids_q)},
        dob_amplitude=r6(blocks_db["dob"].match[0][blocks_db["dob"].match[0] > 0][0]),
        weighted_dob_amplitude=r6(ma_db[0][ma_db[0] > 0.3][-1]) if (ma_db[0] > 0.3).any() else None,
        match_norm_sq={i: r6(ma_db[k] @ ma_db[k]) for k, i in enumerate(ids_db)},
        match_dim=int(ma_db.shape[1]), cluster_dim=int(cl_db.shape[1]),
        q1_match_first8=arr(ma_q[0][:8]), q1_match_dob_entries={int(j): r6(ma_q[0][j]) for j in np.flatnonzero(ma_q[0][50:]) + 50},
    )
    # score matrix
    S = ma_q @ ma_db.T
    sims = {}
    for qi, q in enumerate(q_records):
        for di, d in enumerate(db_records):
            s = attribute_similarities(q, d, schema)
            sims[f"{ids_q[qi]}-{ids_db[di]}"] = dict(name=r6(s["name"]), dob=r6(s["dob"]), total=r6(S[qi, di]))
    out["scores"] = sims
    out["score_matrix"] = [arr(row, 4) for row in S]

    # ------------------------------------------------------- 5. offline: scaler + k-means
    arts = serial.prepare_party_b_multi_offline(db_records, cfg=schema, k_mode=K, random_state=42)
    std_db = (cl_db - arts.scaler_mean) / arts.scaler_scale
    std_q = (cl_q - arts.scaler_mean) / arts.scaler_scale
    out["offline"] = dict(
        assignments={ids_db[k]: int(c) for k, c in enumerate(arts.cluster_assignments)},
        sizes=[int(x) for x in arts.cluster_sizes], max_size=int(arts.max_size),
        layout=[[ids_db[int(np.flatnonzero(arts.cluster_assignments == c)[col])]
                 if col < arts.cluster_sizes[c] else None for col in range(arts.max_size)] for c in range(K)],
        centroid_norms=arr(np.linalg.norm(arts.centroids, axis=1)),
        centroid_first6=[arr(c[:6], 4) for c in arts.centroids],
        scaler_mean_first6=arr(arts.scaler_mean[:6], 2), scaler_scale_first6=arr(arts.scaler_scale[:6], 2),
        b2_cluster_first6=arr(cl_db[2][:6], 5), b2_std_first6=arr(std_db[2][:6], 4),
        q1_std_first6=arr(std_q[0][:6], 4),
    )
    # 2-D picture: PCA of standardized vectors (records, centroids, queries)
    allv = np.vstack([std_db, arts.centroids * np.linalg.norm(std_db, axis=1).mean(), std_q])
    mu = std_db.mean(axis=0)
    _, _, vt = np.linalg.svd(std_db - mu, full_matrices=False)
    proj = (allv - mu) @ vt[:2].T
    out["pca"] = dict(db={ids_db[k]: arr(proj[k], 3) for k in range(8)},
                      centroids=[arr(proj[8 + c], 3) for c in range(K)],
                      queries={ids_q[k]: arr(proj[8 + K + k], 3) for k in range(len(ids_q))})
    plain_r1 = std_q @ arts.centroids.T
    out["round1_plain"] = {ids_q[k]: arr(plain_r1[k], 4) for k in range(len(ids_q))}
    # which cluster holds the true record, and its rank
    ranks = {}
    for k, (qid, *_rest) in enumerate(QUERIES):
        truth = QUERIES[k][3]
        order = [int(c) for c in np.argsort(plain_r1[k])[::-1]]
        tc = int(arts.cluster_assignments[ids_db.index(truth)]) if truth else None
        ranks[qid] = dict(order=order, true_cluster=tc, true_rank=(order.index(tc) + 1) if truth else None)
    out["round1_rank"] = ranks

    # scaler leak observation: DOB bucket means
    dob_off = 200
    mean_dob = arts.scaler_mean[dob_off:]
    def bucket_means(dob):
        v = encode_attribute_matrix([rec("x", dob)], schema)["dob"].cluster[0]
        idx = np.flatnonzero(v)
        return [dict(bucket=int(j), mean=r6(mean_dob[j])) for j in idx]
    out["scaler_leak"] = dict(
        in_list=bucket_means("1968-11-30"), not_in_list=bucket_means("1968-12-01"),
        nonzero_dob_mean_slots=int((mean_dob > 0).sum()), dob_slots=int(mean_dob.size))

    # ------------------------------------------------------- 6. CKKS context facts
    sess = serial.create_multi_client_session()
    pub = serial.accept_multi_public_session(sess.public_context_bytes)
    secret_bytes = sess.secret_context.serialize(save_secret_key=True, save_galois_keys=False, save_relin_keys=False)
    enc_cl = encrypt(std_q[0], sess.secret_context)
    enc_ma = encrypt(ma_q[0], sess.secret_context)
    dec_cl = np.array(enc_cl.decrypt())
    out["ckks_real"] = dict(
        public_context_bytes=len(sess.public_context_bytes),
        context_id=sess.context_id[:16],
        ct_cluster_bytes=len(enc_cl.serialize()), ct_match_bytes=len(enc_ma.serialize()),
        fresh_decrypt_max_err=float(np.max(np.abs(dec_cl - std_q[0]))),
        fresh_first4=arr(dec_cl[:4], 10), plain_first4=arr(std_q[0][:4], 10),
        total_modulus_bits=sum(params.COEFF_MOD_BIT_SIZES),
    )

    # ------------------------------------------------------- 7. Legacy serial protocol, all queries
    rng_log = RecordingRNG(serial._RNG)
    serial._RNG = rng_log
    legacy = {}
    for k, q in enumerate(q_records):
        first, state = serial.prepare_party_a_multi_query(q, arts, cfg=schema, session=sess)
        t0 = time.perf_counter()
        enc_scores = serial.compare_multi_to_centroids(first, arts.centroids, public_session=pub)
        r1 = serial._decrypt_centroid_scores(enc_scores, state)
        req2, probed = serial.choose_multi_clusters(enc_scores, state, probes=1)
        rng_log.log.clear()
        cols = []
        for probe, col, blob in serial.column_wise_multi_probe_matching(arts.cluster_matrix, req2, pub, tau=TAU):
            m = rng_log.log[-1]
            v = float(np.array(ts.ckks_vector_from(sess.secret_context, blob).decrypt())[0])
            cand = arts.cluster_matrix[probed[probe], col]
            s = float(cand @ ma_q[k])
            rid = out["offline"]["layout"][probed[probe]][col]
            cols.append(dict(probe=probe, col=col, record=rid, m=r6(m), score=r6(s), expected=r6(m * (s - TAU)),
                             decrypted=float(v), err=float(v - m * (s - TAU)), hit=bool(v > EPS)))
        legacy[ids_q[k]] = dict(round1_decrypted=arr(r1, 8), round1_err=float(np.max(np.abs(r1 - plain_r1[k]))),
                                probed=list(probed), round2=cols, seconds=r6(time.perf_counter() - t0),
                                down1_bytes=sum(map(len, enc_scores)), ct_score_bytes=len(blob),
                                hit=any(c["hit"] for c in cols))
    out["legacy"] = legacy
    # Q4 again with every cluster probed (k = 3): exhaustive probing
    k4 = ids_q.index("Q4")
    first, state = serial.prepare_party_a_multi_query(q_records[k4], arts, cfg=schema, session=sess)
    enc_scores = serial.compare_multi_to_centroids(first, arts.centroids, public_session=pub)
    req2, probed = serial.choose_multi_clusters(enc_scores, state, probes=K)
    rows = []
    for probe, col, blob in serial.column_wise_multi_probe_matching(arts.cluster_matrix, req2, pub, tau=TAU):
        m = rng_log.log[-1]
        v = float(np.array(ts.ckks_vector_from(sess.secret_context, blob).decrypt())[0])
        rid = out["offline"]["layout"][probed[probe]][col]
        s_ = float(arts.cluster_matrix[probed[probe], col] @ ma_q[k4])
        rows.append(dict(probe=probe, cluster=int(probed[probe]), col=col, record=rid, score=r6(s_),
                         decrypted=r6(v), hit=bool(v > EPS)))
    out["legacy_Q4_all_probes"] = dict(probed=[int(c) for c in probed], round2=rows,
                                       scanned=len(rows), hit=any(r["hit"] for r in rows))

    # ------------------------------------------------------- 8. Hardened serial protocol, all queries
    recorded_masks, recorded_checks = [], []
    orig_sample, orig_check = hardened.sample_rank_mask, hardened.check_masks

    def rec_sample(k):
        m = orig_sample(k)
        recorded_masks.append(m)
        return m

    def rec_check(count, bound=masking.CHECK_MASK_MAX):
        r = orig_check(count, bound)
        recorded_checks.append(r)
        return r

    hardened.sample_rank_mask, hardened.check_masks = rec_sample, rec_check
    guard = QueryGuard(BudgetPolicy(max_queries_per_window=1000, max_probes=3))
    hard = {}
    for k, q in enumerate(q_records):
        recorded_masks.clear()
        first, state = hardened.hardened_prepare_query(q, arts, cfg=schema, session=sess)
        resp = hardened.hardened_compare_to_centroids(first, arts.centroids, public_session=pub, guard=guard,
                                                      principal="bankA", probes=1)
        mask = recorded_masks[0]
        r1 = serial._decrypt_centroid_scores(list(resp.masked_scores), serial.MultiPartyAState(sess.secret_context, None))
        req2, positions = hardened.hardened_choose_positions(resp, state, probes=1)
        rng_log.log.clear()
        recorded_checks.clear()
        stream = hardened.hardened_column_matching(arts.cluster_matrix, req2, public_session=pub, guard=guard,
                                                   principal="bankA", tau=TAU)
        cols = []
        padded = masking.pad_unit_norm(ma_q[k])
        for probe, col, blob in stream:
            m = rng_log.log[-1]
            r = recorded_checks[-1]
            v = float(np.array(ts.ckks_vector_from(sess.secret_context, blob).decrypt())[0])
            cluster = int(mask.perm[positions[probe]])
            cand = arts.cluster_matrix[cluster, col]
            s = float(cand @ ma_q[k])
            rid = out["offline"]["layout"][cluster][col]
            cols.append(dict(probe=probe, col=col, record=rid, m=r6(m), score=r6(s), expected=r6(m * (s - TAU)),
                             check_r=arr(r, 3), decrypted=float(v), err=float(v - m * (s - TAU)), hit=bool(v > EPS)))
        hard[ids_q[k]] = dict(perm=[int(x) for x in mask.perm], a=r6(mask.scale), b=r6(mask.shift),
                              masked_decrypted=arr(r1, 4), masked_plain=arr(mask.apply_plain(plain_r1[k]), 4),
                              positions=list(positions), cluster_of_position=[int(mask.perm[p]) for p in positions],
                              padded_slack=r6(padded[-1]), padded_norm=r6(np.linalg.norm(padded)),
                              round2=cols, hit=any(c["hit"] for c in cols))
    out["hardened"] = hard
    out["audit_log_entries"] = len(guard.audit._memory)
    out["audit_log_first"] = json.loads(guard.audit._memory[0]) if guard.audit._memory else None

    # ------------------------------------------------------- 9. Attacks
    att = {}
    # 9a. e_i probe on legacy Round 1: read centroid coordinates
    probe_dims = [0, 1, 2, 200 + 95, 200 + 55]
    rec_vals = []
    for t in probe_dims:
        e = np.zeros(schema.cluster_dim)
        e[t] = 1.0
        req = serial.MultiFirstRoundRequest(b"", encrypt(e, sess.secret_context).serialize(), sess.context_id)
        enc_scores = serial.compare_multi_to_centroids(req, arts.centroids, public_session=pub)
        st = serial.MultiPartyAState(sess.secret_context, None)
        vals = serial._decrypt_centroid_scores(enc_scores, st)
        rec_vals.append(dict(dim=t, recovered=arr(vals, 6), true=arr(arts.centroids[:, t], 6)))
    att["ei_legacy"] = rec_vals
    # same probe on hardened Round 1
    hv = []
    for t in probe_dims[:3]:
        e = np.zeros(schema.cluster_dim)
        e[t] = 1.0
        recorded_masks.clear()
        req = serial.MultiFirstRoundRequest(b"", encrypt(e, sess.secret_context).serialize(), sess.context_id)
        resp = hardened.hardened_compare_to_centroids(req, arts.centroids, public_session=pub, guard=guard,
                                                      principal="bankA", probes=1)
        vals = serial._decrypt_centroid_scores(list(resp.masked_scores), serial.MultiPartyAState(sess.secret_context, None))
        mk = recorded_masks[0]
        hv.append(dict(dim=t, seen=arr(vals, 3), perm=[int(x) for x in mk.perm], a=r6(mk.scale), b=r6(mk.shift),
                       true=arr(arts.centroids[:, t], 6)))
    att["ei_hardened"] = hv

    # 9b. norm amplification on legacy Round 2 (Q3, single probe on its top cluster)
    k3 = 2
    q3 = q_records[k3]
    first, state = serial.prepare_party_a_multi_query(q3, arts, cfg=schema, session=sess)
    enc_scores = serial.compare_multi_to_centroids(first, arts.centroids, public_session=pub)
    _, probed3 = serial.choose_multi_clusters(enc_scores, state, probes=1)
    c3 = probed3[0]
    members = [r for r in out["offline"]["layout"][c3] if r is not None]
    best_true = max(S[k3, ids_db.index(r)] for r in members)
    best_rec = max(members, key=lambda r: S[k3, ids_db.index(r)])

    def legacy_hit_with_lambda(lam):
        st = serial.MultiPartyAState(sess.secret_context, encrypt(lam * ma_q[k3], sess.secret_context), sess.context_id)
        sel = np.zeros(K)
        sel[c3] = 1.0
        req = serial.MultiSecondRoundRequest(st.encrypted_match_query.serialize(),
                                             encrypt(sel, sess.secret_context).serialize(), (), sess.context_id)
        hit, vals = False, []
        for _, col, blob in serial.column_wise_multi_probe_matching(arts.cluster_matrix, req, pub, tau=TAU):
            v = float(np.array(ts.ckks_vector_from(sess.secret_context, blob).decrypt())[0])
            vals.append(v)
            hit |= v > EPS
        return hit, vals

    lo, hi = 1.0, 3.0
    trace = []
    for _ in range(14):
        mid = (lo + hi) / 2
        hit, _ = legacy_hit_with_lambda(mid)
        trace.append(dict(lam=r6(mid), hit=hit))
        if hit:
            hi = mid
        else:
            lo = mid
    att["norm_amp_legacy"] = dict(query="Q3", cluster=c3, members=members, best_record=best_rec,
                                  true_best_score=r6(best_true), lambda_star=r6(hi),
                                  recovered_score=r6(TAU / hi), trace=trace, queries_used=len(trace))
    # hardened: amplified query lam = 1.3 (A pads after scaling: norm > 1 is impossible to pad, so it sends unpadded*lam)
    first, state = hardened.hardened_prepare_query(q3, arts, cfg=schema, session=sess)
    recorded_masks.clear()
    resp = hardened.hardened_compare_to_centroids(first, arts.centroids, public_session=pub, guard=guard,
                                                  principal="bankA", probes=1)
    mask = recorded_masks[0]
    req2, positions = hardened.hardened_choose_positions(resp, state, probes=1)
    lam = 1.3
    padded = masking.pad_unit_norm(ma_q[k3])
    cheat = lam * padded
    req2 = hardened.HardenedSecondRoundRequest(req2.ticket_id, encrypt(cheat, sess.secret_context).serialize(),
                                               req2.encrypted_selectors, req2.context_id)
    rng_log.log.clear(); recorded_checks.clear()
    vals = []
    for probe, col, blob in hardened.hardened_column_matching(arts.cluster_matrix, req2, public_session=pub,
                                                               guard=guard, principal="bankA", tau=TAU):
        v = float(np.array(ts.ckks_vector_from(sess.secret_context, blob).decrypt())[0])
        cluster = int(mask.perm[positions[probe]])
        s = float(arts.cluster_matrix[cluster, col] @ ma_q[k3])
        r = recorded_checks[-1]
        vals.append(dict(col=col, record=out["offline"]["layout"][cluster][col], honest_score=r6(s),
                         cheat_score=r6(lam * s), m=r6(rng_log.log[-1]), r_norm=r6(r[-1]),
                         norm_dev=r6(lam ** 2 - 1), decrypted=r6(v)))
    att["norm_amp_hardened"] = dict(lam=lam, outputs=vals)

    # 9c. selector 2*e_c on legacy
    sel_res = {}
    for label, coef in (("one_hot", 1.0), ("doubled", 2.0)):
        sel = np.zeros(K)
        sel[c3] = coef
        req = serial.MultiSecondRoundRequest(encrypt(ma_q[k3], sess.secret_context).serialize(),
                                             encrypt(sel, sess.secret_context).serialize(), (), sess.context_id)
        rng_log.log.clear()
        rows = []
        for _, col, blob in serial.column_wise_multi_probe_matching(arts.cluster_matrix, req, pub, tau=TAU):
            v = float(np.array(ts.ckks_vector_from(sess.secret_context, blob).decrypt())[0])
            m = rng_log.log[-1]
            rows.append(dict(col=col, record=out["offline"]["layout"][c3][col], m=r6(m), decrypted=r6(v),
                             unmasked=r6(v / m + TAU)))
        sel_res[label] = rows
    att["selector_legacy"] = sel_res
    # hardened with doubled selector
    first, state = hardened.hardened_prepare_query(q3, arts, cfg=schema, session=sess)
    recorded_masks.clear()
    resp = hardened.hardened_compare_to_centroids(first, arts.centroids, public_session=pub, guard=guard,
                                                  principal="bankA", probes=1)
    req2, positions = hardened.hardened_choose_positions(resp, state, probes=1)
    sel = np.zeros(K)
    sel[positions[0]] = 2.0
    req2 = hardened.HardenedSecondRoundRequest(req2.ticket_id, req2.encrypted_match_query,
                                               (encrypt(sel, sess.secret_context).serialize(),), req2.context_id)
    vals = []
    recorded_checks.clear()
    for probe, col, blob in hardened.hardened_column_matching(arts.cluster_matrix, req2, public_session=pub,
                                                               guard=guard, principal="bankA", tau=TAU):
        r = recorded_checks[-1]
        vals.append(dict(col=col, decrypted=r6(float(np.array(ts.ckks_vector_from(sess.secret_context, blob).decrypt())[0])),
                         r_binary_at_c=r6(r[positions[0]]), r_sum=r6(r[K])))
    att["selector_hardened"] = dict(position=positions[0], outputs=vals,
                                    binary_term="s(s-1) = 2 at the doubled entry", sum_term="(sum s - 1)^2 = 1")
    out["attacks"] = att

    # ------------------------------------------------------- 10. Hit token for Q1 (hardened)
    h1 = out["hardened"]["Q1"]
    hits = [c for c in h1["round2"] if c["hit"]]
    if hits:
        c = hits[0]
        pos = h1["positions"][c["probe"]]
        out["token_Q1"] = dict(lane=0, probe=c["probe"], position=pos, column=c["col"],
                               perm_maps_to_cluster=int(h1["perm"][pos]), record=c["record"],
                               plaintext_recheck_score=c["score"], tau=TAU)

    # ------------------------------------------------------- 11. three-way output idea (PR #3, not merged): toy arithmetic
    y = h1["round2"][0]["score"] - TAU if h1["round2"] else 0.0
    out["threeway_toy"] = dict(note="arithmetic only; PR #3 code not run here",
                               y=r6(y), r_example=123456.789012, a=r6(y + 123456.789012))
    json.dump(out, sys.stdout, indent=1, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


if __name__ == "__main__":
    main()
