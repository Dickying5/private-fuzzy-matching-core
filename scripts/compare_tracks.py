"""Same-footing comparison of the two tracks' screening quality, in plaintext.

    python scripts/compare_tracks.py --records 4000 --calib 1500 --test 1500

Both tracks compute (or are designed to compute) the same plaintext score
exactly: the CKKS path's buckets equal the plaintext reference, and the
weighted PSI run matched a plaintext full scan 200/200. So screening quality
can be compared without running either protocol; what differs is which
(query, record) pairs each track ever scores:

* CKKS: only records in the top-p clusters chosen in Round 1 (p = 3 today).
* Weighted PSI: only pairs that share an exact-field blocking key. Blocking is
  a necessary condition of score >= tau, so it is lossless, but only while tau
  is above the largest weight of a fuzzy field (here the name weight): below
  that, a name alone can reach tau and exact blocking has nothing to block on
  (weighted_psi_protocol.guarded_patterns refuses such thresholds).
* Single-attribute approximate PSI: a name-only candidate filter. Modelled
  here by MinHash band LSH as a stand-in for the projection + representative
  filter of ePrint 2024/682 (same idea: a pair survives if some hashed
  representative collides); the C++ filter itself is not built here.

And it compares scoring functions, on a full scan, to see how much of the
recall/review-load problem comes from the score rather than the protocol:

* current: the repo encoder (name 0.70 as L2-normalised raw MinHash values,
  DOB 0.30 as exact hash blocks), what both tracks use today;
* jaccard: same signatures, but the name similarity is the fraction of equal
  MinHash coordinates (the actual Jaccard estimator);
* fieldwise: jaccard on a phonetically folded, token-sorted name plus the raw
  name, DOB with partial credit (year, month, day, and day/month swap),
  missing DOB scored neutrally, weights fitted on the calibration split.

All three are dot products of per-record feature vectors, so CKKS can
evaluate them (at a larger slot count for the one-hot MinHash); in a garbled
circuit the equality tests are cheaper than today's 50 Q16 multiplications.

Synthetic names from scripts/bench_three_way.py; not a substitute for a real
watchlist evaluation.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core_ckks"))
sys.path.insert(0, str(ROOT / "scripts"))

import bench_three_way as gen  # noqa: E402
from minhash.encoder import batch_encode  # noqa: E402
from multi_attribute import protocol as serial  # noqa: E402
from multi_attribute.encoder import encode_record_vectors  # noqa: E402

K = 50  # MinHash coordinates, as in match_dim for names today


# ---------------------------------------------------------------- features

PHONETIC = [("kh", "h"), ("ph", "f"), ("ck", "k"), ("w", "v"), ("ou", "u"), ("oo", "u"),
            ("ee", "i"), ("y", "i"), ("j", "i"), ("q", "k"), ("c", "k"), ("z", "s"), ("x", "ks")]


def fold(word: str) -> str:
    """Crude transliteration-tolerant key: common digraphs, vowels -> 'a', no doubles."""
    for a, b in PHONETIC:
        word = word.replace(a, b)
    out = []
    for ch in word:
        ch = "a" if ch in "aeiou" else ch
        if not out or out[-1] != ch:
            out.append(ch)
    return "".join(out)


def name_views(name: str) -> tuple[str, str]:
    tokens = name.split()
    return " ".join(sorted(tokens)), " ".join(sorted(fold(t) for t in tokens))


def signatures(names):
    return batch_encode(list(names), K).astype(np.int64)


def jaccard_matrix(q_sig, d_sig):
    """Fraction of equal MinHash coordinates; what a one-hot encoding's dot product gives."""
    out = np.zeros((len(q_sig), len(d_sig)))
    for j in range(K):
        out += q_sig[:, j][:, None] == d_sig[:, j][None, :]
    return out / K


def dob_parts(dob):
    if dob is None:
        return None
    y, m, d = dob.split("-")
    return y, m, d


def dob_features(q, d):
    """Per-pair DOB partial-credit features: [exact, year, month&day any order, missing]."""
    qp, dp = dob_parts(q), dob_parts(d)
    if qp is None or dp is None:
        return (0.0, 0.0, 0.0, 1.0)
    exact = float(qp == dp)
    year = float(qp[0] == dp[0])
    md = float(sorted(qp[1:]) == sorted(dp[1:]))
    return (exact, year, md, 0.0)


def dob_matrix(queries, db, weights):
    """Sum of weighted DOB features for every pair (vectorised over the db)."""
    w_exact, w_year, w_md, w_missing = weights
    dy = np.asarray([p[0] if p else "" for p in map(dob_parts, (r.dob for r in db))])
    dm = np.asarray(["-".join(sorted(p[1:])) if p else "" for p in map(dob_parts, (r.dob for r in db))])
    dfull = np.asarray([r.dob or "" for r in db])
    dmiss = np.asarray([r.dob is None for r in db])
    out = np.zeros((len(queries), len(db)))
    for i, q in enumerate(queries):
        if q.dob is None:
            out[i] = w_missing
            continue
        y, m, d = dob_parts(q.dob)
        md = "-".join(sorted((m, d)))
        row = w_exact * (dfull == q.dob) + w_year * (dy == y) + w_md * (dm == md)
        row[dmiss] = w_missing
        out[i] = row
    return out


# ------------------------------------------------------------------ scores

def current_scores(queries, db):
    _, qm = encode_record_vectors(list(queries), serial.resolve_schema(None))
    _, dm = encode_record_vectors(list(db), serial.resolve_schema(None))
    return qm @ dm.T


def jaccard_scores(queries, db, q_sig, d_sig):
    """Name 0.70 x Jaccard + DOB 0.30 x exact; DOB as the repo encodes it."""
    name = jaccard_matrix(q_sig, d_sig)
    dob = dob_matrix(queries, db, (1.0, 0.0, 0.0, 0.0))
    return 0.7 * name + 0.3 * dob, name


class Fieldwise:
    """Feature blocks: raw-name Jaccard, folded token-sorted Jaccard, DOB parts."""

    def __init__(self, db):
        self.db = db
        self.raw = signatures(r.name for r in db)
        self.folded = signatures(name_views(r.name)[1] for r in db)
        self.w = None

    def blocks(self, queries, q_raw=None):
        q_raw = signatures(q.name for q in queries) if q_raw is None else q_raw
        q_fold = signatures(name_views(q.name)[1] for q in queries)
        raw = jaccard_matrix(q_raw, self.raw)
        folded = jaccard_matrix(q_fold, self.folded)
        dob = [dob_matrix(queries, self.db, e) for e in np.eye(4)]
        return [raw, folded, *dob]

    def fit(self, queries, truth, blocks):
        """Logistic regression on true pairs vs each query's 5 hardest impostors."""
        from sklearn.linear_model import LogisticRegression
        x, y = [], []
        base = 0.5 * blocks[0] + 0.5 * blocks[1]
        for i, t in enumerate(truth):
            order = np.argsort(base[i])[::-1][:6]
            for j in order:
                if t is not None and j == t:
                    continue
                x.append([b[i, j] for b in blocks]); y.append(0)
            if t is not None:
                x.append([b[i, t] for b in blocks]); y.append(1)
        model = LogisticRegression(max_iter=2000).fit(np.asarray(x), np.asarray(y))
        w = np.maximum(model.coef_[0], 0.0)
        self.w = w / w.sum()
        return self.w

    def score(self, blocks):
        return sum(wi * b for wi, b in zip(self.w, blocks))


def drop_negative_dobs(queries, truth, rng, rate=0.05):
    """The generator drops DOB only on true-match queries (5%); do the same on the
    others, or a missing DOB would itself identify a true match."""
    out = [q if t is not None or rng.random() >= rate else gen.MatchRecord(q.name, None)
           for q, t in zip(queries, truth)]
    return out, truth


# ----------------------------------------------------------------- metrics

def split_scores(full, truth):
    pos = np.asarray([t is not None for t in truth])
    true = np.asarray([full[i, t] if t is not None else np.nan for i, t in enumerate(truth)])
    lane = full.max(axis=1)
    return true[pos], lane[~pos], lane[pos]


def auc(pos, neg):
    from sklearn.metrics import roc_auc_score
    # Only pairs that were scored; a query with no candidate at all scores as -1.
    pos, neg = pos[np.isfinite(pos)], np.where(np.isfinite(neg), neg, -1.0)
    return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))


def operating_points(c_true, c_neg, t_true, t_neg, t_lane_pos):
    """Recall-target cut (99%, empirical, from calibration) and the F1 cut."""
    out = {}
    finite = c_true[np.isfinite(c_true)]
    for target in (0.95, 0.99):
        # Allowed misses counted over ALL positives, so unreachable ones use up budget.
        miss = int(np.floor((1 - target) * len(c_true)))
        unreachable = int(np.sum(~np.isfinite(c_true)))
        if unreachable > miss:
            out[f"recall_{int(target*100)}"] = dict(infeasible=True,
                                                     unreachable_share=round(unreachable / len(c_true), 4))
            continue
        tau = float(np.sort(finite)[miss - unreachable]) if miss - unreachable < len(finite) else float(finite.min())
        out[f"recall_{int(target*100)}"] = dict(
            tau=round(tau, 4),
            test_recall=round(float(np.mean(t_true >= tau)), 4),
            unrelated_sent_to_review=round(float(np.mean(t_neg >= tau)), 4))
    best, best_f1 = None, -1
    for tau in np.unique(np.r_[c_true[np.isfinite(c_true)], c_neg[np.isfinite(c_neg)]]):
        tp = np.sum(c_true >= tau); fp = np.sum(c_neg >= tau); fn = len(c_true) - tp
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        if f1 > best_f1:
            best, best_f1 = float(tau), f1
    out["f1_cut"] = dict(tau=round(best, 4), test_recall=round(float(np.mean(t_true >= best)), 4),
                         unrelated_alerted=round(float(np.mean(t_neg >= best)), 4))
    return out


def summarize(name, c_full, c_truth, t_full, t_truth, routed=None):
    if routed is not None:  # records outside the probed clusters are never scored
        c_full = np.where(routed[0], c_full, -np.inf)
        t_full = np.where(routed[1], t_full, -np.inf)
    c_true, c_neg, c_lpos = split_scores(c_full, c_truth)
    t_true, t_neg, t_lpos = split_scores(t_full, t_truth)
    res = dict(scoring=name, auc_true_vs_unrelated=round(auc(t_true, t_neg), 4),
               true_matches_never_scored=round(float(np.mean(~np.isfinite(t_true))), 4),
               **operating_points(c_true, c_neg, t_true, t_neg, c_lpos))
    return res


# ----------------------------------------------------------------- routing

def routing_mask(queries, artifacts, probes):
    """(query, record) mask: True where the record sits in one of the query's top-p clusters.

    Same Round-1 rule as threeway_calibration.plaintext_lane_scores.
    """
    cluster, _ = encode_record_vectors(list(queries), artifacts.schema)
    std = (cluster - artifacts.scaler_mean) / artifacts.scaler_scale
    top = np.argsort(std @ artifacts.centroids.T, axis=1)[:, ::-1][:, :probes]
    assign = np.asarray(artifacts.cluster_assignments)
    return (assign[None, None, :] == top[:, :, None]).any(axis=1)


def lsh_mask(q_sig, d_sig, bands, rows):
    """Name-only band LSH: candidate iff some band of `rows` coordinates is equal.

    Each band value is an exact key, which is what a PSI lookup handles natively.
    """
    hit = np.zeros((len(q_sig), len(d_sig)), dtype=bool)
    for b in range(bands):
        eq = np.ones_like(hit)
        for j in range(b * rows, (b + 1) * rows):
            eq &= q_sig[:, j][:, None] == d_sig[:, j][None, :]
        hit |= eq
    return hit


def lsh_candidates(q_sig, d_sig, bands, rows, truth):
    hit = lsh_mask(q_sig, d_sig, bands, rows)
    pos = [i for i, t in enumerate(truth) if t is not None]
    found = np.mean([hit[i, truth[i]] for i in pos])
    return dict(bands=bands, rows=rows, true_match_kept=round(float(found), 4),
                candidates_per_query=round(float(hit.sum(axis=1).mean()), 1))


# -------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=int, default=4000)
    ap.add_argument("--calib", type=int, default=1500)
    ap.add_argument("--test", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    db = [gen.person(rng) for _ in range(args.records)]
    calib_q, calib_t = drop_negative_dobs(*gen.make_queries(db, rng, args.calib), rng)
    test_q, test_t = drop_negative_dobs(*gen.make_queries(db, rng, args.test), rng)
    artifacts = serial.prepare_party_b_multi_offline(db)
    result = dict(setup=dict(records=args.records, calibration_queries=args.calib, test_queries=args.test,
                             clusters=int(artifacts.cluster_matrix.shape[0]),
                             max_cluster_size=int(artifacts.max_size)))

    # Scores (full scan) for each scoring function.
    c_cur, t_cur = current_scores(calib_q, db), current_scores(test_q, db)
    d_sig = signatures(r.name for r in db)
    c_sig, t_sig = signatures(q.name for q in calib_q), signatures(q.name for q in test_q)
    c_jac, c_name = jaccard_scores(calib_q, db, c_sig, d_sig)
    t_jac, _ = jaccard_scores(test_q, db, t_sig, d_sig)
    fw = Fieldwise(db)
    c_blocks, t_blocks = fw.blocks(calib_q, c_sig), fw.blocks(test_q, t_sig)
    weights = fw.fit(calib_q, calib_t, c_blocks)
    c_fw, t_fw = fw.score(c_blocks), fw.score(t_blocks)
    result["fieldwise_weights"] = dict(zip(["name_raw", "name_folded_sorted", "dob_exact", "dob_year",
                                            "dob_day_month_any_order", "dob_missing"],
                                           [round(float(w), 3) for w in weights]))

    # Name-block separation under today's encoding (why the score is the bottleneck).
    _, qm = encode_record_vectors(list(test_q[:300]), serial.resolve_schema(None))
    _, dm = encode_record_vectors(list(db[:300]), serial.resolve_schema(None))
    name_cos = (qm[:, :50] @ dm[:, :50].T) / 0.7  # name block carries weight 0.7
    result["name_block_today"] = dict(
        unrelated_pairs_median=round(float(np.median(name_cos)), 3),
        unrelated_pairs_p99=round(float(np.quantile(name_cos, 0.99)), 3),
        note="cosine of L2-normalised raw MinHash values; 1.0 = identical, unrelated names sit near 0.5")

    # 1. Scoring on a full scan (no candidate loss).
    result["full_scan"] = [summarize("current", c_cur, calib_t, t_cur, test_t),
                           summarize("jaccard", c_jac, calib_t, t_jac, test_t),
                           summarize("fieldwise", c_fw, calib_t, t_fw, test_t)]

    # 2. CKKS: Round-1 cluster routing decides which records are scored.
    ckks = []
    for p in (3, 10):
        masks = (routing_mask(calib_q, artifacts, p), routing_mask(test_q, artifacts, p))
        for name, c, t in (("current", c_cur, t_cur), ("fieldwise", c_fw, t_fw)):
            ckks.append(dict(probes=p, **summarize(name, c, calib_t, t, test_t, routed=masks)))
    result["ckks_routing"] = ckks

    # 3. Weighted PSI: exact-field blocking is lossless only for tau above the name weight.
    pos_t = [i for i, t in enumerate(test_t) if t is not None]
    dob_equal = np.mean([test_q[i].dob is not None and test_q[i].dob == db[test_t[i]].dob for i in pos_t])
    result["weighted_psi_blocking"] = dict(
        tau_floor_current_weights=0.70,
        true_matches_with_exact_dob=round(float(dob_equal), 4),
        note=("Above tau=0.70 every alert needs an exact DOB match, so recall can never exceed this share; "
              "below 0.70 the name alone can alert and exact blocking has no key. Compare with the tau "
              "each scoring needs for 99% recall in full_scan."))

    # 4. Single-attribute approximate PSI stand-in: name-only band LSH.
    result["name_lsh_filter"] = [lsh_candidates(t_sig, d_sig, b, r, test_t)
                                 for b, r in ((50, 1), (25, 2), (16, 3), (10, 5))]

    # 5. PSI with fuzzy keys: candidates = name LSH bands OR exact DOB, scored fieldwise.
    folded_d = fw.folded
    keyed = []
    for label, views in (("raw name 25x2", ((d_sig, 25, 2),)),
                         ("raw+folded name 16x3", ((d_sig, 16, 3), (folded_d, 16, 3)))):
        masks = []
        for queries, q_raw in ((calib_q, c_sig), (test_q, t_sig)):
            q_fold = signatures(name_views(q.name)[1] for q in queries)
            m = np.zeros((len(queries), len(db)), dtype=bool)
            for d, b, r in views:
                m |= lsh_mask(q_raw if d is d_sig else q_fold, d, b, r)
            m |= dob_matrix(queries, db, (1.0, 0.0, 0.0, 0.0)) > 0
            masks.append(m)
        keyed.append(dict(keys=label + " + exact DOB",
                          candidates_per_query=round(float(masks[1].sum(axis=1).mean()), 1),
                          **summarize("fieldwise", c_fw, calib_t, t_fw, test_t, routed=tuple(masks))))
    result["psi_fuzzy_keys"] = keyed

    print(json.dumps(result, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
