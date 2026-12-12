#!/usr/bin/env python
"""Feasibility check: how much of Party B's database does Round 1 leak to Party A?

Protocol under test: the clustered two-round CKKS protocol in ``core_ckks``
(arXiv:2407.19979 design plus this project's multi-attribute Schema V2).

What Party A legitimately holds, per the code:
  * B's StandardScaler mean/scale (``party_b/offline_prep.py::fit_scaler`` exposes
    them so A can standardize its queries);
  * for every query q, the decrypted Round-1 scores ``<(q - mu) / sd, c_j>`` for all
    k centroids (``compare_multi_to_centroids`` + ``_decrypt_centroid_scores``; no mask).

Simulation: because the secure protocol reproduces plaintext scores up to CKKS
noise, Round 1 is simulated in plaintext as ``S = Q_std @ C.T + noise``. The CKKS
noise level is measured with the real TenSEAL code path (``--spotcheck``).

Attacks (all run offline by A, after the queries; no Round 2 needed):
  * passive: least-squares on A's own query stream (ordinary screening traffic);
  * active: A encrypts standardized basis vectors instead of names (d queries).

Leakage metrics, always on targets that A never queried:
  * name membership (is this exact name in B?);
  * attribute membership (is a person with this DOB/phone/city tuple in B?);
  * closeness: correlation between A's max Round-1 score and the true best
    match similarity in B, on queries that were *not* hits.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1] / "core_ckks"
sys.path.insert(0, str(CORE))
sys.path.insert(0, str(HERE))

from multi_attribute.encoder import encode_record_vectors  # noqa: E402
from multi_attribute.model import AttributeRecord  # noqa: E402
from multi_attribute.protocol import prepare_party_b_multi_offline  # noqa: E402
from multi_attribute.schema import AttributeSchema  # noqa: E402
from synth_data import PopulationGenerator  # noqa: E402

MULTI_SCHEMA_JSON = CORE / "config" / "examples" / "fused_multilingual_10k_multi_attribute.json"
NAME_ONLY_SCHEMA = {
    "similarity_threshold": 0.9,
    "name_attribute": "name",
    "standardize_cluster": True,
    "attributes": [
        {"name": "name", "kind": "fuzzy_text", "weight": 1.0, "cluster_dim": 200, "match_dim": 50}
    ],
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def records(people) -> list[AttributeRecord]:
    return [AttributeRecord(p.values(), p.pid) for p in people]


def tpr_at_fpr(pos: np.ndarray, neg: np.ndarray, fpr: float) -> float:
    thr = np.quantile(neg, 1.0 - fpr)
    return float(np.mean(pos > thr))


def mia_metrics(pos: np.ndarray, neg: np.ndarray) -> dict[str, float]:
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    s = np.r_[pos, neg]
    return {
        "auc": float(roc_auc_score(y, s)),
        "tpr@1%fpr": tpr_at_fpr(pos, neg, 0.01),
        "tpr@0.1%fpr": tpr_at_fpr(pos, neg, 0.001),
    }


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    return float(np.corrcoef(ra, rb)[0, 1])


# ---------------------------------------------------------------------------
# Attack primitives
# ---------------------------------------------------------------------------


def reconstruct_centroids(q_std: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Minimum-norm least squares: rows of q_std are A's standardized queries."""
    sol, *_ = np.linalg.lstsq(q_std, scores, rcond=None)
    return sol.T  # (k, d)


def exact_block_slices(schema: AttributeSchema) -> list[tuple[str, int, slice, float]]:
    """(attribute, block_index, slice, per-member amplitude) for every hashed block."""
    out = []
    layout = schema.layout()
    for spec in schema.attributes:
        if spec.kind not in ("exact", "date"):
            continue
        params = spec.to_dict()
        blocks = int(params.get("blocks"))
        buckets = int(params.get("buckets_per_block"))
        start = layout[spec.name].start
        amp = math.sqrt(spec.weight) / math.sqrt(blocks)
        for b in range(blocks):
            out.append((spec.name, b, slice(start + b * buckets, start + (b + 1) * buckets), amp))
    return out


def bucket_fractions(
    c_hat_block: np.ndarray,
    mu_b: np.ndarray,
    sd_b: np.ndarray,
    amp: float,
    known: np.ndarray,
) -> np.ndarray:
    """Estimate, per cluster, the fraction of members that fall in each bucket.

    For a bucket that no member of cluster j uses, the standardized centroid
    coordinate divided by sd_b lies on a line in z_b = mu_b / sd_b**2 (slope
    -1/||m_j||, plus a per-block offset that passive least squares cannot
    identify). Occupied buckets sit strictly above that line. We fit the line
    as a robust lower envelope and convert the excess into a member fraction
    using the public scaler (mu_b = amp * global fraction).
    """
    k, nb = c_hat_block.shape
    valid = (mu_b > 0) & known
    out = np.full((k, nb), np.nan)
    if valid.sum() < 8:
        return out
    z = mu_b[valid] / sd_b[valid] ** 2
    p = mu_b[valid] / amp
    w = c_hat_block[:, valid] / sd_b[valid]
    xc = z - z.mean()
    for j in range(k):
        y = w[j]
        mask = np.ones_like(y, dtype=bool)
        for it in range(8):
            xm, ym = xc[mask], y[mask]
            denom = float(np.dot(xm - xm.mean(), xm - xm.mean()))
            slope = float(np.dot(xm - xm.mean(), ym - ym.mean()) / denom) if denom > 0 else 0.0
            inter = float(ym.mean() - slope * xm.mean())
            r = y - (inter + slope * xc)
            if it < 5:
                mask = r <= np.quantile(r[mask], 0.6)
            else:
                med = np.median(r[mask])
                mad = np.median(np.abs(r[mask] - med)) + 1e-18
                mask = r <= med + 4.0 * 1.4826 * mad
        ep = np.clip(r, 0.0, None) * p
        total = ep.sum()
        out[j, valid] = ep / total if total > 0 else 0.0
    out[:, (mu_b <= 0)] = 0.0  # bucket unused anywhere in B: certainly empty
    return out


def target_buckets(x_raw: np.ndarray, blocks) -> np.ndarray:
    """Bucket index per hashed block for each target (-1 if the attribute is missing)."""
    cols = []
    for _, _, sl, _ in blocks:
        seg = x_raw[:, sl]
        idx = np.argmax(seg, axis=1)
        idx[seg.max(axis=1) <= 0] = -1
        cols.append(idx)
    return np.stack(cols, axis=1)


def attribute_scores(fracs: list[np.ndarray], tb: np.ndarray, use: list[int], routed: np.ndarray | None):
    """min over the selected blocks of the estimated member fraction; max over clusters or at a routed cluster."""
    n = tb.shape[0]
    k = fracs[0].shape[0]
    per_cluster = np.full((n, k), np.inf)
    for bi in use:
        f = fracs[bi]
        idx = tb[:, bi]
        vals = np.where(idx[:, None] >= 0, f[:, np.clip(idx, 0, None)].T, np.nan)
        vals = np.where(np.isnan(vals), np.inf, vals)  # unknown bucket: does not constrain
        per_cluster = np.minimum(per_cluster, vals)
    per_cluster[np.isinf(per_cluster)] = 0.0
    if routed is not None:
        return per_cluster[np.arange(n), routed]
    return per_cluster.max(axis=1)


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------


def spotcheck_tenseal(artifacts, schema, people, n: int) -> dict[str, float]:
    """Run the real Round-1 code path (TenSEAL) and compare with the plaintext simulation."""
    from multi_attribute.protocol import (
        _decrypt_centroid_scores,
        compare_multi_to_centroids,
        create_multi_client_session,
        prepare_party_a_multi_query,
    )

    session = create_multi_client_session()
    errs = []
    t0 = time.perf_counter()
    for p in people[:n]:
        req, state = prepare_party_a_multi_query(
            AttributeRecord(p.values(), p.pid), artifacts, cfg=schema, session=session
        )
        req = type(req)(
            public_context_bytes=session.public_context_bytes,
            encrypted_cluster_query=req.encrypted_cluster_query,
            context_id=req.context_id,
        )
        enc = compare_multi_to_centroids(req, artifacts.centroids)
        dec = _decrypt_centroid_scores(enc, state)
        x, _ = encode_record_vectors([AttributeRecord(p.values(), p.pid)], schema)
        plain = ((x[0] - artifacts.scaler_mean) / artifacts.scaler_scale) @ artifacts.centroids.T
        errs.append(dec - plain)
    errs = np.concatenate(errs)
    return {
        "queries": n,
        "max_abs_err": float(np.max(np.abs(errs))),
        "rms_err": float(np.sqrt(np.mean(errs ** 2))),
        "seconds_per_query": (time.perf_counter() - t0) / n,
    }


def run_setting(label, schema, B, A_queries, members, nonmembers, shadow, budgets, noise, rng, spot):
    log(f"[{label}] building Party B index with project code (k = sqrt(n))")
    art = prepare_party_b_multi_offline(records(B), cfg=schema, k_mode="sqrt", random_state=42)
    if getattr(art, "centroid_offsets", None) is not None:
        raise SystemExit(
            "run_feasibility.py models the PRE-FIX build (B's scaler sent to A, unfolded centroids). "
            "core_ckks now folds the scaler; use run_after_fix.py instead."
        )
    mu, sd, C = art.scaler_mean, art.scaler_scale, art.centroids
    k, d = C.shape
    max_size = int(art.max_size)
    sizes = np.asarray(art.cluster_sizes)
    res: dict = {
        "label": label,
        "n_B": len(B),
        "k": k,
        "cluster_dim": d,
        "max_size": max_size,
        "cluster_size_min_median_max": [int(sizes.min()), float(np.median(sizes)), int(sizes.max())],
    }
    if spot:
        log(f"[{label}] TenSEAL spot-check on {spot} queries")
        res["tenseal_spotcheck"] = spotcheck_tenseal(art, schema, A_queries, spot)
        log(f"[{label}] spot-check: {res['tenseal_spotcheck']}")
    art.cluster_matrix = None  # free memory; not needed for Round 1

    log(f"[{label}] encoding {len(A_queries)} queries and {len(members) + len(nonmembers) + len(shadow)} targets")
    xq, mq = encode_record_vectors(records(A_queries), schema)
    q_std = (xq - mu) / sd
    scores = q_std @ C.T + noise * rng.standard_normal((q_std.shape[0], k))
    xm, _ = encode_record_vectors(records(members), schema)
    xn, _ = encode_record_vectors(records(nonmembers), schema)
    xs, _ = encode_record_vectors(records(shadow), schema)
    std = lambda x: (x - mu) / sd  # noqa: E731

    # Closeness leakage on non-hit queries (independent of reconstruction).
    _, mB = encode_record_vectors(records(B), schema)
    sub = slice(0, min(3000, len(A_queries)))
    true_best = (mq[sub] @ mB.T).max(axis=1)
    r1_best = scores[sub].max(axis=1)
    tau = float(schema.similarity_threshold)
    nonhit = true_best < tau
    res["closeness"] = {
        "tau": tau,
        "nonhit_queries": int(nonhit.sum()),
        "spearman_r1max_vs_true_best_sim": spearman(r1_best[nonhit], true_best[nonhit]),
    }
    log(f"[{label}] closeness: {res['closeness']}")
    del mB

    name_sl = schema.layout()[schema.name_attribute]
    blocks = exact_block_slices(schema)
    tb = {key: target_buckets(x, blocks) for key, x in (("m", xm), ("n", xn))} if blocks else {}

    if blocks:
        # Zero-query baseline: global bucket frequencies from the shared scaler only.
        glob = [np.tile(mu[sl] / amp, (1, 1)) for _, _, sl, amp in blocks]
        use_all = list(range(len(blocks)))
        res["scaler_only_tuple"] = mia_metrics(
            attribute_scores(glob, tb["m"], use_all, None), attribute_scores(glob, tb["n"], use_all, None)
        )
        log(f"[{label}] scaler-only tuple MIA: {res['scaler_only_tuple']}")

    def evaluate(c_hat: np.ndarray, known_cols: np.ndarray, tag: str) -> dict:
        out: dict = {}
        sm, sn, ss = std(xm), std(xn), std(xs)
        rm, rn, rs = sm @ c_hat.T, sn @ c_hat.T, ss @ c_hat.T
        jm, jn, js = rm.argmax(1), rn.argmax(1), rs.argmax(1)
        # Name membership: name-block score at the routed cluster, calibrated on shadow names.
        nm = (sm[:, name_sl] @ c_hat[:, name_sl].T)[np.arange(len(jm)), jm]
        nn = (sn[:, name_sl] @ c_hat[:, name_sl].T)[np.arange(len(jn)), jn]
        ns = (ss[:, name_sl] @ c_hat[:, name_sl].T)[np.arange(len(js)), js]
        g_mu, g_sd = ns.mean(), ns.std() + 1e-12
        ref_mu = np.full(k, g_mu)
        ref_sd = np.full(k, g_sd)
        for j in range(k):
            v = ns[js == j]
            if len(v) >= 8:
                ref_mu[j], ref_sd[j] = v.mean(), v.std() + 1e-12
        out["name_raw"] = mia_metrics(nm, nn)
        out["name_shadow_calibrated"] = mia_metrics((nm - ref_mu[jm]) / ref_sd[jm], (nn - ref_mu[jn]) / ref_sd[jn])
        if blocks:
            fr = [
                bucket_fractions(c_hat[:, sl], mu[sl], sd[sl], amp, known_cols[sl])
                for _, _, sl, amp in blocks
            ]
            names = [b[0] for b in blocks]
            use_all = list(range(len(blocks)))
            use_dp = [i for i, a in enumerate(names) if a in ("dob", "phone")]
            for key, use, routed in (
                ("tuple_routed", use_all, True),
                ("tuple_scan_all_clusters", use_all, False),
                ("dob_phone_scan_all_clusters", use_dp, False),
            ):
                pm = attribute_scores(fr, tb["m"], use, jm if routed else None)
                pn = attribute_scores(fr, tb["n"], use, jn if routed else None)
                met = mia_metrics(pm, pn)
                thr = 0.5 / max_size  # A knows max_size: it is the number of Round-2 columns
                met["tpr@natural_thr"] = float(np.mean(pm > thr))
                met["fpr@natural_thr"] = float(np.mean(pn > thr))
                out[key] = met
        log(f"[{label}] {tag}: " + json.dumps(out))
        return out

    # Coordinates that A's query stream has ever touched (for one-hot blocks).
    touched_running = np.zeros(d, dtype=bool)
    res["passive"] = {}
    xq_nz = xq != 0
    prev = 0
    for m in budgets:
        if m > len(A_queries):
            break
        touched_running |= xq_nz[prev:m].any(axis=0)
        prev = m
        log(f"[{label}] passive reconstruction from {m} ordinary queries")
        t0 = time.perf_counter()
        c_hat = reconstruct_centroids(q_std[:m], scores[:m])
        entry = {"lstsq_seconds": time.perf_counter() - t0}
        dense = np.ones(d, dtype=bool)
        known = dense.copy()
        if blocks:
            for _, _, sl, _ in blocks:
                known[sl] = touched_running[sl]
            entry["bucket_coverage"] = float(np.mean(np.concatenate([touched_running[sl] for _, _, sl, _ in blocks])))
        entry["name_block_rel_err"] = float(
            np.linalg.norm(c_hat[:, name_sl] - C[:, name_sl]) / np.linalg.norm(C[:, name_sl])
        )
        entry.update(evaluate(c_hat, known, f"passive m={m}"))
        res["passive"][str(m)] = entry

    log(f"[{label}] active reconstruction ({d} crafted basis queries)")
    c_act = C + noise * rng.standard_normal(C.shape)
    res["active"] = {"queries_needed": d}
    res["active"].update(evaluate(c_act, np.ones(d, dtype=bool), "active"))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--n-b", type=int, default=10000)
    ap.add_argument("--n-a", type=int, default=16000, help="A's ordinary query stream length")
    ap.add_argument("--n-targets", type=int, default=2000)
    ap.add_argument("--noise", type=float, default=1e-5, help="std of simulated CKKS decryption noise")
    ap.add_argument("--spotcheck", type=int, default=3)
    ap.add_argument("--settings", default="name_only,multi")
    ap.add_argument("--out", default=str(HERE / "results.json"))
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    gen = PopulationGenerator(args.seed)
    B = gen.people(args.n_b)
    overlap_ids = set(rng.choice(len(B), size=len(B) // 100, replace=False).tolist())
    A_queries = [B[i] for i in sorted(overlap_ids)] + gen.people(args.n_a - len(overlap_ids))
    rng.shuffle(A_queries)
    b_names = {p.name for p in B}
    member_pool = [B[i] for i in range(len(B)) if i not in overlap_ids]
    members = [member_pool[i] for i in rng.choice(len(member_pool), size=args.n_targets, replace=False)]
    nonmembers = []
    while len(nonmembers) < args.n_targets:
        p = gen.person()
        if p.name not in b_names:
            nonmembers.append(p)
    shadow = gen.people(5000)

    results = {
        "config": vars(args),
        "notes": "Synthetic stand-in data; members/non-members are never queried by A.",
        "settings": {},
    }
    settings = args.settings.split(",")
    if "name_only" in settings:
        schema = AttributeSchema.from_dict(NAME_ONLY_SCHEMA)
        results["settings"]["name_only"] = run_setting(
            "name_only", schema, B, A_queries, members, nonmembers, shadow,
            [50, 100, 150, 200, 300, 500, 1000, 4000], args.noise, rng, args.spotcheck,
        )
    if "multi" in settings:
        schema = AttributeSchema.from_dict(json.loads(MULTI_SCHEMA_JSON.read_text())["schema"])
        results["settings"]["multi"] = run_setting(
            "multi", schema, B, A_queries, members, nonmembers, shadow,
            [500, 1000, 2000, 3000, 4000, 6000, 8000, 12000, 16000], args.noise, rng, args.spotcheck,
        )
    Path(args.out).write_text(json.dumps(results, indent=2))
    log(f"wrote {args.out}")


if __name__ == "__main__":
    main()
