#!/usr/bin/env python
"""Re-run the Round-1 membership attacks against the *fixed* engineering build.

What changed in core_ckks (see core_ckks/tests/test_leakage_fixes.py):
  * B no longer sends its StandardScaler to A. It folds it into its centroids:
    A encrypts its raw vector x and B returns Enc(<x, c'_j> + beta_j), where
    c'_j = c_j / sd and beta_j = -<mu, c'_j>. Scores and ranking are unchanged.
  * B's Round-2 schedule no longer depends on A's early stop (not relevant to
    Round 1, so not simulated here).

What A still sees per query: all k Round-1 scores, unmasked. This script asks
how much of the original leak survives once the scaler is gone.

Reconstruction (A never sees B's scaler):
  * passive: least squares with an intercept on [x, 1] -> (c'_j, beta_j);
  * active: d basis queries plus one zero query give c' and beta exactly.

Membership attackers on the reconstructed folded centroids:
  * naive: inside each cluster, score a bucket by its robust z-score above the
    empty-bucket floor; tuple score = min over blocks. Uses no prior at all.
    Its scale depends on each bucket's global frequency, so it is weak at low FPR.
  * prior: A replaces B's private scaler with *population* bucket statistics
    estimated from its own traffic (its query stream plus shadow records; DOB,
    city and phone-prefix distributions are public knowledge). Since
    c'_j = c_j / sd, the pre-fix envelope attack (``bucket_fractions``) applies
    unchanged with these estimates. Buckets that look occupied in most clusters
    (unused by B, or near-universal) are treated as uninformative.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_feasibility import (  # noqa: E402  (also puts core_ckks on sys.path)
    MULTI_SCHEMA_JSON,
    NAME_ONLY_SCHEMA,
    attribute_scores,
    bucket_fractions,
    exact_block_slices,
    log,
    mia_metrics,
    records,
    target_buckets,
)
from multi_attribute.encoder import encode_record_vectors  # noqa: E402
from multi_attribute.model import AttributeRecord  # noqa: E402
from multi_attribute.protocol import prepare_party_b_multi_offline  # noqa: E402
from multi_attribute.schema import AttributeSchema  # noqa: E402
from synth_data import PopulationGenerator  # noqa: E402


def reconstruct_with_intercept(x: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    design = np.hstack([x, np.ones((x.shape[0], 1))])
    sol, *_ = np.linalg.lstsq(design, scores, rcond=None)
    return sol[:-1].T, sol[-1]


def floor_zscores(c_block: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Per cluster: robust z-score of every bucket above the empty-bucket floor."""
    k, nb = c_block.shape
    z = np.full((k, nb), np.nan)
    if known.sum() < 16:
        return z
    v = c_block[:, known]
    floor = np.quantile(v, 0.10, axis=1, keepdims=True)
    low = np.where(v <= np.quantile(v, 0.25, axis=1, keepdims=True), v, np.nan)
    spread = 1.4826 * np.nanmedian(np.abs(low - floor), axis=1, keepdims=True)
    spread = np.maximum(spread, 1e-9 * (np.abs(floor) + 1e-12))
    zk = (v - floor) / spread
    # A bucket elevated in most clusters is unused by B (or near-universal):
    # it carries no membership signal, so it must not constrain the tuple.
    everywhere = np.median(zk, axis=0) > 3.0
    zk[:, everywhere] = np.nan
    z[:, known] = zk
    return z


def tuple_scores(zs: list[np.ndarray], tb: np.ndarray, use: list[int], routed: np.ndarray | None) -> np.ndarray:
    n, k = tb.shape[0], zs[0].shape[0]
    per = np.full((n, k), np.inf)
    for bi in use:
        idx = tb[:, bi]
        vals = np.where(idx[:, None] >= 0, zs[bi][:, np.clip(idx, 0, None)].T, np.nan)
        per = np.minimum(per, np.where(np.isnan(vals), np.inf, vals))
    per[np.isinf(per)] = 0.0
    return per[np.arange(n), routed] if routed is not None else per.max(axis=1)


def spotcheck(art, schema, people, n: int) -> dict:
    """Real TenSEAL Round 1 on the fixed build vs the plaintext model x@C'.T + beta."""
    from multi_attribute.protocol import (
        _decrypt_centroid_scores,
        accept_multi_public_session,
        compare_multi_to_centroids,
        create_multi_client_session,
        prepare_party_a_multi_query,
    )

    session = create_multi_client_session()
    public = accept_multi_public_session(session.public_context_bytes)
    errs = []
    for p in people[:n]:
        rec = AttributeRecord(p.values(), p.pid)
        req, state = prepare_party_a_multi_query(rec, art, cfg=schema, session=session)
        enc = compare_multi_to_centroids(req, art.centroids, public_session=public,
                                         offsets=art.centroid_offsets)
        x, _ = encode_record_vectors([rec], schema)
        errs.append(_decrypt_centroid_scores(enc, state) - (x[0] @ art.centroids.T + art.centroid_offsets))
    errs = np.concatenate(errs)
    return {"queries": n, "max_abs_err": float(np.abs(errs).max()), "rms_err": float(np.sqrt((errs ** 2).mean()))}


def run_setting(label, schema, B, A_queries, members, nonmembers, shadow, budgets, noise, rng, spot):
    log(f"[{label}] building Party B index with the FIXED project code")
    art = prepare_party_b_multi_offline(records(B), cfg=schema, k_mode="sqrt", random_state=42)
    assert np.all(art.scaler_mean == 0) and np.all(art.scaler_scale == 1), "scaler still exposed"
    C, beta = art.centroids, art.centroid_offsets
    k, d = C.shape
    res: dict = {"label": label, "n_B": len(B), "k": k, "cluster_dim": d, "max_size": int(art.max_size),
                 "scaler_exposed_to_A": False}
    if spot:
        res["tenseal_spotcheck"] = spotcheck(art, schema, A_queries, spot)
        log(f"[{label}] spot-check: {res['tenseal_spotcheck']}")
        noise = max(noise, 3.0 * res["tenseal_spotcheck"]["rms_err"])
    res["simulated_noise"] = noise
    art.cluster_matrix = None

    xq, _ = encode_record_vectors(records(A_queries), schema)
    scores = xq @ C.T + beta + noise * rng.standard_normal((xq.shape[0], k))
    xm, _ = encode_record_vectors(records(members), schema)
    xn, _ = encode_record_vectors(records(nonmembers), schema)
    xs, _ = encode_record_vectors(records(shadow), schema)

    name_sl = schema.layout()[schema.name_attribute]
    blocks = exact_block_slices(schema)
    tb = {"m": target_buckets(xm, blocks), "n": target_buckets(xn, blocks)} if blocks else {}
    # Population prior from data A legitimately holds (its own queries + shadow records).
    prior = np.vstack([xq, xs])
    mu_hat, sd_hat = prior.mean(axis=0), prior.std(axis=0)
    unseen = sd_hat <= 0
    mu_hat[unseen], sd_hat[unseen] = 0.0, 1.0
    max_size = int(art.max_size)

    def evaluate(c_hat, b_hat, known, tag):
        out = {}
        route = lambda x: (x @ c_hat.T + b_hat).argmax(1)  # noqa: E731
        jm, jn, js = route(xm), route(xn), route(xs)
        nm = (xm[:, name_sl] @ c_hat[:, name_sl].T)[np.arange(len(jm)), jm]
        nn = (xn[:, name_sl] @ c_hat[:, name_sl].T)[np.arange(len(jn)), jn]
        ns = (xs[:, name_sl] @ c_hat[:, name_sl].T)[np.arange(len(js)), js]
        ref_mu, ref_sd = np.full(k, ns.mean()), np.full(k, ns.std() + 1e-12)
        for j in range(k):
            v = ns[js == j]
            if len(v) >= 8:
                ref_mu[j], ref_sd[j] = v.mean(), v.std() + 1e-12
        out["name_shadow_calibrated"] = mia_metrics((nm - ref_mu[jm]) / ref_sd[jm], (nn - ref_mu[jn]) / ref_sd[jn])
        if blocks:
            names = [b[0] for b in blocks]
            use_all = list(range(len(blocks)))
            use_dp = [i for i, a in enumerate(names) if a in ("dob", "phone")]
            zs = [floor_zscores(c_hat[:, sl], known[sl]) for _, _, sl, _ in blocks]
            out["naive_tuple_routed"] = mia_metrics(tuple_scores(zs, tb["m"], use_all, jm),
                                                    tuple_scores(zs, tb["n"], use_all, jn))
            fr = []
            for _, _, sl, amp in blocks:
                f = bucket_fractions(c_hat[:, sl] * sd_hat[sl], mu_hat[sl], sd_hat[sl], amp, known[sl])
                everywhere = np.nanmedian(f, axis=0) > 0.5 / max_size
                f[:, everywhere] = np.nan
                fr.append(f)
            for key, use, routed in (("prior_tuple_routed", use_all, True),
                                     ("prior_tuple_scan_all_clusters", use_all, False),
                                     ("prior_dob_phone_scan_all_clusters", use_dp, False)):
                pm = attribute_scores(fr, tb["m"], use, jm if routed else None)
                pn = attribute_scores(fr, tb["n"], use, jn if routed else None)
                met = mia_metrics(pm, pn)
                met["tpr@natural_thr"] = float(np.mean(pm > 0.5 / max_size))
                met["fpr@natural_thr"] = float(np.mean(pn > 0.5 / max_size))
                out[key] = met
        log(f"[{label}] {tag}: " + json.dumps({key: [round(v["auc"], 3), round(v["tpr@1%fpr"], 3)]
                                                 for key, v in out.items()}))
        return out

    res["passive"] = {}
    touched = np.zeros(d, dtype=bool)
    prev = 0
    for m in budgets:
        if m > len(A_queries):
            break
        touched |= (xq[prev:m] != 0).any(axis=0)
        prev = m
        c_hat, b_hat = reconstruct_with_intercept(xq[:m], scores[:m])
        known = np.ones(d, dtype=bool)
        for _, _, sl, _ in blocks:
            known[sl] = touched[sl]
        res["passive"][str(m)] = evaluate(c_hat, b_hat, known, f"passive m={m}")

    # Active: zero query gives beta, basis queries e_i give c'_{:,i} + beta.
    b_act = beta + noise * rng.standard_normal(k)
    c_act = (C + beta[:, None] + noise * rng.standard_normal(C.shape)) - b_act[:, None]
    res["active"] = {"queries_needed": d + 1}
    res["active"].update(evaluate(c_act, b_act, np.ones(d, dtype=bool), "active"))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--n-b", type=int, default=10000)
    ap.add_argument("--n-a", type=int, default=16000)
    ap.add_argument("--n-targets", type=int, default=2000)
    ap.add_argument("--noise", type=float, default=3e-5)
    ap.add_argument("--spotcheck", type=int, default=10)
    ap.add_argument("--settings", default="name_only,multi")
    ap.add_argument("--out", default=str(HERE / "after_fix" / "results.json"))
    args = ap.parse_args()

    # Population construction is identical to run_feasibility.main (same seeds -> same people).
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

    results = {"config": vars(args), "build": "fixed (scaler folded)", "settings": {}}
    settings = args.settings.split(",")
    if "name_only" in settings:
        results["settings"]["name_only"] = run_setting(
            "name_only", AttributeSchema.from_dict(NAME_ONLY_SCHEMA), B, A_queries, members, nonmembers,
            shadow, [50, 100, 200, 500, 1000, 4000], args.noise, rng, args.spotcheck)
    if "multi" in settings:
        schema = AttributeSchema.from_dict(json.loads(MULTI_SCHEMA_JSON.read_text())["schema"])
        results["settings"]["multi"] = run_setting(
            "multi", schema, B, A_queries, members, nonmembers, shadow,
            [1000, 2000, 3000, 4000, 8000, 16000], args.noise, rng, args.spotcheck)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
