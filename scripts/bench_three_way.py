"""Three-way output vs the current single-threshold output, on synthetic screening data.

    python scripts/bench_three_way.py --records 1000 --calib 1200 --test 1200 --ckks-queries 32

Two parts:

1. Accuracy (plaintext reference of exactly what Round 2 computes, so it can
   use thousands of queries): positives are perturbed copies of database
   records (typos, dropped or swapped name parts, transliteration-style
   variants, DOB errors), negatives are synthetic people not in the database
   drawn from the same name pools, 30% of them sharing a first or last name
   with a database record (hard negatives). Thresholds are fitted on a
   calibration split and measured on a disjoint test split.

   * current: one threshold, as configured (schema default) and as the
     F1-optimal cut on the calibration split;
   * three-way: tau_lo from the recall target (with a 95% confidence bound),
     tau_hi from the auto-hit rate allowed on negatives.

2. Cost: one batch through the hardened CKKS path (what A sees today) and
   through the three-way path (rounds 1-2 on the larger chain plus the
   garbled comparison), with buckets checked against the plaintext reference.

Synthetic names only; timings are relative to this machine.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core_ckks"))

from hardening import BudgetPolicy, QueryGuard  # noqa: E402
from multi_attribute import hardened  # noqa: E402
from multi_attribute import protocol as serial  # noqa: E402
from multi_attribute.model import MatchRecord  # noqa: E402
from multi_attribute.threeway import run_threeway_batch  # noqa: E402
from multi_attribute.threeway_calibration import (CalibrationInfeasible, bucket_rates,  # noqa: E402
                                                  calibrate_three_way, plaintext_lane_scores)

FIRST = ["john", "mary", "ahmed", "li", "olga", "pedro", "yuki", "fatima", "ivan", "sara",
         "tom", "anna", "omar", "chen", "maria", "kenji", "amina", "pavel", "lucia", "noah",
         "mohammed", "elena", "david", "sofia", "jamal", "irina", "carlos", "hana", "yusuf", "mei"]
LAST = ["smith", "garcia", "khan", "wang", "petrova", "silva", "tanaka", "ali", "ivanov", "jones",
        "brown", "lee", "nguyen", "kim", "lopez", "sato", "hassan", "novak", "rossi", "muller",
        "rahman", "chowdhury", "volkov", "santos", "okafor", "haddad", "yilmaz", "park", "costa", "aziz"]
VARIANTS = {"mohammed": ["muhammad", "mohamed", "mohammad"], "ahmed": ["ahmad", "achmed"],
            "yusuf": ["yousef", "youssef"], "olga": ["olha"], "ivan": ["iwan"], "chen": ["chan"],
            "elena": ["yelena", "jelena"], "irina": ["iryna"], "hassan": ["hasan"],
            "volkov": ["wolkow"], "petrova": ["petrowa"], "chowdhury": ["choudhury", "chaudhry"]}
LETTERS = "abcdefghijklmnopqrstuvwxyz"
ONSETS = ["b", "c", "d", "f", "g", "h", "j", "k", "l", "m", "n", "p", "r", "s", "t", "v", "w",
          "y", "z", "ch", "sh", "th", "kh", "br", "dr", "gr", "kr", "st", "tr"]
VOWELS = ["a", "e", "i", "o", "u", "ai", "ei", "ou", "ia"]
CODAS = ["", "", "", "n", "r", "s", "l", "m", "k", "t", "v", "ng"]


def _names(rng, count, base):
    """Pronounceable synthetic names with real-name-like trigram diversity."""
    out = set(base)
    while len(out) < count:
        syllables = rng.choice([2, 2, 2, 3])
        out.add("".join(rng.choice(ONSETS) + rng.choice(VOWELS) + rng.choice(CODAS)
                        for _ in range(syllables)))
    return sorted(out)


POOLS = {}


def pools(rng):
    if not POOLS:
        POOLS["first"] = _names(rng, 400, FIRST)
        POOLS["last"] = _names(rng, 900, LAST)
    return POOLS["first"], POOLS["last"]


def person(rng, first=None, last=None):
    firsts, lasts = pools(rng)
    middle = f" {rng.choice(lasts)}" if rng.random() < 0.4 else ""
    return MatchRecord(f"{first or rng.choice(firsts)}{middle} {last or rng.choice(lasts)}",
                       f"19{rng.randint(40, 99)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}")


def typo(word, rng):
    if len(word) < 3:
        return word
    i = rng.randrange(len(word))
    kind = rng.randrange(4)
    if kind == 0:
        return word[:i] + word[i + 1:]
    if kind == 1:
        return word[:i] + rng.choice(LETTERS) + word[i:]
    if kind == 2:
        return word[:i] + rng.choice(LETTERS) + word[i + 1:]
    j = min(i + 1, len(word) - 1)
    chars = list(word)
    chars[i], chars[j] = chars[j], chars[i]
    return "".join(chars)


def perturb(record, rng, severity):
    parts = record.name.split()
    for _ in range(severity):
        # Rough mix seen in screening: typos most often, then transliteration,
        # dropped middle names, surname-first order, initials.
        kind = rng.choices(range(6), weights=[30, 20, 15, 10, 20, 5])[0]
        if kind <= 1:
            k = rng.randrange(len(parts))
            parts[k] = typo(parts[k], rng)
        elif kind == 2 and len(parts) > 2:
            parts.pop(1)                                   # drop middle name
        elif kind == 3 and len(parts) > 1:
            parts[0], parts[-1] = parts[-1], parts[0]      # surname first
        elif kind == 4:
            k = rng.randrange(len(parts))
            if parts[k] in VARIANTS:
                parts[k] = rng.choice(VARIANTS[parts[k]])  # transliteration
            else:
                parts[k] = typo(parts[k], rng)
        elif kind == 5:
            k = rng.randrange(len(parts))
            parts[k] = parts[k][0]                          # initial only
    dob = record.dob
    roll = rng.random()
    if roll < 0.15:
        y, m, d = dob.split("-")
        dob = f"{y}-{d}-{m}" if int(d) <= 12 else f"{y}-{m}-{int(d) % 28 + 1:02d}"
    elif roll < 0.2:
        dob = None                                          # missing DOB
    return MatchRecord(" ".join(parts), dob)


def make_queries(db, rng, count, hard_share=0.3):
    out, truth = [], []
    for _ in range(count // 2):
        i = rng.randrange(len(db))
        out.append(perturb(db[i], rng, rng.choice([0, 1, 1, 1, 2, 2])))
        truth.append(i)
    known = {r.name for r in db}
    while len(out) < count:
        if rng.random() < hard_share:
            # Hard negative: shares the first or last name with a database
            # record (a different person), the usual source of false alerts.
            other = rng.choice(db).name.split()
            candidate = person(rng, first=other[0]) if rng.random() < 0.5 else person(rng, last=other[-1])
        else:
            candidate = person(rng)
        if candidate.name not in known:
            out.append(candidate)
            truth.append(None)
    return out, truth


def binary_metrics(tau, pos_lane, neg_lane, pos_true):
    alerted_pos = pos_lane >= tau
    alerted_neg = neg_lane >= tau
    tp = alerted_pos.sum()
    return dict(threshold=round(float(tau), 4),
                recall_true_match=round(float(np.mean(pos_true >= tau)), 4),
                recall_lane=round(float(np.mean(alerted_pos)), 4),
                precision=round(float(tp / max(1, tp + alerted_neg.sum())), 4),
                negative_alert_rate=round(float(np.mean(alerted_neg)), 4))


def f1_threshold(pos_lane, neg_lane):
    best, best_f1 = 0.5, -1.0
    for tau in np.unique(np.concatenate([pos_lane, neg_lane])):
        tp = np.sum(pos_lane >= tau)
        fp = np.sum(neg_lane >= tau)
        fn = pos_lane.size - tp
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        if f1 > best_f1:
            best, best_f1 = float(tau), f1
    return best


def split(queries, truth, probes, artifacts):
    lane, true = plaintext_lane_scores(queries, artifacts, probes, truth)
    is_pos = np.asarray([t is not None for t in truth])
    return lane[is_pos], lane[~is_pos], true[is_pos]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=int, default=1000)
    parser.add_argument("--calib", type=int, default=1200)
    parser.add_argument("--test", type=int, default=1200)
    parser.add_argument("--probes", type=int, default=3)
    parser.add_argument("--recall-target", type=float, default=0.99)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--negative-hit-rate", type=float, default=0.02)
    parser.add_argument("--ckks-queries", type=int, default=32)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()
    rng = random.Random(args.seed)
    db = [person(rng) for _ in range(args.records)]
    artifacts = serial.prepare_party_b_multi_offline(db)
    p = args.probes
    calib_q, calib_t = make_queries(db, rng, args.calib)
    test_q, test_t = make_queries(db, rng, args.test)
    c_pos, c_neg, c_true = split(calib_q, calib_t, p, artifacts)
    t_pos, t_neg, t_true = split(test_q, test_t, p, artifacts)

    try:
        cal = calibrate_three_way(c_true, c_neg, recall_target=args.recall_target,
                                  confidence=args.confidence, negative_hit_rate=args.negative_hit_rate)
    except CalibrationInfeasible as exc:
        # Report it, then calibrate over the probed true matches so the
        # threshold part can still be compared; the cap is printed with it.
        print(json.dumps({"end_to_end_infeasible": str(exc)}), flush=True)
        cal = calibrate_three_way(c_true, c_neg, recall_target=args.recall_target,
                                  confidence=args.confidence, negative_hit_rate=args.negative_hit_rate,
                                  within_probed=True)
    th = cal.thresholds
    schema_tau = artifacts.schema.similarity_threshold
    f1_tau = f1_threshold(c_pos, c_neg)
    test_rates = bucket_rates(th, t_true, t_neg)
    lane_rates = bucket_rates(th, t_pos, t_neg)
    alerts_pos = np.sum(t_pos >= th.tau_lo)
    alerts_neg = np.sum(t_neg >= th.tau_lo)
    hits_pos, hits_neg = np.sum(t_pos >= th.tau_hi), np.sum(t_neg >= th.tau_hi)
    all_lanes = np.concatenate([t_pos, t_neg])
    result = dict(
        setup=dict(records=args.records, k=int(artifacts.cluster_matrix.shape[0]),
                   max_size=int(artifacts.max_size), match_dim=int(artifacts.cluster_matrix.shape[2]),
                   probes=p, calibration_queries=args.calib, test_queries=args.test,
                   cluster_recall_test=round(float(np.mean(np.isfinite(t_true))), 4)),
        calibration={**cal.to_dict(), "expected": {k: round(v, 4) for k, v in cal.expected.items()}},
        current_schema_threshold=binary_metrics(schema_tau, t_pos, t_neg, t_true),
        current_f1_threshold=binary_metrics(f1_tau, t_pos, t_neg, t_true),
        three_way=dict(
            tau_lo=round(th.tau_lo, 4), tau_hi=round(th.tau_hi, 4),
            recall_true_match_any_alert=round(test_rates["recall_any_alert"], 4),
            recall_true_match_auto_hit=round(test_rates["recall_auto_hit"], 4),
            recall_true_match_if_probed=round(float(np.mean(t_true[np.isfinite(t_true)] >= th.tau_lo)), 4),
            recall_lane_any_alert=round(lane_rates["recall_any_alert"], 4),
            precision_any_alert=round(float(alerts_pos / max(1, alerts_pos + alerts_neg)), 4),
            precision_auto_hit=round(float(hits_pos / max(1, hits_pos + hits_neg)), 4),
            gray_rate_all=round(float(np.mean((all_lanes >= th.tau_lo) & (all_lanes < th.tau_hi))), 4),
            gray_rate_negatives=round(lane_rates["negative_gray_rate"], 4),
            gray_rate_positives=round(lane_rates["positive_gray_rate"], 4),
            negative_auto_hit_rate=round(lane_rates["negative_hit_rate"], 4)),
    )
    # Trade-off: what each recall target costs in review load on this data.
    sweep = []
    for target in (0.9, 0.95, 0.98, 0.99):
        try:
            c = calibrate_three_way(c_true, c_neg, recall_target=target, confidence=args.confidence,
                                    negative_hit_rate=args.negative_hit_rate, within_probed=True)
        except CalibrationInfeasible as exc:
            sweep.append(dict(recall_target=target, infeasible=str(exc)))
            continue
        lo = c.thresholds.tau_lo
        probed = t_true[np.isfinite(t_true)]
        sweep.append(dict(recall_target=target, tau_lo=round(lo, 4), tau_hi=round(c.thresholds.tau_hi, 4),
                          test_recall_if_probed=round(float(np.mean(probed >= lo)), 4),
                          test_recall_end_to_end=round(float(np.mean(t_true >= lo)), 4),
                          negatives_sent_to_review=round(float(np.mean(t_neg >= lo)), 4)))
    result["recall_tradeoff_within_probed"] = sweep
    print(json.dumps(result, indent=1), flush=True)

    if args.ckks_queries:
        sample = rng.sample(range(len(test_q)), args.ckks_queries)
        queries = [test_q[i] for i in sample]
        lane_ref, _ = plaintext_lane_scores(queries, artifacts, p)
        guard = QueryGuard(BudgetPolicy(max_lanes_per_request=4096, max_probes=p,
                                        max_queries_per_window=100000))
        hard = hardened.run_hardened_multi_attribute_batch(queries, artifacts=artifacts, guard=guard,
                                                           principal="bench", probes=p, tau=th.tau_hi)
        three = run_threeway_batch(queries, artifacts=artifacts, guard=guard, principal="bench",
                                   thresholds=th, probes=p)
        buckets = [r.bucket for r in three["runs"]]
        expected = [th.bucket_of(s) for s in lane_ref]
        near = np.min(np.abs(np.concatenate([lane_ref - th.tau_lo, lane_ref - th.tau_hi])))
        result["ckks"] = dict(
            queries=args.ckks_queries,
            buckets_equal_plaintext=buckets == expected,
            mismatches=[(b, e, round(float(s), 6)) for b, e, s in zip(buckets, expected, lane_ref) if b != e],
            closest_score_to_a_threshold=round(float(near), 6),
            hardened_hits_equal_threeway_hits=[r.catch for r in hard["runs"]] == [b == "hit" for b in buckets],
            hardened=dict(seconds=round(hard["timings"]["total_seconds"], 2),
                          round1_seconds=round(hard["timings"]["round1_seconds"], 2),
                          round2_seconds=round(hard["timings"]["round2_seconds"], 2),
                          bytes=hard["communication"]),
            three_way=dict(seconds=round(three["timings"]["total_seconds"], 2),
                           **{k: round(v, 2) for k, v in three["timings"].items()},
                           bytes=three["communication"], circuit=three["circuit"]),
        )
        print(json.dumps(result["ckks"], indent=1), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
