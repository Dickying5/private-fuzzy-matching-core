"""Recall-first calibration of the three-way thresholds (``tau_lo``, ``tau_hi``).

In sanctions and AML screening a missed true match costs far more than an
alert that a human clears, so the thresholds are not chosen for F1:

* ``tau_lo`` (gray-zone floor) is set from a **recall target with a
  confidence bound**: with probability ``confidence`` over the calibration
  sample, at least ``recall_target`` of true matches score >= ``tau_lo``.
  It is an order statistic of the positive scores, picked with the exact
  binomial bound (no distribution assumed). Recall is measured **end to end**:
  a true match whose cluster is not among the probed top-p counts as a miss
  at every threshold, so the bound also covers clustering misses; if those
  alone exceed the allowed miss rate the calibration says so instead of
  returning a threshold that cannot meet the target.
* ``tau_hi`` (auto-escalation) is set from **queries with no true match**: the
  lowest threshold at which, with the same confidence, at most
  ``negative_hit_rate`` of such lanes would auto-escalate. It never goes
  below ``tau_lo``.

Everything between is the gray zone that goes to review. Both thresholds
leave ``noise_margin`` for CKKS error (``tau_lo`` down, ``tau_hi`` up), which
moves rounding risk toward review rather than toward a miss.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable, Sequence

import numpy as np
from scipy.stats import binom

from config.params import MULTI_ATTRIBUTE_DECRYPT_EPS

from . import protocol as serial
from .encoder import encode_record_vectors
from .threeway import ThreeWayThresholds


class CalibrationInfeasible(ValueError):
    """The sample cannot support the requested target at this confidence."""


def lower_order_index(n: int, miss_rate: float, confidence: float) -> int:
    """Largest ``j`` (1-based) with P[X_(j) <= q-quantile] >= confidence; 0 if none.

    ``X_(j) <= xi_q`` iff at least j of n samples fall at or below xi_q, a
    Binomial(n, q) event, so the bound is exact for continuous scores and
    conservative with ties.
    """
    if n <= 0:
        return 0
    j = np.arange(1, n + 1)
    ok = binom.sf(j - 1, n, miss_rate) >= confidence
    return int(j[ok].max()) if ok.any() else 0


def upper_order_index(n: int, exceed_rate: float, confidence: float) -> int:
    """Smallest ``j`` (1-based) with P[X_(j) >= (1-p)-quantile] >= confidence; n+1 if none."""
    low = lower_order_index(n, exceed_rate, confidence)
    return n + 1 - low if low else n + 1


@dataclass(frozen=True)
class ThreeWayCalibration:
    thresholds: ThreeWayThresholds
    recall_target: float
    confidence: float
    negative_hit_rate: float
    noise_margin: float
    positives: int
    unreachable: int                 # true match not in the probed clusters
    negatives: int
    tau_hi_bound: str                # "negatives" or "tau_lo" (no room for a gray zone)
    expected: dict[str, float]       # in-sample rates at the chosen thresholds
    within_probed: bool = False      # recall target stated over probed true matches only

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["thresholds"] = {"tau_lo": self.thresholds.tau_lo, "tau_hi": self.thresholds.tau_hi}
        return out


def calibrate_three_way(positive_scores: Iterable[float], negative_lane_scores: Iterable[float], *,
                        recall_target: float = 0.995, confidence: float = 0.95,
                        negative_hit_rate: float = 0.01,
                        noise_margin: float = MULTI_ATTRIBUTE_DECRYPT_EPS,
                        within_probed: bool = False) -> ThreeWayCalibration:
    """``positive_scores``: per positive query, the true match's score as Round 2
    would compute it, or ``-inf`` when its cluster is not probed.
    ``negative_lane_scores``: per negative query, the best probed score.

    ``within_probed=True`` states the recall target over true matches whose
    cluster is probed (the part thresholds control). The clustering misses
    are still counted in ``unreachable`` and cap end-to-end recall at
    ``1 - unreachable / positives``; use it only when that cap is reported.
    """

    pos = np.asarray(list(positive_scores), dtype=np.float64)
    neg = np.asarray(list(negative_lane_scores), dtype=np.float64)
    if not 0 < recall_target < 1 or not 0 < confidence < 1 or not 0 < negative_hit_rate < 1:
        raise ValueError("targets and confidence must be in (0, 1)")
    if pos.size == 0 or neg.size == 0 or np.isnan(pos).any() or not np.isfinite(neg).all():
        raise ValueError("need positive and negative calibration queries with valid scores")
    unreachable = int(np.isneginf(pos).sum())
    total = int(pos.size)
    if within_probed:
        pos = pos[np.isfinite(pos)]
        if pos.size == 0:
            raise CalibrationInfeasible("no true match falls in the probed clusters")
    j = lower_order_index(pos.size, 1 - recall_target, confidence)
    if j == 0:
        need = int(np.ceil(np.log(1 - confidence) / np.log(recall_target)))
        raise CalibrationInfeasible(
            f"{pos.size} positives cannot show recall >= {recall_target} at {confidence:.0%} "
            f"confidence; at least {need} are needed")
    ordered = np.sort(pos)
    if not within_probed and j <= unreachable:
        raise CalibrationInfeasible(
            f"{unreachable} of {pos.size} true matches are outside the probed clusters; recall "
            f"{recall_target} is not reachable at any threshold (probe more clusters or retune k)")
    tau_lo = max(1e-6, float(ordered[j - 1]) - noise_margin)

    u = upper_order_index(neg.size, negative_hit_rate, confidence)
    if u <= neg.size:
        cut = float(np.sort(neg)[u - 1]) + noise_margin
        bound = "negatives"
    else:
        cut = 1.0       # too few negatives to bound the auto-hit rate: everything is reviewed
        bound = "insufficient_negatives"
    tau_hi = min(1.0, max(tau_lo, cut))
    if tau_hi == tau_lo:
        bound = "tau_lo"
    thresholds = ThreeWayThresholds(tau_lo, tau_hi)
    expected = bucket_rates(thresholds, pos, neg)
    return ThreeWayCalibration(thresholds, recall_target, confidence, negative_hit_rate,
                               noise_margin, total, unreachable, int(neg.size), bound, expected,
                               within_probed)


def bucket_rates(thresholds: ThreeWayThresholds, positive_lane_or_true: Sequence[float],
                 negative_lane: Sequence[float]) -> dict[str, float]:
    pos = np.asarray(positive_lane_or_true, dtype=np.float64)
    neg = np.asarray(negative_lane, dtype=np.float64)
    lo, hi = thresholds.tau_lo, thresholds.tau_hi
    return {
        "recall_any_alert": float(np.mean(pos >= lo)),
        "recall_auto_hit": float(np.mean(pos >= hi)),
        "positive_gray_rate": float(np.mean((pos >= lo) & (pos < hi))),
        "negative_hit_rate": float(np.mean(neg >= hi)),
        "negative_gray_rate": float(np.mean((neg >= lo) & (neg < hi))),
    }


def plaintext_lane_scores(queries: Sequence[Any], artifacts: serial.MultiOfflineArtifacts,
                          probes: int, true_index: Sequence[int | None] | None = None):
    """B-side plaintext reference used for calibration and evaluation.

    Returns ``(lane, true)``: the best probed score per query, and the true
    match's score when ``true_index[i]`` is given and its cluster is probed
    (``-inf`` when not probed, ``nan`` when the query has no true match).
    """
    schema = artifacts.schema
    cluster, match = encode_record_vectors(list(queries), schema)
    std = (cluster - artifacts.scaler_mean) / artifacts.scaler_scale
    top = np.argsort(std @ artifacts.centroids.T, axis=1)[:, ::-1][:, :probes]
    assignments = np.asarray(artifacts.cluster_assignments)
    members = [np.flatnonzero(assignments == c) for c in range(len(artifacts.centroids))]
    sizes = np.asarray([len(m) for m in members])
    lane = np.empty(len(match))
    true = np.full(len(match), np.nan)
    for i, (clusters, vector) in enumerate(zip(top, match)):
        scores = artifacts.cluster_matrix[clusters] @ vector           # (p, max_size)
        valid = np.arange(scores.shape[1])[None, :] < sizes[clusters][:, None]
        lane[i] = scores[valid].max() if valid.any() else 0.0
        if true_index is not None and true_index[i] is not None:
            t = int(true_index[i])
            c = int(assignments[t])
            if c in clusters:
                column = int(np.flatnonzero(members[c] == t)[0])
                true[i] = float(artifacts.cluster_matrix[c, column] @ vector)
            else:
                true[i] = -np.inf
    return lane, true


__all__ = ["CalibrationInfeasible", "ThreeWayCalibration", "bucket_rates", "calibrate_three_way",
           "lower_order_index", "plaintext_lane_scores", "upper_order_index"]
