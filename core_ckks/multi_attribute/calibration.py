"""Derive attribute weights and decision thresholds from measured separability.

In V1/V2, attribute weights and ``similarity_threshold`` are hardcoded in the
schema (e.g., FEBRL's ``0.3/0.2/0.2/0.15/0.1/0.05`` and ``tau=0.6``), which
do not generalize to other datasets. This module estimates both from labelled
samples.

## Why not "weight proportional to per-attribute AUC"

The intuitive approach is to measure per-attribute AUC and allocate weights in
proportion to ``AUC - 0.5``. Empirically, this performs poorly; this module
keeps it as ``derive_weights`` (``weight_policy="auc"``), but does not use it
by default. On 500 FEBRL queries:

====================  ============  ================  ================
Policy                Combined AUC  Lowest true match Highest impostor
====================  ============  ================  ================
Handcrafted weights   0.9994        0.539             0.618
Linear AUC ratio      0.9825        0.215             0.609
Separability optimal  0.9999        0.587             0.608
====================  ============  ================  ================

Single-attribute AUC ignores complementarity: ``ssn`` has the highest isolated
AUC (0.911), so linear scaling puts 44.7% of the weight on it. Because ``ssn``
is nearly binary, whenever a duplicate perturbs ``ssn``, its true-match score
collapses and the lowest true-match score drops from 0.539 to 0.215. High
standalone AUC does not necessarily warrant high weight.

## Default policy: maximize empirical separability

``weight_policy="separability"`` (default) runs coordinate ascent directly on
the combined score using a smooth pairwise sigmoid objective (soft-AUC):

    objective(w) = mean_i  sigmoid( (score_i(true_match) - score_i(hardest_impostor)) / T )

This measures the pairwise probability that a true match outscores its hardest
impostor, which aligns directly with threshold classification. Smaller ``T``
focuses on the hardest pairs (as ``T -> 0``, it maximizes the minimum margin).
Weights are therefore jointly optimal and reward complementary attributes.

**Performance**: Each coordinate-ascent step evaluates weighted sums over a
small candidate subset (see ``_CandidateSet``) rather than materializing the
full ``(n_query, n_db, n_attribute)`` tensor.

## Threshold

Once weights are chosen, scores are re-evaluated and ``tau`` is derived via
``derive_threshold`` (defaulting to ``recall_first``).

## Negative-sample definition

Negative scores for AUC are taken from each query's hardest impostor rather
than random database records, because the threshold must reject the strongest
impostor. Random negatives inflate AUC artificially (nearly 1.0 on FEBRL) and
provide little diagnostic signal.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from config.params import MULTI_ATTRIBUTE_DECRYPT_EPS

from .encoder import encode_attribute_matrix, encode_record_vectors
from .schema import AttributeSchema, AttributeSpec, resolve_schema

__all__ = [
    "AttributeDiagnostics",
    "CalibrationReport",
    "ScoreSamples",
    "attribute_score_samples",
    "calibrate_schema",
    "derive_threshold",
    "derive_weights",
    "optimize_weights",
    "roc_auc",
]

# Default hyperparameters for coordinate ascent. Multiplicative steps come in
# reciprocal pairs so moves are reversible; multiple random Dirichlet restarts
# help escape degenerate corners of min/max-like objectives.
_DEFAULT_RESTARTS = 12
_DEFAULT_STEPS = (1.3, 1.0 / 1.3, 1.1, 1.0 / 1.1)
_DEFAULT_SWEEPS = 250
_DEFAULT_TEMPERATURE = 0.05
_WEIGHT_EPS = 1e-6


# ---------------------------------------------------------------------------
# Samples
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScoreSamples:
    """Paired scores of true matches versus their hardest impostors."""

    positive: np.ndarray
    negative: np.ndarray
    query_ids: tuple[str, ...]

    def __len__(self) -> int:
        return int(self.positive.size)

    @property
    def overlap(self) -> int:
        """Number of queries whose true match failed to beat its own hardest impostor."""

        return int(np.sum(self.positive <= self.negative))

    @property
    def margin(self) -> float:
        """Global margin ``min(positive) - max(negative)``; > 0 means a single tau separates them."""

        if self.positive.size == 0 or self.negative.size == 0:
            return float("-inf")
        return float(self.positive.min() - self.negative.max())


def _record_id(record: Any, index: int) -> str:
    rid = getattr(record, "record_id", None)
    return str(rid) if rid else f"row-{index}"


def _db_index(database: Sequence[Any]) -> dict[str, int]:
    index: dict[str, int] = {}
    for i, record in enumerate(database):
        index.setdefault(_record_id(record, i), i)
    return index


def _labelled_pairs(
    database: Sequence[Any], queries: Sequence[Any], index: Mapping[str, int]
) -> list[tuple[int, int]]:
    """Return usable positive ``(query_index, target_index)`` pairs.

    Queries whose true match is absent from the database have no true-match
    score and must be excluded -- treating them as 0 would bias both AUC and
    threshold estimation. This matches ``expected_score is None`` in the demo.
    """

    pairs: list[tuple[int, int]] = []
    for qi, query in enumerate(queries):
        for rid in sorted(query.expected_record_ids):
            if rid in index:
                pairs.append((qi, index[rid]))
                break
    return pairs


def _hardest_impostor(scores: np.ndarray, forbidden: set[int]) -> float:
    if not forbidden:
        return float(scores.max())
    mask = np.ones(scores.shape[0], dtype=bool)
    mask[list(forbidden)] = False
    if not mask.any():  # Database contains only the true match itself
        return float("-inf")
    return float(scores[mask].max())


def attribute_score_samples(
    database: Sequence[Any],
    queries: Sequence[Any],
    cfg: Any = None,
    *,
    attribute: str | None = None,
) -> ScoreSamples:
    """Measure positive and negative score samples.

    Args:
        attribute: When ``None``, computes the combined weighted score; when an
            attribute name is given, computes only that attribute's unweighted
            similarity (weighting is a constant scale factor that does not
            affect per-attribute ranking or AUC).
    """

    schema = resolve_schema(cfg)
    index = _db_index(database)
    if attribute is None:
        _, db_matrix = encode_record_vectors(database, schema)
        _, q_matrix = encode_record_vectors([q.record for q in queries], schema)
    else:
        db_matrix = encode_attribute_matrix(database, schema)[attribute].match
        q_matrix = encode_attribute_matrix([q.record for q in queries], schema)[attribute].match

    positives: list[float] = []
    negatives: list[float] = []
    query_ids: list[str] = []
    for qi, target in _labelled_pairs(database, queries, index):
        scores = q_matrix[qi] @ db_matrix.T
        positives.append(float(scores[target]))
        forbidden = {index[rid] for rid in queries[qi].expected_record_ids if rid in index}
        negatives.append(_hardest_impostor(scores, forbidden))
        query_ids.append(_record_id(queries[qi].record, qi))

    return ScoreSamples(
        positive=np.asarray(positives, dtype=np.float64),
        negative=np.asarray(negatives, dtype=np.float64),
        query_ids=tuple(query_ids),
    )


# ---------------------------------------------------------------------------
# AUC and weights
# ---------------------------------------------------------------------------


def roc_auc(positive: Iterable[float], negative: Iterable[float]) -> float | None:
    """Mann-Whitney U formulation of ROC AUC, counting ties as half a win.

    Returns ``None`` if either group is empty (returning 0.5 would falsely
    imply random chance). Implemented directly to avoid a scipy dependency.
    """

    pos = np.asarray(list(positive), dtype=np.float64).reshape(-1)
    neg = np.asarray(list(negative), dtype=np.float64).reshape(-1)
    if pos.size == 0 or neg.size == 0:
        return None

    combined = np.concatenate([pos, neg])
    order = np.argsort(combined, kind="mergesort")
    ordered = combined[order]
    ranks = np.empty(combined.size, dtype=np.float64)
    start = 0
    for i in range(1, combined.size + 1):
        if i == combined.size or ordered[i] != ordered[start]:
            ranks[order[start:i]] = (start + i + 1) / 2.0
            start = i
    rank_sum = ranks[: pos.size].sum()
    return float((rank_sum - pos.size * (pos.size + 1) / 2.0) / (pos.size * neg.size))


def derive_weights(
    aucs: Mapping[str, float | None],
    *,
    power: float = 1.0,
    floor: float = 0.0,
) -> dict[str, float]:
    """Derive normalized weights proportional to ``(AUC - 0.5)^power``.

    Empirically, this underperforms the default ``separability`` policy (see
    the module docstring table): it scores each attribute in isolation, misses
    complementarity, and over-weights quasi-binary attributes whose perturbation
    collapses true-match scores. Kept because it is fast, interpretable, and
    adequate when attributes are independent (selected via
    ``calibrate_schema(weight_policy="auc")``).

    Attributes with ``AUC <= 0.5`` receive zero weight since they perform no
    better than chance on the sample.
    """

    if not aucs:
        raise ValueError("aucs cannot be empty")
    scores: dict[str, float] = {}
    for name, auc in aucs.items():
        if auc is None or not np.isfinite(auc):
            raise ValueError(
                f"attribute {name!r} has no usable AUC (need both positive and "
                "negative samples); cannot derive a weight from it"
            )
        scores[name] = max(0.0, float(auc) - 0.5) ** float(power)

    total = sum(scores.values())
    if total <= 0:
        raise ValueError(
            "every attribute has AUC <= 0.5, so no weight can be derived; "
            "the attributes carry no signal on this sample"
        )
    weights = {name: value / total for name, value in scores.items()}
    if floor > 0:
        below = [name for name, w in weights.items() if _WEIGHT_EPS < w < floor]
        if below:
            for name in below:
                weights[name] = floor
            remaining = 1.0 - floor * len(below)
            rest = sum(w for n, w in weights.items() if n not in below)
            if rest > 0:
                for n in weights:
                    if n not in below:
                        weights[n] = weights[n] / rest * remaining
            else:
                weights = {n: 1.0 / len(weights) for n in weights}
    return weights


class _CandidateSet:
    """Per-query candidate database rows and their per-attribute similarities.

    Coordinate ascent repeatedly evaluates weighted scores across database rows
    for candidate weight vectors. Materializing the full
    ``(n_query, n_db, n_attribute)`` tensor already takes ~60 MB at 5000x800
    and scales poorly for larger databases. Instead, this retains only the union
    of each attribute's top-K database records: the maximum weighted sum occurs
    among records scoring high on at least one attribute, so the hardest
    impostor matches the full scan while memory scales with ``n_attribute * K``.

    The true match is always included in the candidate set.
    """

    def __init__(
        self,
        sims: np.ndarray,
        candidate_index: np.ndarray,
        positive_slot: np.ndarray,
        *,
        top_k: int,
    ) -> None:
        self.sims = sims  # (n_query, n_candidate, n_attribute)
        self.index = candidate_index  # (n_query, n_candidate) -> db row
        self.positive_slot = positive_slot  # (n_query,) -> candidate slot, -1 if none
        self.top_k = top_k

    @classmethod
    def build(
        cls,
        database: Sequence[Any],
        queries: Sequence[Any],
        schema: AttributeSchema,
        *,
        top_k: int = 64,
    ) -> "_CandidateSet":
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        index = _db_index(database)
        pairs = dict(_labelled_pairs(database, queries, index))
        names = [spec.name for spec in schema.attributes]
        db_blocks = encode_attribute_matrix(database, schema)
        q_blocks = encode_attribute_matrix([q.record for q in queries], schema)
        n_db = len(database)

        all_sims = np.stack(
            [q_blocks[name].match @ db_blocks[name].match.T for name in names], axis=-1
        )  # (n_query, n_db, n_attribute)

        rows: list[np.ndarray] = []
        take = min(top_k, n_db)
        for qi in range(len(queries)):
            if take >= n_db:
                union = np.arange(n_db)
            else:
                # Take the union of per-attribute top-K via argpartition (order does not matter).
                picked = np.argpartition(all_sims[qi], -take, axis=0)[-take:]
                union = np.unique(picked)
            target = pairs.get(qi)
            if target is not None and target not in union:
                union = np.append(union, target)
            rows.append(union)

        width = max((len(r) for r in rows), default=0)
        candidate_index = np.full((len(queries), width), -1, dtype=np.int64)
        sims = np.zeros((len(queries), width, len(names)), dtype=np.float64)
        positive_slot = np.full(len(queries), -1, dtype=np.int64)
        for qi, union in enumerate(rows):
            candidate_index[qi, : len(union)] = union
            sims[qi, : len(union)] = all_sims[qi, union]
            target = pairs.get(qi)
            if target is not None:
                positive_slot[qi] = int(np.where(union == target)[0][0])
        return cls(sims, candidate_index, positive_slot, top_k=top_k)

    def scores(self, weights: np.ndarray) -> np.ndarray:
        return self.sims @ weights  # (n_query, n_candidate)

    def paired_margins(self, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(true_match_scores, hardest_impostor_scores)`` for labelled positive queries."""

        scores = self.scores(weights)
        rows = np.where(self.positive_slot >= 0)[0]
        pos = scores[rows, self.positive_slot[rows]]
        masked = scores[rows].copy()
        masked[np.arange(len(rows)), self.positive_slot[rows]] = -np.inf
        masked[self.index[rows] < 0] = -np.inf
        return pos, masked.max(axis=1)


def optimize_weights(
    samples: "_CandidateSet",
    names: Sequence[str],
    *,
    temperature: float = _DEFAULT_TEMPERATURE,
    restarts: int = _DEFAULT_RESTARTS,
    sweeps: int = _DEFAULT_SWEEPS,
    initial: Mapping[str, float] | None = None,
    random_state: int = 42,
) -> dict[str, float]:
    """Maximize soft-AUC via coordinate ascent and return normalized weights.

    The objective is a pairwise sigmoid::

        objective(w) = mean_i sigmoid( (pos_i(w) - neg_i(w)) / temperature )

    ``temperature`` controls smoothing: smaller values emphasize the hardest
    pairs (approaching max-min margin), while larger values approximate standard
    AUC. Unlike hard AUC, which is piecewise constant whenever rank order is
    unchanged, this objective is smooth everywhere for coordinate ascent.

    Starting points include ``initial`` (if provided) plus random Dirichlet
    draws; the best solution across restarts is returned.
    """

    n = len(names)
    if n == 0:
        raise ValueError("no attributes to weight")
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")

    def objective(w: np.ndarray) -> float:
        pos, neg = samples.paired_margins(w)
        if pos.size == 0:
            raise ValueError(
                "no labelled positive pair has its true match in the database; "
                "cannot fit weights"
            )
        z = (pos - neg) / float(temperature)
        # Numerically stable sigmoid to avoid overflow on large negative z.
        out = np.empty_like(z)
        positive = z >= 0
        out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
        exp_z = np.exp(z[~positive])
        out[~positive] = exp_z / (1.0 + exp_z)
        return float(out.mean())

    rng = np.random.RandomState(random_state)
    starts: list[np.ndarray] = []
    if initial is not None:
        starts.append(_normalize_weight_vector(np.array([initial[n] for n in names])))
    for _ in range(max(0, restarts - len(starts))):
        starts.append(_normalize_weight_vector(rng.dirichlet(np.ones(n))))

    best_w, best_v = starts[0], objective(starts[0])
    for start in starts:
        w = start.copy()
        value = objective(w)
        for _ in range(sweeps):
            improved = False
            for a in range(n):
                for factor in _DEFAULT_STEPS:
                    candidate = w.copy()
                    candidate[a] *= factor
                    total = candidate.sum()
                    if total <= 0:
                        continue
                    candidate /= total
                    v = objective(candidate)
                    if v > value + 1e-12:
                        w, value, improved = candidate, v, True
            if not improved:
                break
        if value > best_v:
            best_w, best_v = w, value
    return {name: float(best_w[i]) for i, name in enumerate(names)}


def _normalize_weight_vector(w: np.ndarray) -> np.ndarray:
    w = np.clip(np.asarray(w, dtype=np.float64), 0.0, None)
    total = w.sum()
    if total <= 0:
        raise ValueError("weight vector must have a positive sum")
    out = w / total
    out[out < _WEIGHT_EPS] = 0.0
    total = out.sum()
    return out / total if total > 0 else out


# ---------------------------------------------------------------------------
# Threshold
# ---------------------------------------------------------------------------

THRESHOLD_CRITERIA = ("recall_first", "youden", "target_recall")


def derive_threshold(
    samples: ScoreSamples,
    *,
    criterion: str = "recall_first",
    recall_target: float = 1.0,
    noise_margin: float = MULTI_ATTRIBUTE_DECRYPT_EPS,
    negative_query_scores: Iterable[float] | None = None,
) -> float:
    """Derive a decision threshold from score distributions.

    - ``recall_first`` (default): maximize recall first by placing ``tau``
      just below the lowest true-match score, breaking ties in favor of the
      highest ``tau`` (fewest false positives). ``noise_margin`` reserves
      headroom for CKKS decryption noise (~1e-4 jitter) because Round 2 tests
      ``score > tau``.
    - ``youden``: maximize ``TPR - FPR`` (Youden's J) to balance recall and
      false positives.
    - ``target_recall``: choose the highest ``tau`` achieving recall >=
      ``recall_target``.

    ``negative_query_scores`` are the highest database scores of queries
    labelled negative; they do not affect recall but contribute to the false
    positive rate.
    """

    if criterion not in THRESHOLD_CRITERIA:
        raise ValueError(
            f"criterion must be one of {list(THRESHOLD_CRITERIA)}, got {criterion!r}"
        )
    pos = np.asarray(samples.positive, dtype=np.float64)
    if pos.size == 0:
        raise ValueError(
            "no usable positive samples; calibration needs labelled queries whose "
            "true match is present in the database"
        )

    neg = np.asarray(samples.negative, dtype=np.float64)
    if negative_query_scores is not None:
        extra = np.asarray(list(negative_query_scores), dtype=np.float64).reshape(-1)
        neg = np.concatenate([neg, extra])
    neg = neg[np.isfinite(neg)]

    if criterion == "recall_first":
        return max(0.0, float(pos.min()) - float(noise_margin))

    if criterion == "target_recall":
        target = float(recall_target)
        if not 0.0 <= target <= 1.0:
            raise ValueError(f"recall_target must be in [0, 1], got {target}")
        if target >= 1.0:
            return max(0.0, float(pos.min()) - float(noise_margin))
        # Largest tau that achieves target recall: retains exactly ceil(target * n) positives.
        keep = max(1, int(np.ceil(target * pos.size)))
        tau = float(np.sort(pos)[::-1][keep - 1]) - float(noise_margin)
        return max(0.0, tau)

    # youden: evaluate TPR - FPR across all observed score cutpoints.
    def recall_at(tau: float) -> float:
        return float(np.mean(pos > tau))

    def fpr_at(tau: float) -> float:
        return float(np.mean(neg > tau)) if neg.size else 0.0

    best_tau, best_j = 0.0, -np.inf
    for candidate in np.unique(np.concatenate([pos, neg])):
        j = recall_at(candidate) - fpr_at(candidate)
        if j > best_j:
            best_j, best_tau = j, float(candidate)
    return max(0.0, best_tau)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AttributeDiagnostics:
    """Observed per-attribute performance on the calibration sample."""

    name: str
    kind: str
    auc: float
    previous_weight: float
    weight: float
    positive_min: float
    positive_median: float
    negative_median: float
    negative_max: float

    @property
    def weight_delta(self) -> float:
        return self.weight - self.previous_weight

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "auc": self.auc,
            "previous_weight": self.previous_weight,
            "weight": self.weight,
            "weight_delta": self.weight_delta,
            "positive_min": self.positive_min,
            "positive_median": self.positive_median,
            "negative_median": self.negative_median,
            "negative_max": self.negative_max,
        }


@dataclass(frozen=True)
class CalibrationReport:
    """Complete calibration output and raw metrics for assessing reliability."""

    attributes: tuple[AttributeDiagnostics, ...]
    weights: dict[str, float]
    threshold: float
    previous_threshold: float
    weight_policy: str
    criterion: str
    lowest_true_match: float
    highest_impostor: float
    positive_scores: np.ndarray
    negative_scores: np.ndarray
    negative_query_scores: np.ndarray
    sample_size: int
    combined_auc: float | None
    baseline_auc: float | None = None
    candidate_top_k: int = 0

    def recall_at(self, tau: float | None = None) -> float:
        tau = self.threshold if tau is None else float(tau)
        return float(np.mean(self.positive_scores > tau))

    def false_positive_rate_at(self, tau: float | None = None) -> float:
        tau = self.threshold if tau is None else float(tau)
        neg = self._all_negatives()
        return float(np.mean(neg > tau)) if neg.size else 0.0

    def _all_negatives(self) -> np.ndarray:
        return np.concatenate([self.negative_scores, self.negative_query_scores])

    @property
    def overlap(self) -> int:
        """Number of positive queries beaten by their own hardest impostor (unfixable by any global tau)."""

        return int(np.sum(self.positive_scores <= self.negative_scores))

    @property
    def separated(self) -> bool:
        """Whether a single tau can reject all impostors without losing any true match."""

        return bool(self.highest_impostor < self.lowest_true_match)

    @property
    def ranges_interleave(self) -> bool:
        """Whether global positive and impostor score ranges interleave (distinct from ``overlap``).

        ``overlap`` counts per-query failures where a true match loses to its
        own hardest impostor; ``ranges_interleave`` indicates a cross-query
        failure where the weakest true match falls below the strongest impostor.
        FEBRL typically shows the latter (overlap = 0, yet 0.5132 < 0.5982),
        forcing any global tau to trade off recall against false positives.
        """

        return bool(self.lowest_true_match <= self.highest_impostor)

    def _separation_verdict(self) -> str:
        """Clearly distinguish ``separated`` vs. ``ranges_interleave`` failure modes."""

        if self.separated:
            return "SEPARABLE: a single tau covers every impostor without losing a positive"
        if self.overlap:
            return (
                f"OVERLAP on {self.overlap} positive(s): those queries lose to their own "
                "strongest impostor, no tau fixes them"
            )
        return (
            "RANGES INTERLEAVE: every query beats its own impostors (0 pairwise "
            "inversions), but the weakest true match sits below the strongest impostor, "
            "so no single global tau gets both -- recall and false positives trade off "
            "one for one here"
        )

    @property
    def margin(self) -> float:
        return float(self.lowest_true_match - self.highest_impostor)

    def summary(self) -> dict[str, Any]:
        return {
            "weight_policy": self.weight_policy,
            "criterion": self.criterion,
            "threshold": self.threshold,
            "previous_threshold": self.previous_threshold,
            "weights": dict(self.weights),
            "sample_size": self.sample_size,
            "candidate_top_k": self.candidate_top_k,
            "combined_auc": self.combined_auc,
            "baseline_auc": self.baseline_auc,
            "lowest_true_match": self.lowest_true_match,
            "highest_impostor": self.highest_impostor,
            "margin": self.margin,
            "overlapping_positives": self.overlap,
            "separated": self.separated,
            "ranges_interleave": self.ranges_interleave,
            "recall_at_threshold": self.recall_at(),
            "false_positive_rate_at_threshold": self.false_positive_rate_at(),
            "attributes": [a.to_dict() for a in self.attributes],
        }

    def explain(self) -> str:
        """Return a human-readable calibration summary suitable for logs or terminals."""

        lines = [
            f"calibration sample: {self.sample_size} labelled positive(s), "
            f"{self.negative_query_scores.size} labelled negative(s); "
            f"weight policy {self.weight_policy!r}",
            f"{'attribute':<14}{'AUC':>7}{'old w':>8}{'new w':>8}{'delta':>8}"
            f"{'pos min':>9}{'pos med':>9}{'imp med':>9}{'imp max':>9}",
        ]
        for diag in self.attributes:
            lines.append(
                f"{diag.name:<14}{diag.auc:>7.3f}{diag.previous_weight:>8.3f}"
                f"{diag.weight:>8.3f}{diag.weight_delta:>+8.3f}"
                f"{diag.positive_min:>9.3f}{diag.positive_median:>9.3f}"
                f"{diag.negative_median:>9.3f}{diag.negative_max:>9.3f}"
            )
        if self.baseline_auc is not None and self.combined_auc is not None:
            lines.append(
                f"combined AUC {self.baseline_auc:.4f} (previous weights) -> "
                f"{self.combined_auc:.4f} (calibrated)"
            )
        lines.append(
            f"lowest true-match {self.lowest_true_match:.4f} / highest impostor "
            f"{self.highest_impostor:.4f} -> " + self._separation_verdict()
        )
        lines.append(
            f"threshold {self.previous_threshold:.4f} -> {self.threshold:.4f} "
            f"({self.criterion}): recall {self.recall_at():.1%}, "
            f"false-positive rate {self.false_positive_rate_at():.1%}"
        )
        return "\n".join(lines)


WEIGHT_POLICIES = ("separability", "auc")


def calibrate_schema(
    database: Sequence[Any],
    queries: Sequence[Any],
    cfg: Any = None,
    *,
    weight_policy: str = "separability",
    criterion: str = "recall_first",
    recall_target: float = 1.0,
    power: float = 1.0,
    weight_floor: float = 0.0,
    temperature: float = _DEFAULT_TEMPERATURE,
    restarts: int = _DEFAULT_RESTARTS,
    candidate_top_k: int = 64,
    random_state: int = 42,
    noise_margin: float = MULTI_ATTRIBUTE_DECRYPT_EPS,
) -> tuple[AttributeSchema, CalibrationReport]:
    """Estimate weights and threshold, returning a new schema and full report.

    The input schema is not mutated (``AttributeSchema`` is frozen). The
    returned schema preserves all fields except ``weight`` and
    ``similarity_threshold`` (attribute order, kind, and params are unchanged),
    keeping vector dimensions and layout identical.
    """

    if weight_policy not in WEIGHT_POLICIES:
        raise ValueError(
            f"weight_policy must be one of {list(WEIGHT_POLICIES)}, got {weight_policy!r}"
        )
    schema = resolve_schema(cfg)
    names = [spec.name for spec in schema.attributes]

    # Per-attribute diagnostics (also the sole input for the "auc" weight policy).
    per_attribute = {
        spec.name: attribute_score_samples(database, queries, schema, attribute=spec.name)
        for spec in schema.attributes
    }
    aucs = {
        spec.name: roc_auc(per_attribute[spec.name].positive, per_attribute[spec.name].negative)
        for spec in schema.attributes
    }

    baseline = attribute_score_samples(database, queries, schema)
    baseline_auc = roc_auc(baseline.positive, baseline.negative)

    if weight_policy == "auc":
        weights = derive_weights(aucs, power=power, floor=weight_floor)
    else:
        candidates = _CandidateSet.build(database, queries, schema, top_k=candidate_top_k)
        weights = optimize_weights(
            candidates,
            names,
            temperature=temperature,
            restarts=restarts,
            initial={spec.name: spec.weight for spec in schema.attributes},
            random_state=random_state,
        )

    weighted = AttributeSchema(
        attributes=tuple(
            AttributeSpec(
                name=spec.name, kind=spec.kind, weight=weights[spec.name], params=spec.params
            )
            for spec in schema.attributes
        ),
        similarity_threshold=schema.similarity_threshold,
        name_attribute=schema.name_attribute,
        standardize_cluster=schema.standardize_cluster,
    )

    overall = attribute_score_samples(database, queries, weighted)
    combined_auc = roc_auc(overall.positive, overall.negative)
    negative_query_scores = _negative_label_scores(database, queries, weighted)
    threshold = derive_threshold(
        overall,
        criterion=criterion,
        recall_target=recall_target,
        noise_margin=noise_margin,
        negative_query_scores=negative_query_scores,
    )

    calibrated = AttributeSchema(
        attributes=weighted.attributes,
        similarity_threshold=threshold,
        name_attribute=weighted.name_attribute,
        standardize_cluster=weighted.standardize_cluster,
    )

    diagnostics = tuple(
        AttributeDiagnostics(
            name=spec.name,
            kind=spec.kind,
            auc=float(aucs[spec.name]),
            previous_weight=float(spec.weight),
            weight=float(weights[spec.name]),
            positive_min=float(per_attribute[spec.name].positive.min()),
            positive_median=float(np.median(per_attribute[spec.name].positive)),
            negative_median=float(np.median(per_attribute[spec.name].negative)),
            negative_max=float(per_attribute[spec.name].negative.max()),
        )
        for spec in schema.attributes
    )

    report = CalibrationReport(
        attributes=diagnostics,
        weights=weights,
        threshold=threshold,
        previous_threshold=float(schema.similarity_threshold),
        weight_policy=weight_policy,
        criterion=criterion,
        lowest_true_match=float(overall.positive.min()),
        highest_impostor=(
            float(overall.negative.max()) if overall.negative.size else float("-inf")
        ),
        positive_scores=overall.positive,
        negative_scores=overall.negative,
        negative_query_scores=negative_query_scores,
        sample_size=len(overall),
        combined_auc=combined_auc,
        baseline_auc=baseline_auc,
        candidate_top_k=candidate_top_k,
    )
    return calibrated, report


def _negative_label_scores(
    database: Sequence[Any], queries: Sequence[Any], schema: AttributeSchema
) -> np.ndarray:
    """Return max database scores for queries labelled negative (pure false-positive samples)."""

    rows = [q for q in queries if not q.expected_record_ids]
    if not rows:
        return np.empty(0, dtype=np.float64)
    _, db_matrix = encode_record_vectors(database, schema)
    _, q_matrix = encode_record_vectors([q.record for q in rows], schema)
    return np.asarray((q_matrix @ db_matrix.T).max(axis=1), dtype=np.float64)
