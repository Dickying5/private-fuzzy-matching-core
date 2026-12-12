"""Mask samplers used by the hardened CKKS path. Randomness: OS CSPRNG only.

Round 1 rank-only mask (per query / per batched lane):
    position j carries centroid perm[j], with value  a * score + b,  a > 0.
A positive affine map keeps the order, so top-p positions are unchanged; the
permutation unlinks positions from centroid IDs, so answers from different
queries cannot be lined up coordinate by coordinate.

Round 2 validity mask (per output slot):
    z = mask * (score - tau) + sum_c r_c * s_c (s_c - 1) + r_0 * (sum_c s_c - 1)^2
          + r_n * (||q'||^2 - 1)
with r_* drawn symmetric around 0. For an honest querier (one-hot selector,
unit-norm padded query) the extra terms are only CKKS noise. Otherwise they
are large, fresh per slot and of random sign, so the decrypted value carries no
usable information about ``score``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from random import SystemRandom

import numpy as np

_RNG = SystemRandom()

# Round 1 affine mask ranges. Wide enough that raw scores (|s| <= ~sqrt(dim)
# after standardization) are not readable; small enough that CKKS absolute
# error (~1e-6 * magnitude) stays far below centroid score gaps.
AFFINE_SCALE_MIN = 1.0
AFFINE_SCALE_MAX = 1000.0
AFFINE_SHIFT_MAX = 1000.0

# Round 2 check-term magnitude. Honest CKKS noise in the check expressions is
# ~3e-7 at match_dim ~300 (measured); 20 * 3e-7 = 6e-6, well under the 1e-4
# decision epsilon. Raise only after re-measuring the honest noise.
CHECK_MASK_MAX = 20.0


@dataclass(frozen=True)
class RankMask:
    perm: np.ndarray   # perm[j] = centroid shown at position j
    scale: float       # a > 0
    shift: float       # b

    def apply_plain(self, scores: np.ndarray) -> np.ndarray:
        """Plaintext reference of what the querier decrypts (tests only)."""
        return self.scale * np.asarray(scores, dtype=np.float64)[self.perm] + self.shift


def sample_rank_mask(k: int) -> RankMask:
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive int")
    perm = list(range(k))
    _RNG.shuffle(perm)
    log_a = _RNG.uniform(math.log(AFFINE_SCALE_MIN), math.log(AFFINE_SCALE_MAX))
    return RankMask(np.asarray(perm, dtype=np.int64), math.exp(log_a),
                    _RNG.uniform(-AFFINE_SHIFT_MAX, AFFINE_SHIFT_MAX))


def check_masks(count: int, bound: float = CHECK_MASK_MAX) -> np.ndarray:
    """Fresh symmetric check masks, one per output slot."""
    if count < 0:
        raise ValueError("count must be nonnegative")
    return np.fromiter((_RNG.uniform(-bound, bound) for _ in range(count)),
                       dtype=np.float64, count=count)


def pad_unit_norm(match: np.ndarray) -> np.ndarray:
    """Querier side: append the slack coordinate so ||q'|| = 1 exactly.

    Encoded match vectors have ||q||^2 = sum of present attribute weights <= 1.
    The database side pads its candidates with 0 in the slack slot, so scores
    are unchanged. A querier cannot make ||q|| > 1 look valid, because the
    slack would have to be imaginary.
    """
    matrix = np.atleast_2d(np.asarray(match, dtype=np.float64))
    norms = np.einsum("ij,ij->i", matrix, matrix)
    if (norms > 1 + 1e-9).any():
        raise ValueError("match vector norm exceeds 1; encoder contract violated")
    slack = np.sqrt(np.clip(1.0 - norms, 0.0, None))
    out = np.concatenate([matrix, slack[:, None]], axis=1)
    return out if np.asarray(match).ndim == 2 else out[0]
