"""Low-level encoding primitives: date normalization and hashed one-hot blocks.

Extracted from ``multi_attribute.encoder`` to break the circular import
``kinds -> encoder -> kinds``: ``encoder`` imports ``kinds`` to trigger
built-in kind registration, while ``kinds`` depends on these primitives.

``encoder`` still re-exports them under their original names for backward
compatibility.
"""

from __future__ import annotations

import hashlib
import math
from datetime import datetime

import numpy as np

_DOB_FORMATS = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%Y.%m.%d",
    "%Y%m%d",
)

# Day-first (DD/MM/YYYY) date formats, enabled only when the caller explicitly
# sets day_first=True. Values such as "05/03/2001" are inherently ambiguous,
# and silently misparsing them is worse than failing closed.
_DOB_FORMATS_DAY_FIRST = (
    "%d/%m/%Y",
    "%d-%m-%Y",
    "%d.%m.%Y",
)


def normalize_dob(value: str | None, *, day_first: bool = False) -> str | None:
    """Normalize common DOB spellings to ``YYYY-MM-DD``.

    Missing/blank DOB returns ``None``. Invalid non-empty values fail closed so
    accidental garbage does not silently become a matching feature.

    Args:
        day_first: Also accept ``DD/MM/YYYY``, ``DD-MM-YYYY``, and
            ``DD.MM.YYYY``. Defaults to ``False`` because these formats are
            ambiguous with month-first dates and must be opted into explicitly.
    """

    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    formats = _DOB_FORMATS + (_DOB_FORMATS_DAY_FIRST if day_first else ())
    for fmt in formats:
        try:
            parsed = datetime.strptime(text, fmt)
            return parsed.strftime("%Y-%m-%d")
        except ValueError:
            continue
    expected = "YYYY-MM-DD, YYYY/MM/DD, YYYY.MM.DD or YYYYMMDD"
    if day_first:
        expected += " (plus DD/MM/YYYY, DD-MM-YYYY, DD.MM.YYYY)"
    raise ValueError(f"unsupported DOB format {value!r}; expected {expected}")


def exact_hash_vector(
    value: str | None,
    *,
    blocks: int,
    buckets_per_block: int,
    seed: int,
) -> np.ndarray:
    """Encode an exact categorical value into independent one-hot hash blocks.

    The vector is L2-normalized by construction. Missing value => all zeros.
    """

    dim = blocks * buckets_per_block
    out = np.zeros(dim, dtype=np.float64)
    if value is None:
        return out

    amplitude = 1.0 / math.sqrt(blocks)
    for block in range(blocks):
        payload = f"{seed}:{block}:{value}".encode("utf-8")
        digest = hashlib.sha256(payload).digest()
        bucket = int.from_bytes(digest[:8], "big") % buckets_per_block
        out[block * buckets_per_block + bucket] = amplitude
    return out


def aligned_char_vector(
    value: str | None,
    *,
    max_length: int,
    buckets: int,
    seed: int,
) -> np.ndarray:
    """Hash each character position into a one-hot bucket for position-aligned tolerance.

    Unlike the all-or-nothing semantics of ``exact_hash_vector`` (where a single
    character edit drops similarity from 1 to 0), this encoding yields the
    fraction of matching character positions, so ``"5304218"`` vs ``"5304219"``
    scores 6/7 instead of 0.

    The output dimension is fixed at ``max_length * buckets`` independent of
    batch contents so Party A (single query) and Party B (full database) always
    agree on vector geometry. Values longer than ``max_length`` are truncated,
    so ``max_length`` should cover the longest expected value.

    Vectors are scaled by ``1 / sqrt(effective_length)`` to have unit L2 norm;
    the dot product of two strings of lengths L1 and L2 equals
    ``matching_positions / sqrt(L1 * L2)``.

    **Not used by default.** On FEBRL (500 queries / 5000 DB), enabling it
    raises per-attribute AUC (dob 0.754->0.825, ssn 0.911->0.945) but lowers
    combined AUC (0.9994->0.9945) and raises the highest impostor score from
    0.618 to 0.708 by awarding partial credit to impostors on fields meant to
    be exact evidence. See ``tolerate`` in ``kinds``.
    """

    if max_length < 1:
        raise ValueError(f"max_length must be >= 1, got {max_length}")
    if buckets < 2:
        raise ValueError(f"buckets must be >= 2, got {buckets}")

    out = np.zeros(max_length * buckets, dtype=np.float64)
    if value is None:
        return out

    text = str(value)[:max_length]
    if not text:
        return out

    amplitude = 1.0 / math.sqrt(len(text))
    for position, char in enumerate(text):
        payload = f"{seed}:{position}:{char}".encode("utf-8")
        digest = hashlib.sha256(payload).digest()
        bucket = int.from_bytes(digest[:8], "big") % buckets
        out[position * buckets + bucket] = amplitude
    return out


# Keep legacy private alias for existing callers and tests.
_exact_hash_vector = exact_hash_vector

__all__ = [
    "aligned_char_vector",
    "normalize_dob",
    "exact_hash_vector",
    "_exact_hash_vector",
]
