"""Built-in attribute kinds: ``fuzzy_text``, ``exact``, and ``date``.

All three kinds reuse existing repository primitives without introducing new
similarity definitions:

* ``fuzzy_text`` -> ``minhash.encoder.batch_encode`` + ``preprocessing.normalizer.l2_normalize``
* ``exact``      -> ``hashing.exact_hash_vector``
* ``date``       -> ``hashing.normalize_dob`` + ``hashing.exact_hash_vector``

**Missing-value semantics**: ``None`` and whitespace-only values always encode
to an all-zero block, contributing 0 to the final score. This tightens V1
behavior, where an empty name mapped to a unit MinHash sentinel vector; all
kinds now treat missing values consistently.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from config.params import (
    DEFAULT_ATTRIBUTE_HASH_SEED,
    DEFAULT_EXACT_BUCKETS_PER_BLOCK,
    DEFAULT_EXACT_HASH_BLOCKS,
    FUZZY_TEXT_CLUSTER_DIM,
    FUZZY_TEXT_MATCH_DIM,
    NUM_PERMUTATIONS_CLUSTER,
)
from minhash.encoder import batch_encode
from preprocessing.normalizer import l2_normalize

from .hashing import aligned_char_vector, exact_hash_vector, normalize_dob
from .registry import AttributeBlock, register_encoder

_DIGITS_ONLY = re.compile(r"\D")

_NORMALIZE_MODES = ("strip", "casefold", "digits")


def _is_missing(value: Any) -> bool:
    """Treat ``None`` or whitespace-only strings as missing; encode all other values."""

    if value is None:
        return True
    return isinstance(value, str) and not value.strip()


def _reject_unknown_params(spec: Any, allowed: Mapping[str, Any]) -> None:
    unknown = sorted(set(spec.params) - set(allowed))
    if unknown:
        raise ValueError(
            f"attribute {spec.name!r} (kind {spec.kind!r}) received unknown "
            f"params {unknown}; allowed: {sorted(allowed)}"
        )


def _param(spec: Any, key: str, default: Any) -> Any:
    value = spec.params.get(key, default)
    return default if value is None else value


def _blocks(spec: Any) -> tuple[int, int, int]:
    """Extract shared ``(blocks, buckets_per_block, seed)`` hash parameters for exact-like kinds."""

    return (
        int(_param(spec, "blocks", DEFAULT_EXACT_HASH_BLOCKS)),
        int(_param(spec, "buckets_per_block", DEFAULT_EXACT_BUCKETS_PER_BLOCK)),
        int(_param(spec, "seed", DEFAULT_ATTRIBUTE_HASH_SEED)),
    )


def _validate_hash_params(spec: Any) -> None:
    blocks, buckets, _ = _blocks(spec)
    if blocks < 1:
        raise ValueError(f"attribute {spec.name!r}: blocks must be >= 1")
    if buckets < 2:
        raise ValueError(f"attribute {spec.name!r}: buckets_per_block must be >= 2")


# ---------------------------------------------------------------------------
# fuzzy_text
# ---------------------------------------------------------------------------


def _fuzzy_text_dims(spec: Any) -> tuple[int, int]:
    return (
        int(_param(spec, "cluster_dim", FUZZY_TEXT_CLUSTER_DIM)),
        int(_param(spec, "match_dim", FUZZY_TEXT_MATCH_DIM)),
    )


def _validate_fuzzy_text(spec: Any) -> None:
    _reject_unknown_params(spec, {"cluster_dim": None, "match_dim": None})
    cluster_dim, match_dim = _fuzzy_text_dims(spec)
    if cluster_dim <= 0 or match_dim <= 0:
        raise ValueError(f"attribute {spec.name!r}: fuzzy_text dims must be positive")
    if match_dim > cluster_dim:
        raise ValueError(
            f"attribute {spec.name!r}: match_dim ({match_dim}) cannot exceed "
            f"cluster_dim ({cluster_dim})"
        )
    if cluster_dim > NUM_PERMUTATIONS_CLUSTER:
        raise ValueError(
            f"attribute {spec.name!r}: cluster_dim ({cluster_dim}) cannot exceed "
            f"NUM_PERMUTATIONS_CLUSTER ({NUM_PERMUTATIONS_CLUSTER})"
        )


def _encode_fuzzy_text(values: Sequence[Any], spec: Any) -> AttributeBlock:
    """Leave missing rows as zeros and MinHash-encode present rows (equivalent to V1 ``_encode_name_blocks``)."""

    cluster_dim, match_dim = _fuzzy_text_dims(spec)
    n = len(values)
    raw_cluster = np.zeros((n, cluster_dim), dtype=np.float64)

    present_idx = [i for i, value in enumerate(values) if not _is_missing(value)]
    if present_idx:
        encoded = batch_encode([values[i] for i in present_idx], cluster_dim)
        raw_cluster[present_idx] = encoded

    raw_match = raw_cluster[:, :match_dim].copy()
    return AttributeBlock(
        cluster=l2_normalize(raw_cluster),
        match=l2_normalize(raw_match),
    )


# ---------------------------------------------------------------------------
# exact
# ---------------------------------------------------------------------------


def _tolerate_params(spec: Any) -> tuple[int, int] | None:
    """Extract ``(max_length, buckets)`` from ``tolerate``, or return ``None`` if unset."""

    raw = spec.params.get("tolerate")
    if raw is None or raw is False:
        return None
    if raw is True:
        raise ValueError(
            f"attribute {spec.name!r}: tolerate=True needs explicit geometry; "
            'write {"tolerate": {"max_length": N, "buckets": M}} instead'
        )
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"attribute {spec.name!r}: tolerate must be a mapping with "
            f"max_length/buckets, got {raw!r}"
        )
    unknown = sorted(set(raw) - {"max_length", "buckets"})
    if unknown:
        raise ValueError(
            f"attribute {spec.name!r}: unknown tolerate keys {unknown}; "
            "allowed: ['buckets', 'max_length']"
        )
    missing = sorted({"max_length", "buckets"} - set(raw))
    if missing:
        raise ValueError(
            f"attribute {spec.name!r}: tolerate is missing {missing}"
        )
    return int(raw["max_length"]), int(raw["buckets"])


def _exact_dims(spec: Any) -> tuple[int, int]:
    tolerating = _tolerate_params(spec)
    if tolerating is not None:
        max_length, buckets = tolerating
        dim = max_length * buckets
        return dim, dim
    blocks, buckets, _ = _blocks(spec)
    dim = blocks * buckets
    return dim, dim


def _validate_tolerate(spec: Any) -> None:
    tolerating = _tolerate_params(spec)
    if tolerating is None:
        return
    max_length, buckets = tolerating
    if max_length < 1:
        raise ValueError(f"attribute {spec.name!r}: tolerate.max_length must be >= 1")
    if buckets < 2:
        raise ValueError(f"attribute {spec.name!r}: tolerate.buckets must be >= 2")
    # blocks/buckets_per_block do not affect tolerant-encoding dimensions;
    # disallow combining them so unused config is never silently ignored.
    conflicting = sorted({"blocks", "buckets_per_block"} & set(spec.params))
    if conflicting:
        raise ValueError(
            f"attribute {spec.name!r}: {conflicting} cannot be combined with "
            "'tolerate' -- the tolerant encoding's dim is max_length * buckets"
        )


def _validate_exact(spec: Any) -> None:
    _reject_unknown_params(
        spec,
        {
            "blocks": None,
            "buckets_per_block": None,
            "seed": None,
            "normalize": None,
            "tolerate": None,
        },
    )
    _validate_tolerate(spec)
    _validate_hash_params(spec)
    mode = _param(spec, "normalize", "casefold")
    if mode not in _NORMALIZE_MODES:
        raise ValueError(
            f"attribute {spec.name!r}: normalize must be one of "
            f"{list(_NORMALIZE_MODES)}, got {mode!r}"
        )


def _apply_normalize(value: Any, mode: str) -> str | None:
    text = str(value).strip()
    if not text:
        return None
    if mode == "casefold":
        return text.casefold()
    if mode == "digits":
        # Strip non-digits (e.g., phone numbers) so "+1 (555) 010-0199" and
        # "15550100199" hash to the same bucket.
        digits = _DIGITS_ONLY.sub("", text)
        return digits or None
    return text


def _encode_exact(values: Sequence[Any], spec: Any) -> AttributeBlock:
    blocks, buckets, seed = _blocks(spec)
    mode = _param(spec, "normalize", "casefold")
    normalized = [None if _is_missing(v) else _apply_normalize(v, mode) for v in values]

    tolerating = _tolerate_params(spec)
    if tolerating is not None:
        max_length, tolerant_buckets = tolerating
        rows = [
            aligned_char_vector(
                value,
                max_length=max_length,
                buckets=tolerant_buckets,
                seed=seed,
            )
            for value in normalized
        ]
    else:
        rows = [
            exact_hash_vector(
                value, blocks=blocks, buckets_per_block=buckets, seed=seed
            )
            for value in normalized
        ]
    matrix = np.stack(rows, axis=0)
    return AttributeBlock(cluster=matrix, match=matrix)


# ---------------------------------------------------------------------------
# date
# ---------------------------------------------------------------------------


_INVALID_MODES = ("raise", "missing")


def _validate_date(spec: Any) -> None:
    _reject_unknown_params(
        spec,
        {
            "blocks": None,
            "buckets_per_block": None,
            "seed": None,
            "day_first": None,
            "on_invalid": None,
            "tolerate": None,
        },
    )
    _validate_tolerate(spec)
    _validate_hash_params(spec)
    mode = _param(spec, "on_invalid", "raise")
    if mode not in _INVALID_MODES:
        raise ValueError(
            f"attribute {spec.name!r}: on_invalid must be one of "
            f"{list(_INVALID_MODES)}, got {mode!r}"
        )


def _encode_date(values: Sequence[Any], spec: Any) -> AttributeBlock:
    blocks, buckets, seed = _blocks(spec)
    day_first = bool(_param(spec, "day_first", False))
    on_invalid = _param(spec, "on_invalid", "raise")

    normalized_values: list[str | None] = []
    invalid: list[tuple[str, str]] = []
    for value in values:
        if _is_missing(value):
            normalized_values.append(None)
            continue
        try:
            # day_first defaults to False: DD/MM vs MM/DD is ambiguous and must be explicit.
            normalized_values.append(normalize_dob(value, day_first=day_first))
        except ValueError as exc:
            # Fail closed by default so malformed inputs are not silently dropped
            # as missing. Dirty datasets (e.g., FEBRL 4b's ~1.3% invalid dates)
            # must opt in explicitly via on_invalid="missing".
            #
            # Record the first underlying error reason so callers know whether
            # parsing failed due to format or an impossible calendar date.
            normalized_values.append(None)
            if on_invalid == "raise":
                invalid.append((str(value), str(exc)))

    if invalid:
        preview = [value for value, _ in invalid[:5]]
        raise ValueError(
            f"attribute {spec.name!r}: {len(invalid)} unparseable date value(s), "
            f"e.g. {preview}. First error: {invalid[0][1]} "
            'Set on_invalid="missing" to treat them as missing.'
        )

    tolerating = _tolerate_params(spec)
    if tolerating is not None:
        max_length, tolerant_buckets = tolerating
        # Normalized dates have fixed length 10 (YYYY-MM-DD), so position-aligned
        # encoding awards partial credit to single-digit typos (e.g. 1945-04-03 vs 1945-04-13).
        rows = [
            aligned_char_vector(
                value, max_length=max_length, buckets=tolerant_buckets, seed=seed
            )
            for value in normalized_values
        ]
    else:
        rows = [
            exact_hash_vector(value, blocks=blocks, buckets_per_block=buckets, seed=seed)
            for value in normalized_values
        ]
    matrix = np.stack(rows, axis=0)
    return AttributeBlock(cluster=matrix, match=matrix)


register_encoder(
    "fuzzy_text",
    dims=_fuzzy_text_dims,
    encode=_encode_fuzzy_text,
    validate=_validate_fuzzy_text,
    aliases=("text", "name"),
)
register_encoder(
    "exact",
    dims=_exact_dims,
    encode=_encode_exact,
    validate=_validate_exact,
    aliases=("categorical", "category"),
)
register_encoder(
    "date",
    dims=_exact_dims,
    encode=_encode_date,
    validate=_validate_date,
    aliases=("dob",),
)

__all__ = ["AttributeBlock"]
