"""Encode records into ``(cluster_vector, match_vector)`` pairs.

Driven by ``AttributeSchema``: each attribute is encoded via the registered
encoder for its kind, L2-normalized per block, scaled by ``sqrt(weight)``, and
concatenated in schema order. Under CKKS, the resulting dot product approximates::

    S = sum_i w_i * sim_i

For the default name+DOB schema, output is bit-identical to the V1
implementation: the same attribute order, 200-dim MinHash with per-block L2
normalization, identical date hash blocks, and ``sqrt(w)`` scaling.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import numpy as np

# Import kinds before encoding logic to register all built-in attribute kinds.
from . import kinds  # noqa: F401
from .hashing import _exact_hash_vector, exact_hash_vector, normalize_dob  # noqa: F401
from .model import AttributeRecord, MatchRecord, record_values
from .registry import AttributeBlock, encode_attribute
from .schema import AttributeSchema, resolve_schema

__all__ = [
    "AttributeBlock",
    "AttributeRecord",
    "MatchRecord",
    "encode_attribute_matrix",
    "encode_record_vectors",
    "attribute_similarities",
    "exact_hash_vector",
    "normalize_dob",
    "plaintext_similarity",
    "_exact_hash_vector",
]


RecordLike = "MatchRecord | AttributeRecord | Mapping[str, Any]"


def encode_attribute_matrix(
    records: Iterable[Any],
    cfg: Any = None,
) -> dict[str, AttributeBlock]:
    """Return unweighted encoded blocks per attribute for debugging and score breakdowns."""

    schema = resolve_schema(cfg)
    values = [record_values(record, schema) for record in records]
    return {
        spec.name: encode_attribute(spec, [v.get(spec.name) for v in values])
        for spec in schema.attributes
    }


def encode_record_vectors(
    records: Iterable[Any],
    cfg: Any = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode records into weighted cluster and final-match vectors.

    Args:
        records: Sequence of ``MatchRecord``, ``AttributeRecord``, or mappings.
        cfg: ``None`` (default name+DOB), ``AttributeSchema``,
            ``MultiAttributeConfig``, or an equivalent mapping.

    Returns:
        cluster_vectors: shape ``(n, schema.cluster_dim)``
        match_vectors: shape ``(n, schema.match_dim)``

    The dot product of two encoded vectors under any schema equals::

        sum_i w_i * sim_i
    """

    schema = resolve_schema(cfg)
    rows = list(records)
    if not rows:
        return (
            np.empty((0, schema.cluster_dim), dtype=np.float64),
            np.empty((0, schema.match_dim), dtype=np.float64),
        )

    values = [record_values(record, schema) for record in rows]

    cluster_parts: list[np.ndarray] = []
    match_parts: list[np.ndarray] = []
    for spec in schema.attributes:
        block = encode_attribute(spec, [v.get(spec.name) for v in values])
        scale = math.sqrt(spec.weight)
        cluster_parts.append(scale * block.cluster)
        match_parts.append(scale * block.match)

    return (
        np.concatenate(cluster_parts, axis=1).astype(np.float64),
        np.concatenate(match_parts, axis=1).astype(np.float64),
    )


def attribute_similarities(
    left: Any,
    right: Any,
    cfg: Any = None,
) -> dict[str, float]:
    """Return unweighted per-attribute similarities for tests and score breakdowns.

    Satisfies ``plaintext_similarity(left, right, cfg) == sum_i w_i * sim_i``.
    """

    schema = resolve_schema(cfg)
    blocks = encode_attribute_matrix([left, right], schema)
    return {
        spec.name: float(np.dot(blocks[spec.name].match[0], blocks[spec.name].match[1]))
        for spec in schema.attributes
    }


def plaintext_similarity(
    left: Any,
    right: Any,
    cfg: Any = None,
) -> float:
    """Plaintext reference score for tests/debugging only."""

    schema = resolve_schema(cfg)
    _, vectors = encode_record_vectors([left, right], schema)
    return float(np.dot(vectors[0], vectors[1]))
