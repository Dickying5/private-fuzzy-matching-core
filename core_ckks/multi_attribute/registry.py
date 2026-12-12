"""Attribute encoder registry mapping an attribute kind to a vector block.

Design notes
------------
* ``AttributeSpec`` declares only ``kind`` and ``params``; dimensions and
  encoding behavior are resolved from the registered ``AttributeKind``. Adding
  a new attribute type requires only ``register_encoder``, with no protocol
  changes.
* Each encoder returns unweighted ``(cluster, match)`` matrices. Callers scale
  each block by ``sqrt(weight)`` so CKKS inner products approximate
  ``sum_i w_i * sim_i``.
* ``encode_attribute`` asserts that encoded shapes match ``kind.dims()``,
  guaranteeing layout consistency with declared schemas.

This module avoids importing ``schema`` at runtime (TYPE_CHECKING only) to
prevent a circular dependency with ``schema -> registry``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - type annotations only
    from .schema import AttributeSpec


class RegistryError(ValueError):
    """Registry error (unknown kind, duplicate registration, or shape mismatch)."""


@dataclass(frozen=True)
class AttributeBlock:
    """Encoded cluster and match blocks of shape ``(n, cluster_dim)`` and ``(n, match_dim)``."""

    cluster: np.ndarray
    match: np.ndarray


DimsFn = Callable[["AttributeSpec"], "tuple[int, int]"]
EncodeFn = Callable[[Sequence[Any], "AttributeSpec"], AttributeBlock]
ValidateFn = Callable[["AttributeSpec"], None]


@dataclass(frozen=True)
class AttributeKind:
    """Registered attribute kind defining dimension calculation, encoding, and validation."""

    name: str
    dims: DimsFn
    encode: EncodeFn
    validate: ValidateFn


_KINDS: dict[str, AttributeKind] = {}
_ALIASES: dict[str, str] = {}
_BUILTINS_LOADED = False


def _ensure_builtins() -> None:
    """Lazily register built-in kinds to avoid a circular import between registry and kinds.

    Ensures built-in kinds are registered on first lookup regardless of whether
    callers import ``multi_attribute``, ``multi_attribute.encoder``, or
    ``multi_attribute.registry`` first.
    """

    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    _BUILTINS_LOADED = True
    from importlib import import_module

    import_module(".kinds", __package__)


def _canonical_kind(name: str) -> str:
    key = str(name).strip().lower()
    return _ALIASES.get(key, key)


def register_encoder(
    name: str,
    *,
    dims: DimsFn,
    encode: EncodeFn,
    validate: ValidateFn | None = None,
    aliases: Sequence[str] = (),
    replace: bool = False,
) -> None:
    """Register an attribute encoder kind.

    Args:
        name: Kind name (case-insensitive).
        dims: Callable ``spec -> (cluster_dim, match_dim)``.
        encode: Callable ``(values, spec) -> AttributeBlock``.
        validate: Optional parameter validator raising ``ValueError`` on invalid config.
        aliases: Optional alternative names mapping to this kind.
        replace: Allow overwriting an existing registration (intended for tests).
    """

    _ensure_builtins()
    key = str(name).strip().lower()
    if not key:
        raise RegistryError("Attribute kind name cannot be empty")
    if key in _KINDS and not replace:
        raise RegistryError(f"Attribute kind already registered: {key}")

    _KINDS[key] = AttributeKind(
        name=key,
        dims=dims,
        encode=encode,
        validate=validate or (lambda spec: None),
    )
    for alias in aliases:
        alias_key = str(alias).strip().lower()
        if alias_key and alias_key != key:
            _ALIASES[alias_key] = key


def unregister_encoder(name: str, *, aliases: Sequence[str] = ()) -> None:
    """Remove a registered kind (primarily for restoring state in test fixtures)."""

    _ensure_builtins()
    _KINDS.pop(_canonical_kind(name), None)
    for alias in aliases:
        _ALIASES.pop(str(alias).strip().lower(), None)


def get_kind(name: str) -> AttributeKind:
    """Look up a kind by name or alias, listing available kinds on failure."""

    _ensure_builtins()
    key = _canonical_kind(name)
    try:
        return _KINDS[key]
    except KeyError as exc:
        raise RegistryError(
            f"Unknown attribute kind: {name!r}. Available: {sorted(_KINDS)}"
        ) from exc


def registered_kinds() -> tuple[str, ...]:
    """Return all registered canonical kind names (excluding aliases) in sorted order."""

    _ensure_builtins()
    return tuple(sorted(_KINDS))


def encode_attribute(
    spec: "AttributeSpec",
    values: Sequence[Any],
) -> AttributeBlock:
    """Encode an attribute column and verify its shape matches the declared dimensions."""

    kind = get_kind(spec.kind)
    expected_cluster, expected_match = kind.dims(spec)
    block = kind.encode(list(values), spec)

    n = len(values)
    if block.cluster.shape != (n, expected_cluster):
        raise RegistryError(
            f"kind {kind.name!r} declared cluster dim {expected_cluster} but "
            f"encoded {block.cluster.shape} for attribute {spec.name!r}"
        )
    if block.match.shape != (n, expected_match):
        raise RegistryError(
            f"kind {kind.name!r} declared match dim {expected_match} but "
            f"encoded {block.match.shape} for attribute {spec.name!r}"
        )
    return block


__all__ = [
    "AttributeBlock",
    "AttributeKind",
    "RegistryError",
    "encode_attribute",
    "get_kind",
    "register_encoder",
    "registered_kinds",
    "unregister_encoder",
]
