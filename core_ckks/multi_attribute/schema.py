"""Declarative attribute schema describing attribute names, kinds, weights, and dimensions.

This generalizes the hardcoded name+DOB prototype to arbitrary attribute sets.
The protocol layer is agnostic to specific attributes and operates only on the
derived ``cluster_dim`` and ``match_dim`` widths.

The final encrypted score retains V1 semantics::

    S = sum_i w_i * sim_i(attribute_i)

Each attribute block is L2-normalized and scaled by ``sqrt(w_i)`` before
concatenation, so the CKKS dot product expands to the weighted sum above.

The JSON format stores attributes as a list (``{"attributes": [...]}``) because
attribute order is part of the vector layout and would be lost under
``sort_keys=True`` dictionary serialization.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

from config.params import (
    ATTRIBUTE_WEIGHT_SUM_TOLERANCE,
    CKKS_SLOT_LIMIT,
    MULTI_ATTRIBUTE_THRESHOLD,
    NAME_ATTRIBUTE,
)

from .registry import RegistryError, get_kind, registered_kinds

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# Allowed top-level keys in from_dict; reject extras to catch typos early.
_SCHEMA_KEYS = frozenset(
    {"attributes", "similarity_threshold", "name_attribute", "standardize_cluster"}
)


class SchemaError(ValueError):
    """Invalid attribute schema configuration."""


@dataclass(frozen=True, eq=True)
class AttributeSpec:
    """Declaration of a single attribute.

    ``params`` holds kind-specific options (e.g., ``cluster_dim`` for
    ``fuzzy_text`` or ``buckets_per_block`` for ``exact``), allowing custom
    kinds to define their own parameters without modifying this class.
    """

    name: str
    kind: str
    weight: float
    params: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "params", MappingProxyType(dict(self.params or {})))
        # Canonicalize aliases (e.g., "dob" -> "date") for stable JSON round-trips and fingerprints.
        name = str(self.kind).strip().lower()
        try:
            canonical = get_kind(name).name
        except RegistryError as exc:
            raise SchemaError(str(exc)) from exc
        object.__setattr__(self, "kind", canonical)

    def __hash__(self) -> int:
        # params is an unhashable mapping; hash the canonical JSON representation instead.
        return hash(self.canonical_json())

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), default=str)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "kind": self.kind, "weight": self.weight, **self.params}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "AttributeSpec":
        missing = [k for k in ("name", "kind", "weight") if k not in value]
        if missing:
            raise SchemaError(f"attribute entry is missing keys {missing}: {dict(value)}")
        params = {k: v for k, v in value.items() if k not in ("name", "kind", "weight")}
        return cls(
            name=str(value["name"]),
            kind=str(value["kind"]),
            weight=float(value["weight"]),
            params=params,
        )


@dataclass(frozen=True, eq=True)
class AttributeSchema:
    """Complete attribute declaration determining vector layout and dimensions."""

    attributes: Sequence[AttributeSpec | Mapping[str, Any]]
    similarity_threshold: float = MULTI_ATTRIBUTE_THRESHOLD
    name_attribute: str | None = None
    standardize_cluster: bool = True

    def __post_init__(self) -> None:
        specs: list[AttributeSpec] = []
        for item in self.attributes:
            if isinstance(item, AttributeSpec):
                specs.append(item)
            elif isinstance(item, Mapping):
                specs.append(AttributeSpec.from_dict(item))
            else:
                raise SchemaError(
                    f"attribute must be AttributeSpec or mapping, got {type(item)}"
                )
        object.__setattr__(self, "attributes", tuple(specs))

        # Auto-detect name_attribute when omitted, only if an attribute named
        # NAME_ATTRIBUTE has kind "fuzzy_text". Explicit mismatches fail closed
        # in _validate below.
        if self.name_attribute is None:
            for spec in specs:
                if spec.name == NAME_ATTRIBUTE and spec.kind == "fuzzy_text":
                    object.__setattr__(self, "name_attribute", NAME_ATTRIBUTE)
                    break

        self._validate()

    def __hash__(self) -> int:
        return hash(self.fingerprint())

    # -- Validation ---------------------------------------------------------

    def _validate(self) -> None:
        if not self.attributes:
            raise SchemaError("schema must declare at least one attribute")

        seen: set[str] = set()
        for spec in self.attributes:
            if not _IDENTIFIER.match(spec.name):
                raise SchemaError(
                    f"attribute name {spec.name!r} must match [A-Za-z_][A-Za-z0-9_]*"
                )
            if spec.name in seen:
                raise SchemaError(f"duplicate attribute name: {spec.name!r}")
            seen.add(spec.name)

            try:
                kind = get_kind(spec.kind)
            except RegistryError as exc:
                raise SchemaError(str(exc)) from exc
            try:
                kind.validate(spec)
            except ValueError as exc:
                raise SchemaError(str(exc)) from exc

            if not _is_finite(spec.weight):
                raise SchemaError(f"attribute {spec.name!r}: weight must be finite")
            if spec.weight < 0:
                raise SchemaError(f"attribute {spec.name!r}: weight must be >= 0")

        total = sum(s.weight for s in self.attributes)
        if abs(total - 1.0) > ATTRIBUTE_WEIGHT_SUM_TOLERANCE:
            raise SchemaError(
                f"attribute weights must sum to 1.0, got {total!r}. "
                "Use AttributeSchema.from_weights(..., normalize=True) to "
                "normalize automatically."
            )
        if not any(s.weight > 0 for s in self.attributes):
            raise SchemaError("at least one attribute weight must be > 0")

        if not _is_finite(self.similarity_threshold) or not (
            0.0 <= self.similarity_threshold <= 1.0
        ):
            raise SchemaError("similarity_threshold must be in [0, 1]")

        if self.name_attribute is not None:
            spec = self.spec(self.name_attribute)
            canonical = get_kind(spec.kind).name
            if canonical != "fuzzy_text":
                raise SchemaError(
                    f"name_attribute {self.name_attribute!r} must use kind "
                    f"'fuzzy_text', got {canonical!r}"
                )

        if self.cluster_dim <= 0 or self.match_dim <= 0:
            raise SchemaError("cluster_dim and match_dim must be positive")
        for label, dim in (("cluster_dim", self.cluster_dim), ("match_dim", self.match_dim)):
            if dim > CKKS_SLOT_LIMIT:
                raise SchemaError(
                    f"{label} ({dim}) exceeds the CKKS slot limit "
                    f"({CKKS_SLOT_LIMIT}); reduce attribute dims or bucket counts"
                )

    # -- Dimensions and layout ----------------------------------------------

    @property
    def cluster_dim(self) -> int:
        return sum(get_kind(s.kind).dims(s)[0] for s in self.attributes)

    @property
    def match_dim(self) -> int:
        return sum(get_kind(s.kind).dims(s)[1] for s in self.attributes)

    @property
    def weights(self) -> tuple[float, ...]:
        return tuple(s.weight for s in self.attributes)

    def _layout(self, index: int) -> dict[str, slice]:
        out: dict[str, slice] = {}
        offset = 0
        for spec in self.attributes:
            dim = get_kind(spec.kind).dims(spec)[index]
            out[spec.name] = slice(offset, offset + dim)
            offset += dim
        return out

    def layout(self) -> dict[str, slice]:
        """Return per-attribute slices within the cluster vector."""
        return self._layout(0)

    def match_layout(self) -> dict[str, slice]:
        """Return per-attribute slices within the match vector."""
        return self._layout(1)

    def spec(self, name: str) -> AttributeSpec:
        for spec in self.attributes:
            if spec.name == name:
                return spec
        raise SchemaError(f"unknown attribute: {name!r}")

    # -- Serialization ------------------------------------------------------

    def fingerprint(self) -> str:
        """Return a layout fingerprint sensitive to attribute order and parameters."""

        payload = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), default=str
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return {
            "similarity_threshold": self.similarity_threshold,
            "name_attribute": self.name_attribute,
            "standardize_cluster": self.standardize_cluster,
            "attributes": [s.to_dict() for s in self.attributes],
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any] | Sequence[Any]) -> "AttributeSchema":
        if isinstance(value, Mapping):
            unknown = sorted(set(value) - _SCHEMA_KEYS)
            if unknown:
                raise SchemaError(
                    f"unknown schema keys {unknown}; allowed: {sorted(_SCHEMA_KEYS)}"
                )
            attributes = value.get("attributes")
            if attributes is None:
                raise SchemaError("schema object requires an 'attributes' list")
            return cls(
                attributes=attributes,
                similarity_threshold=float(
                    value.get("similarity_threshold", MULTI_ATTRIBUTE_THRESHOLD)
                ),
                name_attribute=value.get("name_attribute"),
                standardize_cluster=bool(value.get("standardize_cluster", True)),
            )
        return cls(attributes=value)

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> "AttributeSchema":
        return cls.from_dict(json.loads(text))

    @classmethod
    def from_json_file(cls, path: str | Path) -> "AttributeSchema":
        with Path(path).open(encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))

    # -- Convenience constructors -------------------------------------------

    @classmethod
    def from_weights(
        cls,
        weights: Mapping[str, float],
        kinds: Mapping[str, str] | None = None,
        params: Mapping[str, Mapping[str, Any]] | None = None,
        *,
        normalize: bool = True,
        **schema_kwargs: Any,
    ) -> "AttributeSchema":
        """Build a schema quickly from ``{attribute_name: weight}``.

        Args:
            normalize: When ``True`` (default), normalize weights to sum to 1
                (useful for ratio weights like ``{"name": 3, "dob": 1}``); when
                ``False``, caller weights must already sum to 1.
        """

        if not weights:
            raise SchemaError("weights cannot be empty")
        kinds = dict(kinds or {})
        params = dict(params or {})
        total = sum(float(v) for v in weights.values())
        if total <= 0:
            raise SchemaError("weights must sum to a positive value")
        specs = [
            AttributeSpec(
                name=name,
                kind=kinds.get(name, "exact"),
                weight=(float(weight) / total) if normalize else float(weight),
                params=params.get(name, {}),
            )
            for name, weight in weights.items()
        ]
        return cls(attributes=tuple(specs), **schema_kwargs)

    @classmethod
    def default(cls) -> "AttributeSchema":
        """Return the V1 name+DOB schema, equivalent to default ``MultiAttributeConfig``."""

        from .config import MultiAttributeConfig

        return MultiAttributeConfig().to_schema()


SchemaLike = "AttributeSchema | MultiAttributeConfig | Mapping[str, Any] | None"


def resolve_schema(value: Any = None) -> AttributeSchema:
    """Coerce supported configuration inputs into an ``AttributeSchema``.

    Accepts ``None`` (default name+DOB), an ``AttributeSchema``, a mapping, or
    any object exposing ``to_schema()`` (such as ``MultiAttributeConfig``).
    """

    if value is None:
        return AttributeSchema.default()
    if isinstance(value, AttributeSchema):
        return value
    if isinstance(value, Mapping):
        return AttributeSchema.from_dict(value)
    to_schema = getattr(value, "to_schema", None)
    if callable(to_schema):
        return to_schema()
    raise TypeError(
        "cfg must be None, AttributeSchema, a mapping, or expose to_schema(); "
        f"got {type(value).__name__}"
    )


def schema_from_json_file(path: str | Path) -> AttributeSchema:
    return AttributeSchema.from_json_file(path)


def _is_finite(value: Any) -> bool:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return number == number and number not in (float("inf"), float("-inf"))


__all__ = [
    "AttributeSchema",
    "AttributeSpec",
    "SchemaError",
    "SchemaLike",
    "resolve_schema",
    "registered_kinds",
    "schema_from_json_file",
]
