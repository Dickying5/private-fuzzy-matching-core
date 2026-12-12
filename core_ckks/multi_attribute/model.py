from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from .schema import AttributeSchema


@dataclass(frozen=True)
class MatchRecord:
    """One entity record used by the first multi-attribute prototype.

    ``dob`` may be omitted. Missing attributes contribute zero score rather than
    being encoded as a literal string such as ``"null"``.

    This is the V1 fixed two-attribute record type. Its fields and order are
    preserved so positional calls like ``MatchRecord("John Smith", "2001-05-17")``
    continue to work. Use :class:`AttributeRecord` for variable attribute sets.
    """

    name: str
    dob: str | None = None
    record_id: str | None = None


@dataclass(frozen=True)
class AttributeRecord:
    """Record with an arbitrary set of attributes, paired with ``AttributeSchema``.

    Attribute names absent from ``values`` are treated as missing and encoded as
    all-zero blocks (contributing 0 to similarity).
    """

    values: Mapping[str, Any] = field(default_factory=dict)
    record_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", dict(self.values or {}))

    def get(self, name: str, default: Any = None) -> Any:
        return self.values.get(name, default)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.values)

    @classmethod
    def from_match_record(
        cls,
        record: MatchRecord,
        *,
        name_attribute: str = "name",
        dob_attribute: str = "dob",
    ) -> "AttributeRecord":
        values: dict[str, Any] = {name_attribute: record.name}
        if record.dob is not None:
            values[dob_attribute] = record.dob
        return cls(values=values, record_id=record.record_id)


def record_values(record: Any, schema: AttributeSchema) -> dict[str, Any]:
    """Coerce a record to ``{attribute_name: value}`` for attributes declared in ``schema``.

    Resolution order:

    1. :class:`AttributeRecord` -> read directly from ``values``.
    2. ``Mapping`` -> read as a dictionary.
    3. Any other object -> look up ``getattr(record, spec.name, None)`` per
       attribute, with a legacy bridge mapping ``record.name`` onto
       ``schema.name_attribute`` so ``MatchRecord("John Smith", ...)`` encodes
       cleanly without knowing about the schema.

    Keys not declared in ``schema`` are ignored, since ``schema`` is the single
    authority for vector layout and CSV rows often carry extra columns.
    """

    if isinstance(record, AttributeRecord):
        source: Mapping[str, Any] = record.values
    elif isinstance(record, Mapping):
        source = record
    else:
        source = {}
        for spec in schema.attributes:
            value = getattr(record, spec.name, None)
            if value is not None:
                source[spec.name] = value
        if schema.name_attribute and schema.name_attribute not in source:
            legacy_name = getattr(record, "name", None)
            if legacy_name is not None:
                source = {**source, schema.name_attribute: legacy_name}

    return {spec.name: source.get(spec.name) for spec in schema.attributes}


__all__ = ["AttributeRecord", "MatchRecord", "record_values"]
