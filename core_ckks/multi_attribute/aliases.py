"""Opt-in alias alternatives: one indexed candidate per name, not concatenated text.

Expansion is B-local preprocessing. Existing linear CKKS scoring and private
selectors are unchanged; candidates for the same entity are alternative records.
Truth expansion below is evaluation-only and never used to encode requests.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
import hashlib
from pathlib import Path

from preprocessing.text_cleaner import clean_name_unicode
from .dataset import _read_csv, load_attribute_records
from .model import AttributeRecord


@dataclass(frozen=True)
class AliasDatabase(Sequence):
    """Match alternatives retain their original entity-level clustering geometry."""

    records: tuple[AttributeRecord, ...]
    entity_records: tuple[AttributeRecord, ...]
    entity_indices: tuple[int, ...]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return self.records[index]

    def __iter__(self):
        return iter(self.records)


def validate_alias_config(options, schema, attribute_columns):
    if not isinstance(options, dict) or set(options) != {"attribute", "columns"}:
        raise ValueError("database_aliases requires exactly attribute and columns")
    attribute, columns = options["attribute"], options["columns"]
    specs = {spec.name: spec for spec in schema.attributes}
    if not isinstance(attribute, str) or attribute not in specs or specs[attribute].kind != "fuzzy_text":
        raise ValueError("database_aliases attribute must be an existing fuzzy_text attribute")
    if (not isinstance(columns, list) or len(columns) < 2
            or any(not isinstance(c, str) or not c.strip() for c in columns)
            or len(set(columns)) != len(columns)):
        raise ValueError("database_aliases columns must contain at least two distinct column names")
    if attribute_columns[attribute] != columns:
        raise ValueError("database_aliases columns must equal the attribute_columns mapping")


def load_alias_database(path: str | Path, attribute_columns, *, options, id_column, limit=None):
    if not id_column:
        raise ValueError("database_aliases requires an explicit database id_column")
    source = _read_csv(path, "utf-8")
    raw = {}
    for row in source:
        if id_column not in row:
            raise ValueError(f"{path}: unknown id column {id_column!r}")
        rid = (row[id_column] or "").strip()
        if not rid or rid in raw:
            raise ValueError("database_aliases requires nonempty unique source entity IDs")
        raw[rid] = row
    entities = load_attribute_records(path, attribute_columns, id_column=id_column, limit=limit)
    result, truth, entity_indices = [], {}, []
    used_ids = set(raw)
    attribute = options["attribute"]
    for entity_index, record in enumerate(entities):
        row = raw[record.record_id]
        aliases, seen = [], set()
        for column in options["columns"]:
            if column not in row:
                raise ValueError(f"{path}: unknown alias column {column!r}")
            text = (row[column] or "").strip()
            normalized = clean_name_unicode(text)
            if normalized and normalized not in seen:
                seen.add(normalized)
                aliases.append((text, normalized))
        # Missing names retain the other fields, with a zero name block.
        if not aliases:
            aliases = [(None, "")]
        ids = []
        for position, (text, normalized) in enumerate(aliases):
            rid = record.record_id
            if position:
                digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
                rid = f"{record.record_id}::alias:{digest}"
                if rid in used_ids:
                    raise ValueError("generated alias ID collides with a source or alias ID")
                used_ids.add(rid)
            values = dict(record.values)
            values.pop(attribute, None)
            if text is not None:
                values[attribute] = text
            result.append(AttributeRecord(values, rid))
            entity_indices.append(entity_index)
            ids.append(rid)
        truth[record.record_id] = frozenset(ids)
    return AliasDatabase(tuple(result), tuple(entities), tuple(entity_indices)), truth


def validate_single_query_alias(path: str | Path, options):
    """A query stays one query; reject silently concatenating multiple alternatives."""
    for row in _read_csv(path, "utf-8"):
        if any(column not in row for column in options["columns"]):
            raise ValueError(f"{path}: unknown query alias column")
        if sum(bool((row[column] or "").strip()) for column in options["columns"]) > 1:
            raise ValueError("alias-mode queries must carry at most one name alternative")


def expand_alias_truth(queries, entity_alias_ids):
    return [replace(query, expected_record_ids=frozenset(
        alias_id for rid in query.expected_record_ids
        for alias_id in entity_alias_ids.get(rid, frozenset({rid}))
    )) for query in queries]
