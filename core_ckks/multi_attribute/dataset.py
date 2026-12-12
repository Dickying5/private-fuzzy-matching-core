"""Load CSV datasets as ``AttributeRecord`` objects for the multi-attribute protocol.

Intentionally leaves ``data_pipeline`` untouched: its contract
(``NameRecord``/``PreparedName``) is name-only, and adding attribute fields
there would ripple across adapters, builders, I/O, and manifests for no gain.
Multi-attribute CSV loading therefore lives directly in this module without
altering the existing name-only production path.

Usage::

    records_b, queries = load_dataset_pair(
        "dataset/febrl/dataset4a.csv",
        "dataset/febrl/dataset4b.csv",
        attribute_columns={
            "name": ["given_name", "surname"],
            "dob": "date_of_birth",
            "address": ["street_number", "address_1", "address_2"],
        },
        link_mode=True,
    )
"""

from __future__ import annotations

import csv
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .model import AttributeRecord

# FEBRL rec_id values have the form ``rec-1070-org`` / ``rec-1070-dup-0``,
# where the numeric entity ID provides ground-truth linkage.
_FEBRL_ID = re.compile(r"^rec-(?P<entity>\d+)-(?P<role>org|dup)(?:-\d+)?$")
_FEBRL_SEPARATOR = "-dup-"


@dataclass(frozen=True)
class AttributeQuery:
    """A labelled query record."""

    record: AttributeRecord
    label: bool
    expected_record_ids: frozenset[str] = field(default_factory=frozenset)


def _read_csv(path: str | Path, encoding: str) -> list[dict[str, str]]:
    """Read a CSV file and strip leading whitespace from headers and values.

    FEBRL headers look like ``rec_id, given_name, surname, ...`` with a leading
    space before each column name. Without stripping, lookups like
    ``row["given_name"]`` fail with a misleading unknown-column error.
    """

    with Path(path).open(newline="", encoding=encoding) as handle:
        reader = csv.DictReader(handle, skipinitialspace=True)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file has no header row: {path}")
        reader.fieldnames = [name.strip() for name in reader.fieldnames]
        return [dict(row) for row in reader]


def _project_row(
    row: Mapping[str, str],
    attribute_columns: Mapping[str, str | Sequence[str]],
    *,
    path: str | Path,
) -> dict[str, Any]:
    """Project a CSV row using ``{attribute_name: column_or_columns}``.

    Multiple columns are joined with spaces while skipping empty values. If all
    columns for an attribute are empty, the key is omitted so encoding produces
    an all-zero block (zero score contribution). Unknown column names raise an
    error immediately so typos are never silently ignored.
    """

    values: dict[str, Any] = {}
    for name, columns in attribute_columns.items():
        if isinstance(columns, str):
            column_list = [columns]
        else:
            column_list = list(columns)

        parts: list[str] = []
        for column in column_list:
            if column not in row:
                raise ValueError(f"{path}: unknown column {column!r} for attribute {name!r}")
            text = (row[column] or "").strip()
            if text:
                parts.append(text)
        if parts:
            values[name] = " ".join(parts)
    return values


def load_attribute_records(
    path: str | Path,
    attribute_columns: Mapping[str, str | Sequence[str]],
    *,
    id_column: str | None = None,
    encoding: str = "utf-8",
    limit: int | None = None,
    id_prefix: str | None = None,
) -> list[AttributeRecord]:
    """Read a CSV file and return a list of ``AttributeRecord`` instances."""

    rows = _read_csv(path, encoding)
    if not rows:
        raise ValueError(f"CSV file has no data rows: {path}")

    records: list[AttributeRecord] = []
    for index, row in enumerate(rows):
        if limit is not None and len(records) >= limit:
            break
        values = _project_row(row, attribute_columns, path=path)
        if not values:
            continue
        if id_column:
            if id_column not in row:
                raise ValueError(f"{path}: unknown id column {id_column!r}")
            record_id = (row[id_column] or "").strip() or None
        else:
            record_id = f"{id_prefix or 'row'}-{index + 1}"
        records.append(AttributeRecord(values=values, record_id=record_id))
    return records


def load_attribute_queries(
    path: str | Path,
    attribute_columns: Mapping[str, str | Sequence[str]],
    *,
    id_column: str | None = None,
    label_column: str | None = None,
    expected_ids_column: str | None = None,
    expected_ids_separator: str = "|",
    encoding: str = "utf-8",
    limit: int | None = None,
) -> list[AttributeQuery]:
    """Read a CSV file of labelled queries."""

    rows = _read_csv(path, encoding)
    if not rows:
        raise ValueError(f"CSV file has no data rows: {path}")

    queries: list[AttributeQuery] = []
    for index, row in enumerate(rows):
        if limit is not None and len(queries) >= limit:
            break
        values = _project_row(row, attribute_columns, path=path)
        if not values:
            continue

        expected: frozenset[str] = frozenset()
        if expected_ids_column:
            if expected_ids_column not in row:
                raise ValueError(f"{path}: unknown expected-ids column {expected_ids_column!r}")
            expected = frozenset(
                part.strip()
                for part in (row[expected_ids_column] or "").split(expected_ids_separator)
                if part.strip()
            )

        if label_column:
            if label_column not in row:
                raise ValueError(f"{path}: unknown label column {label_column!r}")
            label = (row[label_column] or "").strip().lower() in {"true", "1", "yes", "y"}
        else:
            label = bool(expected)
        if not label:
            expected = frozenset()

        record_id = (row[id_column] or "").strip() if id_column else f"query-{index + 1}"
        queries.append(
            AttributeQuery(
                record=AttributeRecord(values=values, record_id=record_id or None),
                label=label,
                expected_record_ids=expected,
            )
        )
    return queries


def apply_labels(
    queries: Sequence[AttributeQuery],
    path: str | Path,
    *,
    id_column: str = "query_id",
    label_column: str = "label",
    expected_column: str = "true_entity_id",
    expected_ids_separator: str = "|",
    encoding: str = "utf-8",
) -> list[AttributeQuery]:
    """Attach ground-truth labels from a separate CSV file to loaded queries.

    Generators may write ground truth to a standalone ``labels.csv``
    (``query_id,true_entity_id,label``) while leaving the query CSV unlabelled.
    Queries absent from the labels file are kept unchanged without guessing.
    """

    truth = _read_csv(path, encoding)
    by_id: dict[str, tuple[bool, frozenset[str]]] = {}
    for row in truth:
        query_id = (row.get(id_column) or "").strip()
        if not query_id:
            continue
        label = (row.get(label_column) or "").strip().lower() in {"true", "1", "yes", "y"}
        raw = (row.get(expected_column) or "").strip()
        expected = (
            frozenset(part.strip() for part in raw.split(expected_ids_separator) if part.strip())
            if raw
            else frozenset()
        )
        by_id[query_id] = (label, expected if label else frozenset())

    out: list[AttributeQuery] = []
    for query in queries:
        entry = by_id.get(query.record.record_id or "")
        if entry is None:
            out.append(query)
        else:
            out.append(
                AttributeQuery(
                    record=query.record, label=entry[0], expected_record_ids=entry[1]
                )
            )
    return out


def febrl_entity_id(rec_id: str) -> str:
    """Extract the entity ID from a FEBRL ``rec-<N>-org`` or ``rec-<N>-dup-<M>`` ID."""

    match = _FEBRL_ID.match(str(rec_id).strip())
    if not match:
        raise ValueError(
            f"malformed FEBRL rec_id {rec_id!r}; expected rec-<N>-org or rec-<N>-dup-<M>"
        )
    return match.group("entity")


def load_febrl_pair(
    originals_path: str | Path,
    duplicates_path: str | Path,
    attribute_columns: Mapping[str, str | Sequence[str]],
    *,
    id_column: str = "rec_id",
    encoding: str = "utf-8",
    limit: int | None = None,
    database_limit: int | None = None,
    drop_orphans: bool = True,
) -> tuple[list[AttributeRecord], list[AttributeQuery]]:
    """Load a FEBRL 4a/4b pair, deriving ground-truth linkage from ``rec_id``.

    Returns ``(database, queries)`` where the database holds original records
    (``-org``) and queries hold perturbed duplicates (``-dup``), each with
    ``label=True`` pointing to the matching original ``record_id``.

    ``limit`` caps only the number of queries while ``database_limit`` caps the
    database size. These must stay separate because 4a ``rec_id`` rows are not
    sorted; applying ``limit`` to both would push most originals out of the
    database. FEBRL 4a/4b has no negative examples -- every duplicate is a true
    match.

    Args:
        drop_orphans: Drop duplicates whose original record is not loaded in the
            database. Dropping is preferred over marking them negative, which
            would create false negatives.
    """

    database = load_attribute_records(
        originals_path,
        attribute_columns,
        id_column=id_column,
        encoding=encoding,
        limit=database_limit,
    )

    by_entity: dict[str, str] = {}
    for record in database:
        entity = febrl_entity_id(record.record_id or "")
        by_entity.setdefault(entity, record.record_id or "")

    rows = _read_csv(duplicates_path, encoding)
    queries: list[AttributeQuery] = []
    for index, row in enumerate(rows):
        # Filter before counting so limit yields `limit` usable queries rather than orphans.
        if limit is not None and len(queries) >= limit:
            break
        values = _project_row(row, attribute_columns, path=duplicates_path)
        if not values:
            continue
        rec_id = (row[id_column] or "").strip()
        entity = febrl_entity_id(rec_id)
        target = by_entity.get(entity)
        if target is None and drop_orphans:
            continue
        queries.append(
            AttributeQuery(
                record=AttributeRecord(values=values, record_id=rec_id or f"dup-{index + 1}"),
                label=target is not None,
                expected_record_ids=frozenset({target}) if target else frozenset(),
            )
        )
    return database, queries


def load_dataset_pair(
    database_path: str | Path,
    queries_path: str | Path,
    attribute_columns: Mapping[str, str | Sequence[str]],
    *,
    id_column: str | None = None,
    query_id_column: str | None = None,
    label_column: str | None = None,
    expected_ids_column: str | None = None,
    encoding: str = "utf-8",
    limit: int | None = None,
    database_limit: int | None = None,
) -> tuple[list[AttributeRecord], list[AttributeQuery]]:
    """Load a generic database + queries CSV pair.

    ``limit`` caps query count and ``database_limit`` caps database size (see
    ``load_febrl_pair``).
    """

    return (
        load_attribute_records(
            database_path,
            attribute_columns,
            id_column=id_column,
            encoding=encoding,
            limit=database_limit,
        ),
        load_attribute_queries(
            queries_path,
            attribute_columns,
            id_column=query_id_column,
            label_column=label_column,
            expected_ids_column=expected_ids_column,
            encoding=encoding,
            limit=limit,
        ),
    )


__all__ = [
    "AttributeQuery",
    "apply_labels",
    "febrl_entity_id",
    "load_attribute_queries",
    "load_attribute_records",
    "load_dataset_pair",
    "load_febrl_pair",
]
