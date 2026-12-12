"""Load job files combining a schema definition with dataset mappings.

Separated so plaintext consumers (such as calibration scripts) can load job
configs without pulling in HE dependencies like TenSEAL, while encrypted
two-round demos share the exact same loader.

This module touches only CSV/JSON/schema logic and never imports tenseal.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .dataset import (
    apply_labels,
    load_attribute_queries,
    load_attribute_records,
    load_febrl_pair,
)
from .schema import AttributeSchema
from .aliases import (
    expand_alias_truth,
    load_alias_database,
    validate_alias_config,
    validate_single_query_alias,
)

__all__ = ["ROOT", "load_data", "load_job", "resolve_path"]

# Resolve relative paths against the repository root.
ROOT = Path(__file__).resolve().parents[1]


def resolve_path(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else (ROOT / candidate)


def load_job(path: str | Path) -> dict:
    """Load a JSON job file.

    Accepts two formats:

    * ``{"attributes": [...]}`` -- bare schema where CSV column names default
      to the attribute names.
    * ``{"schema": {...}, "attribute_columns": {...}, ...}`` -- full job
      configuration with explicit dataset mappings.

    Keys prefixed with an underscore (e.g., ``_comment``) are ignored as
    comments.
    """

    with Path(path).open(encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict):
        raise SystemExit(f"{path}: job file must be a JSON object")

    if "attributes" in raw:
        job: dict[str, Any] = {"schema": raw, "attribute_columns": None}
    else:
        job = {k: v for k, v in raw.items() if not k.startswith("_")}
        if "schema" not in job:
            raise SystemExit(f"{path}: job file needs either 'attributes' or 'schema'")

    schema = AttributeSchema.from_dict(job["schema"])
    columns = job.get("attribute_columns") or {spec.name: spec.name for spec in schema.attributes}

    missing = [spec.name for spec in schema.attributes if spec.name not in columns]
    if missing:
        raise SystemExit(f"{path}: attribute_columns is missing entries for {missing}")

    job["schema_object"] = schema
    job["attribute_columns"] = columns
    if "database_aliases" in job:
        validate_alias_config(job["database_aliases"], schema, columns)
        if job.get("link_mode") == "febrl":
            raise ValueError("database_aliases is not supported with FEBRL entity-ID linking")
    return job


def load_data(job: dict, limit: int | None, database_limit: int | None):
    schema: AttributeSchema = job["schema_object"]
    columns = job["attribute_columns"]
    database_path = job.get("database")
    queries_path = job.get("queries")
    if not database_path or not queries_path:
        raise SystemExit("job file needs 'database' and 'queries' paths")

    database_path, queries_path = resolve_path(database_path), resolve_path(queries_path)

    if job.get("link_mode") == "febrl":
        database, queries = load_febrl_pair(
            database_path,
            queries_path,
            columns,
            id_column=job.get("id_column", "rec_id"),
            limit=limit,
            database_limit=database_limit,
        )
    else:
        alias_ids = None
        if "database_aliases" in job:
            validate_alias_config(job["database_aliases"], schema, columns)
            validate_single_query_alias(queries_path, job["database_aliases"])
            database, alias_ids = load_alias_database(
                database_path, columns, options=job["database_aliases"],
                id_column=job.get("id_column"), limit=database_limit,
            )
        else:
            database = load_attribute_records(
                database_path, columns, id_column=job.get("id_column"), limit=database_limit
            )
        queries = load_attribute_queries(
            queries_path,
            columns,
            id_column=job.get("query_id_column"),
            label_column=job.get("label_column"),
            expected_ids_column=job.get("expected_ids_column"),
            limit=limit,
        )
        if job.get("labels"):
            queries = apply_labels(queries, resolve_path(job["labels"]))
        if alias_ids is not None:
            queries = expand_alias_truth(queries, alias_ids)
        job["_loaded_database_stats"] = {
            "source_database_entities": len(alias_ids) if alias_ids is not None else len(database),
            "encoded_database_entries": len(database),
            "name_alias_alternatives": alias_ids is not None,
            "clustering_scope": "source-entities" if alias_ids is not None else "database-entries",
        }

    if not database:
        raise SystemExit(f"no usable records loaded from {database_path}")
    if not queries:
        raise SystemExit(f"no usable queries loaded from {queries_path}")
    return database, queries
