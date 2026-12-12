"""Database-holder (Alice) admission gate for weighted PSI jobs.

The C++ protocol (core_psi/fused_secure_filter/experiments/weighted_psi_protocol.cpp)
answers up to ``nq`` membership questions per run and has no notion of who is
asking or how often. Call :func:`admit_job` in Alice's launcher BEFORE starting
the role process: it charges ``nq`` queries to the authenticated principal in
the shared ``QueryGuard`` (core_ckks/hardening/guard.py) and writes an audit
entry. Both roles' headers must be identical (the protocol checks a hash of
the header), so Alice's own header is what fixes nq and the threshold.

This does not make Bob's per-query input checks bilateral; see
docs/QUERIER_HARDENING.md section "Track B" for the in-circuit check that is
still needed.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "core_ckks"))
from hardening.guard import GuardError, QueryGuard  # noqa: E402

VERSION = "PFM_WEIGHTED_PSI_V1"


def parse_header(line: str) -> dict:
    parts = line.strip().split()
    if len(parts) != 8 or parts[0] != VERSION:
        raise ValueError("not a PFM_WEIGHTED_PSI_V1 header")
    names = ("database_count", "query_count", "capacity", "ranks", "chunk_bins", "threshold")
    try:
        values = dict(zip(names, map(int, parts[1:7])))
    except ValueError as error:
        raise ValueError("non-integer header field") from error
    semantic = parts[7]
    if len(semantic) != 64 or any(c not in "0123456789abcdef" for c in semantic):
        raise ValueError("semantic id must be canonical SHA256")
    return values | {"semantic_id": semantic}


def admit_job(header_line: str, guard: QueryGuard, principal: str, *,
              expected_threshold: int | None = None) -> dict:
    """Charge the job's query count to ``principal``; raise GuardError if refused."""
    header = parse_header(header_line)
    if expected_threshold is not None and header["threshold"] != expected_threshold:
        guard.audit.append("weighted_psi_job", principal=principal, decision="refused",
                           reason="threshold differs from published policy",
                           threshold=header["threshold"])
        raise GuardError("threshold differs from published policy")
    guard.charge(principal, header["query_count"], event="weighted_psi_job",
                 threshold=header["threshold"], semantic_id=header["semantic_id"][:16])
    return header


__all__ = ["GuardError", "admit_job", "parse_header"]
