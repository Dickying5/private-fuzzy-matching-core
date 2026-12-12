"""Candidate discovery: filter surviving candidates within the selected cluster via binary code Hamming <= d.

Performs no cryptography; outputs **logical candidates** (DB indices). Whether
this leaks information and whether it translates into lower actual compute are
accounted for by `build_execution_plan` and `leakage_audit`.
"""
from __future__ import annotations

import numpy as np


def filter_candidates(
    *,
    assignments: np.ndarray,
    query_codes: np.ndarray,
    db_codes: np.ndarray,
    selected_clusters: np.ndarray,
    ell: int,
    d: int,
) -> list[np.ndarray]:
    """Return surviving candidates per query within its selected cluster (DB indices in DB order)."""
    survivors: list[np.ndarray] = []
    for q in range(query_codes.shape[0]):
        members = np.flatnonzero(assignments == selected_clusters[q])
        if members.size == 0:
            survivors.append(members)
            continue
        dist = (query_codes[q, :ell][None, :] != db_codes[members, :ell]).sum(axis=1)
        survivors.append(members[dist <= d])
    return survivors
