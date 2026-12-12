"""Translate logical candidates into **block indices** and track three distinct counts.

Three counts (all required; fewer logical candidates does not equal less actual compute):

    logical_candidates   How many candidates survive coarse filtering
    blocks_executed      How many blocks CKKS actually processes (maximum across queries under fixed shape)
    processed_positions  blocks_executed * block_size -- the actual slot volume populated in CKKS

## Leakage modes

    public_index   Per-query block indices given to B in plaintext -- saves compute, but leaks access pattern
    fixed_count    Block count padded to global maximum -- leaks the upper bound, not per-query exact counts
    secret_index   Indices kept secret -- unsupported by current CKKS stack; baseline reference (full scan)

Why `secret_index` degrades to a full scan: B does not know which blocks to evaluate, so it must evaluate all of them.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from fusion.database_layout.build_candidate_blocks import BlockLayout


@dataclass
class ExecutionPlan:
    leakage_mode: str
    block_size: int
    blocks_per_query: np.ndarray        # (m,) actual blocks executed per query
    blocks_executed: int                # Actual blocks executed under fixed shape (= maximum)
    processed_positions: int            # blocks_executed * block_size
    logical_candidates: np.ndarray      # (m,) logical candidate counts
    block_sets: list[np.ndarray] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def build_execution_plan(
    *,
    survivors: list[np.ndarray],
    layout: BlockLayout,
    max_size: int,
    leakage_mode: str = "public_index",
) -> ExecutionPlan:
    m = len(survivors)
    logical = np.array([s.size for s in survivors], dtype=np.int64)
    block_sets: list[np.ndarray] = []
    per_query_blocks = np.zeros(m, dtype=np.int64)

    for q, s in enumerate(survivors):
        if s.size:
            blocks = np.unique(layout.block_of[s])
        else:
            blocks = np.zeros(0, dtype=np.int64)
        block_sets.append(blocks)
        per_query_blocks[q] = blocks.size

    notes: list[str] = []
    if leakage_mode == "secret_index":
        # B does not know block indices -> must scan all blocks (approximated here by full selected-cluster width)
        blocks_executed = int(np.ceil(max_size / layout.block_size))
        notes.append("secret_index: B cannot learn block indices and falls back to a full scan; "
                     "this is the true cost of hiding access patterns on the current CKKS stack")
    elif leakage_mode == "fixed_count":
        blocks_executed = int(per_query_blocks.max())
        notes.append("fixed_count: block count padded to the global max; leaks the upper bound but not per-query exact counts")
    else:
        blocks_executed = int(per_query_blocks.max())
        notes.append("public_index: block indices visible in plaintext; saves compute but leaks access pattern (upper-bound estimate)")

    return ExecutionPlan(
        leakage_mode=leakage_mode,
        block_size=layout.block_size,
        blocks_per_query=per_query_blocks,
        blocks_executed=blocks_executed,
        processed_positions=blocks_executed * layout.block_size,
        logical_candidates=logical,
        block_sets=block_sets,
        notes=notes,
    )
