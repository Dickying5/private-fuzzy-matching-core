"""Partition the database into **public** fixed-capacity blocks.

Blocks are public boundaries: block IDs, block capacity, and the storage order
of records within blocks are not secret. What is sensitive is "which blocks a
query touches" -- tracked by `candidate_selection`.

Three within-block ordering strategies to test whether surviving candidates
cluster within blocks:
    stored     Original database order
    cluster    Grouped by cluster, preserving original order within each cluster
    code       Grouped by cluster, then sorted by binary code within each cluster (similar codes adjacent)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class BlockLayout:
    order: np.ndarray        # (n,) record order across blocks: position -> db index
    block_of: np.ndarray     # (n,) db index -> block id
    block_size: int
    n_blocks: int
    strategy: str


def build_blocks(
    *,
    n: int,
    block_size: int,
    strategy: str,
    assignments: np.ndarray | None = None,
    codes: np.ndarray | None = None,
) -> BlockLayout:
    if strategy == "stored":
        order = np.arange(n)
    elif strategy in {"cluster", "code"}:
        if assignments is None:
            raise ValueError("cluster/code strategy needs assignments")
        # Sort by cluster first, then by within-cluster strategy
        cluster_num = np.asarray(assignments, dtype=np.int64)
        if strategy == "code":
            if codes is None:
                raise ValueError("code strategy needs codes")
            # Pack binary codes into big integers for sorting: (n, ell) bool -> arbitrary-precision int
            weights = 1 << np.arange(codes.shape[1], dtype=object)
            key = (codes.astype(object) * weights).sum(axis=1).astype(object)
            order = np.lexsort((np.array([int(v) for v in key], dtype=object), cluster_num))
            order = np.asarray(order, dtype=np.int64)
        else:
            order = np.argsort(cluster_num, kind="stable")
    else:
        raise ValueError(f"unknown strategy: {strategy}")

    block_of = np.empty(n, dtype=np.int64)
    block_of[order] = np.arange(n) // block_size
    return BlockLayout(order=order, block_of=block_of, block_size=block_size,
                       n_blocks=int(np.ceil(n / block_size)), strategy=strategy)
