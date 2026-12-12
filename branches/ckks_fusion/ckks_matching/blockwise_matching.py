"""Cost model for the blockwise path: evaluate only blocks named by the execution plan.

Key difference from the baseline: when block indices are public, B knows directly
which records to evaluate and **no longer needs a one-hot selector**, leaving only
per-feature ct-pt dot products per tile.

This is both the source of the compute savings and the source of access-pattern
leakage -- the two are inseparable.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

SLOT_CAPACITY = 4096


@dataclass
class BlockwiseCost:
    tile_width: int
    tiles_per_block: int
    blocks: int
    tiles: int
    ct_pt_mul: int
    ct_ct_mul: int


def blockwise_cost(*, batch_size: int, block_size: int, blocks: int, dim: int) -> BlockwiseCost:
    T = SLOT_CAPACITY // batch_size
    tiles_per_block = max(1, math.ceil(block_size / T))
    tiles = tiles_per_block * blocks
    return BlockwiseCost(
        tile_width=T,
        tiles_per_block=tiles_per_block,
        blocks=blocks,
        tiles=tiles,
        ct_pt_mul=tiles * dim,   # no selector
        ct_ct_mul=0,
    )
