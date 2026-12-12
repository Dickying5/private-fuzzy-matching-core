"""Adapt a candidate envelope into the input layout for batched CKKS matching.

The three trust levels yield completely different adaptation outcomes, and
**only the first two are executable**:

  plaintext_index -> Block-index batch (Mode B). Executable, but block indices
                     are visible to B, which leaks the set of records touched
                     by the query. This is a **performance upper bound**, not a
                     privacy-preserving protocol.
  fixed_shape     -> Falls back to the original fixed shape (Mode C). Executable
                     and preserves cluster hiding, but has the same computation
                     cost as the baseline (no speedup).
  secret_share    -> **Raises FusionBlocked** (Mode D is not realizable).

## Why secret_share inevitably fails (three independent reasons; any one blocks it)

1. **Incompatible representation**: Approx-PSI outputs per-party XOR shares
   (`flag_share` in `include/secure/ss_psi.h`). CKKS can only consume
   ciphertexts or plaintexts; a secret share is neither a ciphertext (cannot be
   evaluated homomorphically) nor a plaintext (cannot be used directly for layout).
2. **Conversion requires disallowed primitives**: Turning shares into a
   CKKS-usable plaintext layout leaves only two paths -- reconstructing at one
   party (leaking the candidate set to B or the selection result to A), or
   performing homomorphic/MPC re-encryption (MPC is disallowed, and homomorphic
   re-encryption requires additional multiplicative depth).
3. **Insufficient depth budget**: `COEFF_MOD_BIT_SIZES=[60,40,40,60]` provides
   only 2 multiplicative levels, and the matching kernel itself already uses
   both levels (selector ct-pt multiplication + query ct-ct multiplication).
   Any homomorphic conversion inserted before matching requires extra depth.

Moreover, the Approx-PSI implementation itself depends on OT:
`find_package(emp-ot REQUIRED)` in `CMakeLists.txt:82-84`, `volePSI::RsCpsi*`
at the PSI layer, and `emp::SH2PCSession` at the GC layer. Under the
"no MPC/OT" constraint, Approx-PSI cannot be realized -- this is not an
implementation choice, because the protocol itself is MPC.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from fusion.candidate_selection import ExecutionPlan, build_execution_plan
from fusion.database_layout import BlockLayout

SLOT_CAPACITY = 4096


class FusionBlocked(RuntimeError):
    """Integration blocked under the given constraints; must carry an auditable reason."""


@dataclass
class AdaptedBatch:
    mode: str                      # "A_baseline" | "B_public_index" | "C_fixed_shape"
    blocks: int                    # Actual number of blocks executed per batch under fixed shape
    processed_positions: int
    tiles: int
    ct_pt_mul: int
    ct_ct_mul: int
    leaks_candidate_index: bool
    note: str


def _tiles(positions: int, batch_size: int) -> int:
    return math.ceil(positions / (SLOT_CAPACITY // batch_size)) if positions else 0


def adapt(
    envelope: CandidateEnvelope,  # noqa: F821  (avoid circular import at runtime)
    *,
    layout: BlockLayout,
    max_size: int,
    clusters: int,
    dim: int,
    batch_size: int,
) -> AdaptedBatch:
    if envelope.trust == "plaintext_index":
        plan: ExecutionPlan = build_execution_plan(
            survivors=envelope.per_query, layout=layout, max_size=max_size,
            leakage_mode="public_index",
        )
        tiles = _tiles(plan.processed_positions, batch_size) * max(1, math.ceil(layout.block_size / (SLOT_CAPACITY // batch_size)))
        return AdaptedBatch(
            mode="B_public_index",
            blocks=plan.blocks_executed,
            processed_positions=plan.processed_positions,
            tiles=tiles,
            ct_pt_mul=tiles * dim,
            ct_ct_mul=0,
            leaks_candidate_index=True,
            note="Block indices are visible to B; speedup trades off privacy and is not a privacy-preserving protocol",
        )

    if envelope.trust == "fixed_shape":
        positions = max_size
        tiles = math.ceil(positions / (SLOT_CAPACITY // batch_size))
        return AdaptedBatch(
            mode="C_fixed_shape",
            blocks=math.ceil(max_size / layout.block_size),
            processed_positions=positions,
            tiles=tiles,
            ct_pt_mul=tiles * clusters * dim,
            ct_ct_mul=tiles * dim,
            leaks_candidate_index=False,
            note="Preserves cluster hiding; computation matches baseline, so candidate reduction does not save compute",
        )

    if envelope.trust == "secret_share":
        raise FusionBlocked(
            "secret_share cannot be adapted to CKKS: shares are neither ciphertexts nor plaintexts; "
            "reconstruction leaks to one party, while re-encryption requires MPC (disallowed) or extra "
            "multiplicative depth (the current chain has only 2 levels, already exhausted by the kernel). "
            "Moreover, Approx-PSI depends on emp-ot and volePSI, which cannot be realized when OT is disallowed."
        )

    raise ValueError(f"unknown trust level: {envelope.trust}")
