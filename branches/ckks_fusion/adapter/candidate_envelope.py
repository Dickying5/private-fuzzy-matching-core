"""The **sole handoff object** between candidate discovery and CKKS exact matching.

Design principle: where candidates come from and at what trust level they arrive
must be explicitly recorded on the envelope rather than left to caller convention.
The adapter layer accepts only these three trust levels:

    plaintext_index   Candidate DB indices are available in plaintext (functional verification / performance upper bound)
    fixed_shape       Candidates are hidden; must perform a full fixed-shape scan (achievable under privacy constraints)
    secret_share      Candidates exist as secret shares (actual output format of Approx-PSI)

The third level is the target of this study, but **cannot be realized under the
no-MPC/OT constraint**; see `FusionBlocked` rationale in `adapt_to_ckks.py`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class CandidateEnvelope:
    source: str                       # "binarization_filter" | "approx_psi"
    trust: str                        # plaintext_index | fixed_shape | secret_share
    per_query: list[np.ndarray] = field(default_factory=list)   # DB indices (per query)
    share_bits: int | None = None     # Bit width per candidate flag in secret_share mode
    note: str = ""

    def total_candidates(self) -> int:
        return int(sum(c.size for c in self.per_query))
