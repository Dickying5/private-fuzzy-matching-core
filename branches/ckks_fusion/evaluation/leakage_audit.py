"""Leakage audit tables: per item "who can see it / under what condition / evidence level".

Two tables:
    ROWS          -- what the database holder (B) can see, per Round-2 layout.
    QUERIER_ROWS  -- what the querier (A) can learn, legacy main path vs the
                     hardened path (core_ckks/multi_attribute/hardened.py) and
                     the weighted PSI track. A dishonest A is the main risk in
                     AML screening, so this table matters as much as ROWS.

Only three evidence levels are allowed and must not be mixed:
    code_audit   -- behavior confirmed by reading the code
    measured     -- observed from actual execution
    design       -- design assumption, not yet implemented or verified
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

VISIBLE = "Visible to B"
HIDDEN = "Hidden from B"


@dataclass
class Row:
    item: str
    baseline: str
    public_index: str
    fixed_shape: str
    psi_fusion: str
    evidence: str


ROWS = [
    Row("Query identity/features", HIDDEN, HIDDEN, HIDDEN, HIDDEN, "code_audit: encrypted on side A before sending"),
    Row("Cluster ID", HIDDEN, "Indirectly visible (inferred from block set)", HIDDEN, HIDDEN,
        "code_audit: baseline uses encrypted one-hot selector; public block indices expose the cluster"),
    Row("Candidate record indices", HIDDEN, VISIBLE, HIDDEN, "Shares only; neither party sees plaintext",
        "code_audit: baseline returns only masked scores"),
    Row("Block IDs", "N/A", VISIBLE, HIDDEN, "Hidden by design; unimplemented",
        "measured: public_index mode in fusion/run_fusion_plan.py"),
    Row("Candidate count", "No leakage (fixed shape)", VISIBLE, HIDDEN, "Hidden by design",
        "design: fixed_count pads only the upper bound; indistinguishability unverified"),
    Row("Actual access count", "Always max_size columns", VISIBLE, "Always max_size columns", "Unimplemented",
        "code_audit: baseline fixed at 25 tiles"),
    Row("DB record identity", HIDDEN, "Visible (records inside blocks)", HIDDEN, HIDDEN,
        "code_audit: blocks are publicly partitioned; indices identify record sets"),
    Row("Intermediate ciphertexts", "B sees only ciphertexts; A holds secret key", "Same as baseline", "Same as baseline", "Requires re-encryption; unimplemented",
        "code_audit: public context contains no secret key"),
    Row("Decrypted result", "A receives per-candidate masked scores", "Same as baseline", "Same as baseline", "Designed to output keep bits only; unimplemented",
        "code_audit: check_tiled_score_batch decrypts all tiles"),
    Row("Final output", "catch: bool (API layer)", "catch: bool", "catch: bool", "Unimplemented",
        "code_audit: MatchResult in protocol/types.py"),
]


@dataclass
class QuerierRow:
    item: str
    legacy: str
    hardened: str
    weighted_psi: str
    evidence: str


QUERIER_ROWS = [
    QuerierRow("Raw centroid similarities (Round 1)",
               "Learned exactly: A decrypts <q, c> per centroid; basis-vector probes recover every centroid",
               "Not learned: per-query permutation + positive affine map; A sees a*<q,c_perm[j]>+b",
               "N/A (no clustering round)",
               "measured: tests/test_hardened_ckks.py::test_legacy_round1_leaks_centroid_coordinates / "
               "test_hardened_round1_reveals_only_order"),
    QuerierRow("Centroid ranking for its own query",
               "Learned (needed to pick top-p)",
               "Learned, plus affine-invariant shape of the score multiset (gap ratios)",
               "N/A",
               "code_audit: hardened_compare_to_centroids; residual, see docs/QUERIER_HARDENING.md"),
    QuerierRow("Cluster IDs of probed clusters",
               "Learned (A builds plaintext one-hot over cluster IDs)",
               "Not learned: positions are unlinkable across queries",
               "N/A",
               "code_audit: hardened_choose_positions"),
    QuerierRow("Effect of an inflated query norm",
               "Lowers the effective threshold; binary search on the scale factor reads record coordinates",
               "Output turns to random-sign noise unless ||q'||=1 (slack coordinate cannot hide ||q||>1)",
               "Unchecked: Bob's norm/range check is local only; admission gate ANDs self-declared bits",
               "measured: test_norm_amplification; code_audit: weighted_psi_protocol.cpp decode()/admission"),
    QuerierRow("Effect of a non-one-hot selector",
               "Scales or mixes candidates (e.g. 2*e_c doubles every score)",
               "Output turns to noise unless every entry is 0/1 and entries sum to 1",
               "N/A (routing is inside the circuit)",
               "measured: test_selector_amplification, test_batched_round2_rejects_amplified_lane"),
    QuerierRow("Per-candidate Round 2 values",
               "mask*(score-tau), mask in [1,10]: sign plus masked magnitude",
               "Same for honest queries (unchanged known limitation)",
               "Only final membership bits (+ global gray abort bit)",
               "code_audit: column_wise_multi_probe_matching / hardened_column_matching"),
    QuerierRow("Number of oracle queries",
               "Unlimited, unlogged",
               "Per-principal window and lifetime budget, probe cap, single-use Round1->Round2 ticket, "
               "hash-chained audit log",
               "Budget/audit available via weighted_psi_py/budget_gate.py; launcher must call it",
               "measured: tests/test_query_guard.py, tests/test_budget_gate.py"),
    QuerierRow("Adaptive valid-looking queries (hill climbing on hit bits)",
               "Possible",
               "Still possible within the budget; needs ZK proof of well-formed encoding to close",
               "Still possible within the budget",
               "design: out of scope, see docs/QUERIER_HARDENING.md"),
]


def audit() -> list[Row]:
    return ROWS


def querier_audit() -> list[QuerierRow]:
    return QUERIER_ROWS


def write_querier_csv(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Item (what A learns)", "Legacy main path", "Hardened CKKS path",
                         "Weighted PSI track", "Evidence Level"])
        for row in QUERIER_ROWS:
            writer.writerow([row.item, row.legacy, row.hardened, row.weighted_psi, row.evidence])


def render_querier() -> str:
    lines = []
    for row in QUERIER_ROWS:
        lines.append(f"* {row.item}\n    legacy:       {row.legacy}\n    hardened:     {row.hardened}"
                     f"\n    weighted PSI: {row.weighted_psi}\n    evidence:     {row.evidence}")
    return "\n".join(lines)


def write_csv(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Item", "A Baseline", "B Public Index", "C Fixed Shape", "D PSI Fusion", "Evidence Level"])
        for row in ROWS:
            writer.writerow([row.item, row.baseline, row.public_index,
                             row.fixed_shape, row.psi_fusion, row.evidence])


def render() -> str:
    widths = [12, 22, 26, 22, 26, 34]
    header = ["Item", "A Baseline", "B Public Index", "C Fixed Shape", "D PSI Fusion", "Evidence Level"]
    lines = [" | ".join(text.ljust(widths[i]) for i, text in enumerate(header))]
    lines.append("-" * (sum(widths) + 3 * 5))
    for row in ROWS:
        cells = [row.item, row.baseline, row.public_index, row.fixed_shape, row.psi_fusion, row.evidence]
        lines.append(" | ".join(text.ljust(widths[i]) for i, text in enumerate(cells)))
    return "\n".join(lines)
