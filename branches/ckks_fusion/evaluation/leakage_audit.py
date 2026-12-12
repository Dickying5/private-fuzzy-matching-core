"""Leakage audit table: annotates per item "who can see it / under what condition / evidence level".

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
    # --- Key-holder (Party A) view. Earlier rows only covered B's view; A holds the
    # secret key, so everything B returns is plaintext to A.
    Row("Round-1 centroid scores", "Visible to A: all k scores, unmasked", "Not audited", "Not audited",
        "Not audited",
        "measured: branches/leakage_feasibility (multi-attribute membership AUC ~0.99 after >=3000 ordinary queries)"),
    Row("B scaler mean/scale", "Not sent (folded into B's centroids)", "Not audited", "Not audited",
        "Not audited",
        "code_audit: preprocessing/normalizer.py::fold_standardization; previously sent to A"),
    Row("Round-2 masked scores", "Visible to A: r*(cos-tau), r in [1,10], per column", "Not audited",
        "Not audited", "Not audited",
        "code_audit: magnitude within 10x and column position of each hit are visible to A"),
    # --- B's view of A's output.
    Row("Early-stop position", "Hidden: B runs probes x max_size columns", "Not audited", "Not audited",
        "Not audited",
        "code_audit: orchestrator.drain_party_b_stream / run_multi_attribute_protocol; previously B stopped with A"),
]


def audit() -> list[Row]:
    return ROWS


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
