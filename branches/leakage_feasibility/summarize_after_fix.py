#!/usr/bin/env python
"""Aggregate after_fix/results_seed*.json into after_fix/results_summary.md (mean ± std over seeds)."""
import glob
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
runs = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(HERE / "after_fix" / "results_seed*.json")))]
before = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(HERE / "results_seed*.json")))]


def ms(vals):
    return f"{np.mean(vals):.3f} ± {np.std(vals):.3f}"


def pick(r, setting, src, key):
    s = r["settings"][setting]
    return (s["active"] if src == "active" else s["passive"][src])[key]


lines = [f"# Round-1 leakage after the engineering fixes: {len(runs)} seeds (mean ± std)", "",
         "Build: B's scaler folded into its centroids (A gets an identity transform); B's Round-2 schedule fixed.",
         "Attackers: `naive` uses no prior; `prior` substitutes population bucket statistics from A's own",
         "traffic for B's scaler (see run_after_fix.py). Same populations and seeds as the pre-fix runs.", ""]
for setting, keys in (("name_only", ["name_shadow_calibrated"]),
                      ("multi", ["name_shadow_calibrated", "naive_tuple_routed", "prior_tuple_routed",
                                 "prior_dob_phone_scan_all_clusters"])):
    s0 = runs[0]["settings"][setting]
    sc = [r["settings"][setting]["tenseal_spotcheck"] for r in runs]
    lines += [f"## {setting}: n_B={s0['n_B']}, k={s0['k']}, dim={s0['cluster_dim']}", "",
              f"- TenSEAL Round 1 on the fixed build vs plaintext model (10 queries/seed): "
              f"max |err| {max(x['max_abs_err'] for x in sc):.1e}, mean rms {np.mean([x['rms_err'] for x in sc]):.1e}", ""]
    lines += ["| queries | " + " | ".join(f"{k} AUC | {k} TPR@1%FPR" for k in keys) + " |",
              "|" + "---|" * (1 + 2 * len(keys))]
    for b in list(s0["passive"].keys()) + ["active"]:
        row = [b]
        for k in keys:
            vals = [pick(r, setting, b, k) for r in runs]
            row += [ms([v["auc"] for v in vals]), ms([v["tpr@1%fpr"] for v in vals])]
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")

lines += ["## Before vs after (pre-fix numbers from results_seed*.json)", "",
          "| multi-attribute metric | before fix | after fix, naive | after fix, prior |", "|---|---|---|---|",
          f"| 0 queries (scaler only), tuple AUC | {ms([r['settings']['multi']['scaler_only_tuple']['auc'] for r in before])} | 0.5 (nothing sent) | 0.5 (nothing sent) |"]
for src in ("2000", "4000", "16000", "active"):
    lab = "active" if src == "active" else f"passive {src}"
    for metric in ("auc", "tpr@1%fpr", "tpr@0.1%fpr"):
        b = ms([pick(r, "multi", src, "tuple_routed")[metric] for r in before])
        n = ms([pick(r, "multi", src, "naive_tuple_routed")[metric] for r in runs])
        p = ms([pick(r, "multi", src, "prior_tuple_routed")[metric] for r in runs])
        lines.append(f"| {lab}, tuple routed {metric} | {b} | {n} | {p} |")
for src in ("4000", "active"):
    lab = "active" if src == "active" else f"passive {src}"
    for metric in ("tpr@natural_thr", "fpr@natural_thr"):
        b = ms([pick(r, "multi", src, "tuple_routed")[metric] for r in before])
        p = ms([pick(r, "multi", src, "prior_tuple_routed")[metric] for r in runs])
        lines.append(f"| {lab}, tuple routed {metric} | {b} | n/a | {p} |")
lines.append(f"| name only, active, name AUC | {ms([pick(r, 'name_only', 'active', 'name_shadow_calibrated')['auc'] for r in before])} "
             f"| {ms([pick(r, 'name_only', 'active', 'name_shadow_calibrated')['auc'] for r in runs])} | same |")
(HERE / "after_fix" / "results_summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
