"""Aggregate results_seed*.json into a mean ± std table (results_summary.md)."""
import glob, json, statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
runs = [json.loads(Path(p).read_text()) for p in sorted(glob.glob(str(HERE / "results_seed*.json")))]

def ms(vals):
    vals = [v for v in vals if v is not None]
    if not vals: return "n/a"
    m = st.mean(vals); s = st.stdev(vals) if len(vals) > 1 else 0.0
    return f"{m:.3f} ± {s:.3f}"

def get(r, setting, path):
    cur = r["settings"].get(setting)
    for key in path:
        if cur is None or key not in cur: return None
        cur = cur[key]
    return cur

lines = [f"# Round-1 leakage feasibility: {len(runs)} seeds (mean ± std)\n"]
for setting in ("name_only", "multi"):
    r0 = runs[0]["settings"][setting]
    lines.append(f"## {setting}: n_B={r0['n_B']}, k={r0['k']}, dim={r0['cluster_dim']}, cluster sizes min/median/max={r0['cluster_size_min_median_max']}\n")
    lines.append(f"- Closeness (Spearman, non-hit queries): {ms([get(r, setting, ['closeness','spearman_r1max_vs_true_best_sim']) for r in runs])}")
    if setting == "multi":
        lines.append(f"- Scaler only (0 queries), tuple AUC: {ms([get(r, setting, ['scaler_only_tuple','auc']) for r in runs])}")
    lines.append("")
    budgets = list(r0["passive"].keys()) + ["active"]
    metrics = [("name_shadow_calibrated", "auc"), ("name_shadow_calibrated", "tpr@1%fpr")]
    if setting == "multi":
        metrics += [("tuple_routed", "auc"), ("tuple_routed", "tpr@1%fpr"), ("tuple_routed", "tpr@0.1%fpr"),
                    ("tuple_routed", "tpr@natural_thr"), ("tuple_routed", "fpr@natural_thr"),
                    ("dob_phone_scan_all_clusters", "auc")]
    header = "| queries | " + " | ".join(f"{a} {b}" for a, b in metrics) + " |"
    lines.append(header)
    lines.append("|" + "---|" * (len(metrics) + 1))
    for b in budgets:
        row = [b]
        for a, m in metrics:
            path = ["active", a, m] if b == "active" else ["passive", b, a, m]
            row.append(ms([get(r, setting, path) for r in runs]))
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
out = "\n".join(lines)
(HERE / "results_summary.md").write_text(out)
print(out)
