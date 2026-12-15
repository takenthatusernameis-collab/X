"""Diagnostic: print per-asset/lookback median trajectories across cost grid."""
import json
from pathlib import Path

p = Path.cwd() / "state" / "check_artifacts" / "momentum_cost_sensitivity_results.json"
a = json.load(open(p))
print("universe classification:", a["universe_classification"])
print("counts:", {k: v["n_cost_robust_assets"] for k, v in a["per_cost_counts"].items()})
print("turnover (lb5):", {t: a["turnover_fraction"][t]["5"] for t in a["ticker_order"]})
for t in a["ticker_order"]:
    for lb in ("3", "5", "10"):
        row = []
        for cl in ("0x", "1x", "2x", "5x"):
            sr = a["per_cost"][cl]["per_asset"][t][lb]
            ec = a["per_cost"][cl]["edge_cost"][t][lb]
            row.append(
                f"{cl}:cand{[round(m,3) for m in sr['medians']]}"
                f"null{[round(m,3) for m in sr['null_medians']]}"
                f"{sr['verdict'][:4]}{'EC' if ec else '--'}"
            )
        print(f"{t} lb{lb} " + " | ".join(row))
