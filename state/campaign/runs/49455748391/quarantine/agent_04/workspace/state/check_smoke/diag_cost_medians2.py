"""Diagnostic: Track A median trajectories + classification inputs."""
import json
from pathlib import Path

p = Path.cwd() / "state" / "check_artifacts" / "momentum_cost_sensitivity_results.json"
a = json.load(open(p))
print("Track A class:", a["universe_classification"], "| Track B class:", a["framework_classification"])
print("sign diag A lb5:", {t: a["sign_diagnostics"]["A_documented"][t]["5"] for t in a["ticker_order"]})
print("sign diag B lb5:", {t: a["sign_diagnostics"]["B_framework"][t]["5"] for t in a["ticker_order"]})
for t in a["ticker_order"]:
    for lb in ("3", "5", "10"):
        row = []
        for cl in ("0x", "1x", "2x", "5x"):
            sr = a["tracks"]["A_documented"][cl]["per_asset"][t][lb]
            ec = a["tracks"]["A_documented"][cl]["edge_cost"][t][lb]
            row.append(
                f"{cl}:cand{[round(m,3) for m in sr['medians']]}"
                f"null{[round(m,3) for m in sr['null_medians']]}"
                f"{sr['verdict'][:4]}{'EC' if ec else '--'}"
            )
        print(f"{t} lb{lb} " + " | ".join(row))
