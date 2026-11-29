import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from research.data.preflight import sha256_file

p = Path("state/check_artifacts/momentum_cost_sensitivity_results.json")
a = json.load(open(p))
print("artifact_sha256", sha256_file(p))
print("prediction_supported", a["prediction_supported"])
print("cells_lost_real", a["cells_lost_at_realistic"], "cells_lost_cons", a["cells_lost_at_conservative"])
print("asset_class_counts", a["universe"]["asset_class_counts"])
print("n_prior_cost_robust", a["n_prior_cost_robust"], "/", len(a["prior_robust_assets"]))
print("post_hoc", {k: a["post_hoc_diagnostic"][k] for k in ("cells_materially_eroded", "max_abs_candidate_delta", "cost_erosion_tol")})
# per-asset table
for t in a["universe"]["ticker_order"]:
    pa = a["universe"]["per_asset"][t]
    print(t, pa["asset_class"], "cr_lb", pa["cost_robust_lookbacks"], "zero_lb", pa["zero_edge_lookbacks"])
# MSFT lb5 detail
print("MSFT lb5", a["universe"]["per_asset"]["MSFT"]["lookbacks"]["5"])
# NVDA detail
print("NVDA lb3", a["universe"]["per_asset"]["NVDA"]["lookbacks"]["3"]["candidate_delta_conservative_vs_zero"])