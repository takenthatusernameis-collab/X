"""Scratch: summarize candidate median shift across cost levels per asset,
to confirm the cost axis is non-inert and quantify the drag."""
import json
from pathlib import Path

art = json.load(open("state/check_artifacts/momentum_cost_sensitivity_results.json"))
order = art["universe"]["ticker_order"]
costs = art["cost_order"]
print(f"{'ticker':6s} {'C0_l5':>8s} {'C1_l5':>8s} {'C2_l5':>8s}  {'drag(C2-C0)':>11s}  rob(C0/C1/C2)")
for t in order:
    pa = art["per_asset"][t]
    m = {c: pa[c]["lookback_medians"]["5"] for c in costs}
    # use first segment median as representative
    c0 = m["C0_zero_cost"][0]
    c1 = m["C1_realistic"][0]
    c2 = m["C2_conservative"][0]
    rob = "/".join(pa[c]["robustness_verdict"].replace("COST_", "") for c in costs)
    print(f"{t:6s} {c0:8.3f} {c1:8.3f} {c2:8.3f}  {c2-c0:+11.3f}  {rob}")

# universe-level counts
print()
for c in costs:
    print(c, art["universe"]["robustness_counts"][c])