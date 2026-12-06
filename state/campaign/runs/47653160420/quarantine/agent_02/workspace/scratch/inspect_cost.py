"""Scratch: compact view of momentum cost-sensitivity medians across cost levels."""
import json
from pathlib import Path

art = json.loads(Path("state/check_artifacts/momentum_cost_sensitivity_results.json").read_text())
labels = art["cost_labels"]
lbs = [str(x) for x in art["lookbacks"]]
order = art["universe"]["ticker_order"]
print("cost_class counts:", art["universe"]["cost_class_counts"])
print()
for t in order:
    p = art["per_asset"][t]
    print(f"{t:6s} {p['cost_class']}")
    for lb in lbs:
        cells = []
        for lab in labels:
            meds = p[lab]["lookback_medians"][lb]
            nulls = p[lab]["lookback_null_medians"][lb]
            verd = p[lab]["verdicts"][lb]
            cells.append(f"{lab}: med={meds} null={nulls} {verd}")
        print(f"   lb{lb}: " + " | ".join(cells))
    print()