import json
from pathlib import Path
art = json.loads(Path("state/check_artifacts/momentum_cost_sensitivity_results.json").read_text())
for v in ("repaired", "aspublished"):
    for lb in ("3", "5", "10"):
        print(f"== {v} lb={lb} ==")
        for t in art["ticker_order"]:
            cells = art["results"][v][lb][t]
            z, r, s5 = cells["zero"], cells["realistic"], cells["stress5x"]
            print(f" {t:5s} cls={art['classifications'][v][lb][t]:18s} "
                  f"zero med={z['medians']} null={z['null_medians']} v={z['verdict']} | "
                  f"real med={r['medians']} v={r['verdict']} | stress5x med={s5['medians']} v={s5['verdict']}")
