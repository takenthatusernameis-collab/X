import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import research.backtest as bt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research.checks.verify_momentum_cost_sensitivity import fresh_cell

art = json.load(open("state/check_artifacts/momentum_cost_sensitivity_results.json"))
bars, _ = bt.load_ticker("AMZN")
for mult in (0.0, 1.0, 4.0):
    fresh = fresh_cell(bars, 5, mult)
    stored = art["per_asset"]["AMZN"]["cells"]["5"][f"{mult:.1f}"]
    print(mult, "fresh", [round(x, 3) for x in fresh["medians"]])
    print(mult, "stor ", stored["medians"])
    print(mult, "verdict", fresh["verdict"], stored["verdict"])
    print(mult, "null fresh", [round(x, 3) for x in fresh["null_medians"]])
    print(mult, "null stor ", stored["null_medians"])