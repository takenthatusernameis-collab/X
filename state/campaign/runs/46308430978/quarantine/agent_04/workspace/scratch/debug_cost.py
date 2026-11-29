import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import research.backtest as bt
from research.checks.momentum_cost_sensitivity import segment_result, cost_config, LOOKBACKS

bars, dates = bt.load_ticker("AAPL")
for level in ("zero", "realistic"):
    cfg = cost_config(level)
    for lb in LOOKBACKS:
        r = segment_result("AAPL", bars, lb, cfg)
        print(level, "lb", lb, "medians", r["medians"], "null", r["null_medians"], "verdict", r["verdict"])