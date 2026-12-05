"""Focused debug of hold_effective_signals reindexing."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import research.backtest as bt
from research.checks.momentum_hold_period_sensitivity import (
    hold_effective_signals, LOOKBACK,
)

bars, dates = bt.load_ticker("AMZN")
closes = bars.closes_array()
sig = bt.momentum_signals(closes, lookback=LOOKBACK)
w = [s.weight for s in sig]
print("LOOKBACK =", LOOKBACK)
print("first 12 base weights:", w[:12])
# show where base weight changes
changes = [i for i in range(1, 40) if w[i] != w[i - 1]]
print("base change indices (1..39):", changes)

for hold in (2, 3, 5):
    eff = hold_effective_signals(sig, hold)
    we = [s.weight for s in eff]
    print(f"hold={hold} first 12 eff weights:", we[:12])
    # manual expected for i in 5..11
    exp = []
    for i in range(12):
        if i < LOOKBACK:
            exp.append(0.0)
        else:
            idx = i - (i - LOOKBACK) % hold
            exp.append(w[idx])
    print(f"hold={hold} expected first 12:      ", exp)