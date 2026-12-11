import sys
sys.path.insert(0, "/home/runner/work/X/X")
import research.backtest as bt
import numpy as np
from research.checks.momentum_hold_period_sensitivity import (
    corrected_momentum_signals, hold_effective_signals)

for ticker in ["AMZN", "JPM", "AAPL"]:
    bars, dates = bt.load_ticker(ticker)
    closes = bars.closes_array()
    sig = corrected_momentum_signals(closes, lookback=5)
    w = np.array([s.weight for s in sig])
    print(ticker, "corrected long frac", float((w > 0).mean()), "short frac", float((w < 0).mean()), "neutral frac", float((w == 0).mean()))
    for hold in (1, 2, 3, 5):
        eff = hold_effective_signals(sig, hold)
        ew = np.array([s.weight for s in eff])
        turns = int(np.sum(ew[1:] != ew[:-1]))
        print("  hold", hold, "turnover", turns, "long frac", float((ew > 0).mean()), "short frac", float((ew < 0).mean()))
    # short-segment sanity: hold transform on a slice
    seg = sig[1000:2000]
    seg2 = corrected_momentum_signals(closes[1000:2000], lookback=5)
    sw = np.array([s.weight for s in seg]); sw2 = np.array([s.weight for s in seg2])
    print("  slice agreement (global-sliced vs locally-recomputed, bars>=5):", float((sw[5:] == sw2[5:]).mean()))
    eff5 = hold_effective_signals(seg2, 5)
    print("  slice hold=5 turnover", int(np.sum(np.array([s.weight for s in eff5])[1:] != np.array([s.weight for s in eff5])[:-1])))
