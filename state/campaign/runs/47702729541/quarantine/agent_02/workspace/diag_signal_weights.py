"""Diagnostic: inspect the weight distribution of bt.momentum_signals.

If the signal is a genuine long/short momentum bet it should take both +1 and
-1 weights. If it is degenerate (e.g. always +1) the 'momentum edge' is not a
momentum signal at all. Prints unique weights and counts for several tickers.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import research.backtest as bt

for ticker in ["AAPL", "AMZN", "JPM", "TSLA", "JNJ"]:
    bars, dates = bt.load_ticker(ticker)
    closes = bars.closes_array()
    for lb in (3, 5, 10):
        sig = bt.momentum_signals(closes, lookback=lb)
        w = np.array([s.weight for s in sig])
        vals, counts = np.unique(w, return_counts=True)
        # also the mean log-price the signal thresholds on, for the first bar
        i = lb
        raw = float(np.mean(np.log(closes[i - lb + 1: i + 1])))
        flips = int(np.sum(np.abs(np.diff(w)) > 0))
        print(f"{ticker:5s} lb={lb:2d} weights={dict(zip(vals.tolist(), counts.tolist()))} "
              f"flips={flips} mean_log_price_at_first_bar={raw:+.3f} "
              f"price_range=[{closes.min():.2f},{closes.max():.2f}]")

# Contrast: a correctly specified short-horizon momentum (mean of daily log returns).
print("\n-- correct momentum (mean of daily LOG RETURNS over lookback) --")
for ticker in ["AAPL", "AMZN", "JPM"]:
    bars, dates = bt.load_ticker(ticker)
    closes = bars.closes_array()
    lb = 5
    n = len(closes)
    w = np.zeros(n)
    for i in range(lb, n):
        rets = np.diff(np.log(closes[i - lb: i + 1]))  # lb daily log returns
        w[i] = 1.0 if np.mean(rets) > 0 else -1.0
    vals, counts = np.unique(w, return_counts=True)
    flips = int(np.sum(np.abs(np.diff(w)) > 0))
    print(f"{ticker:5s} lb={lb} weights={dict(zip(vals.tolist(), counts.tolist()))} flips={flips}")