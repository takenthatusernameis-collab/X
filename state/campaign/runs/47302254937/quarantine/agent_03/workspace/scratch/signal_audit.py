"""Diagnostic: audit the existing ``momentum_signals`` specification.

The existing ``research.backtest.momentum_signals`` computes
``ret = mean(log(closes[i-lookback+1:i+1]))`` -- the mean of LOG PRICES, not the
lookback log RETURN. For any asset whose geometric-mean price stays above $1,
that quantity is > 0 on essentially every bar, so the "momentum" signal is a
near-constant long-only (buy-and-hold) position rather than a short-horizon
momentum bet.

This script quantifies, per ticker, (a) the existing signal's sign-flip count
(turnover proxy), (b) the fraction of bars where the existing quantity is > 0,
and (c) the flip count of a correctly specified momentum signal (sign of the
lookback log return). It does NOT modify any research check or signal rule; it
is diagnostic evidence for a signal-correctness qualification.

Research/simulation only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import research.backtest as bt

LOOKBACK = 5
UNIVERSE = ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "JPM", "JNJ", "XOM"]


def correct_momentum_signals(closes, lookback):
    """Sign of the lookback log RETURN (the documented intent)."""
    n = len(closes)
    out = [bt.Signal(date=i + 1, weight=0.0) for i in range(n)]
    for i in range(lookback, n):
        r = float(np.log(closes[i]) - np.log(closes[i - lookback]))
        out[i] = bt.Signal(date=i + 1, weight=1.0 if r > 0 else -1.0)
    return out


def flips(weights):
    w = np.asarray(weights, dtype=np.float64)
    return int(np.sum(np.abs(np.diff(w)) > 0))


print(f"lookback={LOOKBACK}")
print("ticker  existing_flips  frac_meanlogprice>0  correct_flips  existing_frac_nonzero")
for t in UNIVERSE:
    bars, _ = bt.load_ticker(t)
    closes = bars.closes_array()
    n = len(closes)
    existing = bt.momentum_signals(closes, lookback=LOOKBACK)
    correct = correct_momentum_signals(closes, LOOKBACK)
    w_ex = np.array([s.weight for s in existing], dtype=np.float64)
    # fraction of bars where the existing mean-log-price quantity is > 0
    pos = 0
    tot = 0
    for i in range(LOOKBACK, n):
        m = float(np.mean(np.log(closes[i - LOOKBACK + 1 : i + 1])))
        pos += 1 if m > 0 else 0
        tot += 1
    print(f"{t:6s}  {flips(w_ex):14d}  {pos / tot:20.3f}  "
          f"{flips([s.weight for s in correct]):13d}  {np.mean(w_ex != 0):.3f}")
print("\nNOTE: research/simulation only. Diagnostic; no signal rule was changed.")