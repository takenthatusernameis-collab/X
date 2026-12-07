"""Scratch: compare momentum signals across lookbacks and a single fold's
total_return to see whether lookback changes anything."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import research.backtest as bt

bars, dates = bt.load_ticker("META")
closes = bars.closes_array()

sigs = {}
for lb in (3, 5, 10):
    sig = bt.momentum_signals(closes, lookback=lb)
    sigs[lb] = sig
    w = np.array([s.weight for s in sig])
    print(f"lb={lb}: n={len(sig)} nonzero={int(np.sum(w != 0))} "
          f"first_nonzero_idx={int(np.argmax(w != 0))} sum={w.sum():.1f}")

# Are the signal weight arrays identical?
for a, b in ((3, 5), (5, 10), (3, 10)):
    wa = np.array([s.weight for s in sigs[a]])
    wb = np.array([s.weight for s in sigs[b]])
    diff = int(np.sum(wa != wb))
    print(f"signals lb={a} vs lb={b}: differing bars={diff}")

# Single full-sample run total_return per lookback.
for lb in (3, 5, 10):
    res = bt.run_bars(list(bars), sigs[lb], bt.BacktestConfig(initial_capital=1e6))
    tr = (res.equity_curve[-1] - 1e6) / 1e6
    print(f"lb={lb}: full-sample total_return={tr:+.4f} n_trades={len(res.trades)}")