"""Diagnostic: is repo momentum_signals always-long on real prices?"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
import research.backtest as bt

for ticker in ("AAPL", "NVDA", "JNJ"):
    bars, _ = bt.load_ticker(ticker)
    closes = bars.closes_array()
    sig = bt.momentum_signals(closes, lookback=5)
    w = np.array([s.weight for s in sig])
    active = w[5:]
    flip = float(np.mean(np.abs(np.diff(w))) / 2.0)
    # framework formula at bar 1000
    i = 1000
    framework_ret = float(np.mean(np.log(closes[i - 5 + 1 : i + 1])))
    true_ret = float(np.mean(np.diff(np.log(closes[i - 5 : i + 1]))))
    print(f"{ticker}: price_range=({closes.min():.2f},{closes.max():.2f}) "
          f"w_long={np.mean(active > 0):.4f} w_short={np.mean(active < 0):.4f} "
          f"flip_rate~{flip:.4f} framework_ret@{i}={framework_ret:+.4f} "
          f"true_ret@{i}={true_ret:+.6f}")
