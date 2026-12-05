import sys

sys.path.insert(0, "/home/runner/work/X/X")
import numpy as np
import research.backtest as bt

print("numpy", np.__version__)
bars, dates = bt.load_ticker("AAPL")
print("AAPL bars", bars.n_bars, "first", bars.closes_array()[:2])
print("momentum_signals", len(bt.momentum_signals(bars.closes_array(), lookback=5)))