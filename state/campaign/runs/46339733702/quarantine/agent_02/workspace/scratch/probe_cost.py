import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import research.backtest as bt

bars, dates = bt.load_ticker("AMZN")
closes = bars.closes_array()
sig = bt.momentum_signals(closes, lookback=5)

for mult in (0.0, 1.0, 2.0):
    cfg = bt.BacktestConfig(
        initial_capital=1e6,
        commission_per_trade=2.0 * mult,
        commission_per_share=0.003 * mult,
        slippage_cents=2.0 * mult,
        slippage_proportional=0.0005 * mult,
    )
    res = bt.run_bars(list(bars), sig, cfg)
    eq = res.equity_curve
    print(f"mult={mult}: total_return={eq[-1] / 1e6 - 1:+.4f} "
          f"n_fills={len(res.trades)} "
          f"first_fills={[round(f.commission, 2) for f in res.trades[:3]]} "
          f"mean_abs_delta={np.mean([abs(f.shares) for f in res.trades]):.1f}")

res0 = bt.run_bars(list(bars), sig, bt.BacktestConfig(initial_capital=1e6))
print("zero-cost fill prices equal closes:",
      all(abs(f.price - c) < 1e-9 for f, c in zip(res0.trades, closes[:len(res0.trades)])))
print("n_bars", len(bars), "n_fills", len(res0.trades))