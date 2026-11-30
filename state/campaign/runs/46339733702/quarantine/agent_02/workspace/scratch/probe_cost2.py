import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import research.backtest as bt

bars, dates = bt.load_ticker("AMZN")
closes = bars.closes_array()
sig = bt.momentum_signals(closes, lookback=5)

for mult in (0.0, 1.0):
    cfg = bt.BacktestConfig(
        initial_capital=1e6,
        commission_per_trade=2.0 * mult,
        commission_per_share=0.003 * mult,
        slippage_cents=2.0 * mult,
        slippage_proportional=0.0005 * mult,
    )
    res = bt.run_bars(list(bars), sig, cfg)
    eq = res.equity_curve
    comm = sum(f.commission for f in res.trades)
    print(f"mult={mult}: eq0={eq[0]:.1f} eq_mid={eq[len(eq)//2]:.1f} "
          f"eq_end={eq[-1]:.1f} total_commission={comm:.1f} "
          f"n_fills={len(res.trades)}")
    print("   price at mid:", closes[len(eq)//2], "shares held mid:", res.positions[len(eq)//2])
    print("   max equity:", eq.max(), "min equity:", eq.min())