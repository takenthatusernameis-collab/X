import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path.cwd()))
import research.backtest as bt

bars, dates = bt.load_ticker("AMZN")
closes = bars.closes_array()
sig = bt.momentum_signals(closes, lookback=5)

# Single full-sample run at different costs; inspect total return and n_trades.
for mult in (0.0, 1.0, 4.0):
    cfg = bt.BacktestConfig(
        commission_per_trade=2.0 * mult,
        commission_per_share=0.003 * mult,
        slippage_cents=2.0 * mult,
        slippage_proportional=0.0005 * mult,
    )
    res = bt.run_bars(list(bars), sig, cfg)
    tr = (res.equity_curve[-1] - 1e6) / 1e6
    print(f"mult={mult}: total_return={tr:+.4f} n_trades={len(res.trades)}")

# Per-fold detail for one fold at 0x vs 4x
cfg0 = bt.BacktestConfig(warmup_periods=60)
cfg4 = bt.BacktestConfig(commission_per_trade=8.0, commission_per_share=0.012,
                         slippage_cents=8.0, slippage_proportional=0.002, warmup_periods=60)
r0 = bt.walk_forward(list(bars), sig, 252, 84, 60, 60, cfg0)
r4 = bt.walk_forward(list(bars), sig, 252, 84, 60, 60, cfg4)
print("fold0 0x:", round(r0.folds[0].metrics["total_return"], 6),
      "trades", r0.folds[0].metrics.get("n_trades"))
print("fold0 4x:", round(r4.folds[0].metrics["total_return"], 6),
      "trades", r4.folds[0].metrics.get("n_trades"))
print("median 0x:", round(float(np.median([f.metrics["total_return"] for f in r0.folds])), 6))
print("median 4x:", round(float(np.median([f.metrics["total_return"] for f in r4.folds])), 6))