"""Diagnostic: does the cost cfg actually change candidate walk-forward results?

Compares AMZN lookback=5 walk-forward median log return and realized commission
across the three cost levels, using the SAME signal and windows as the check.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import research.backtest as bt

TRAIN, TEST, WARM, OVERLAP = 252, 84, 60, 60

CFGS = {
    "zero": bt.BacktestConfig(),
    "realistic": bt.BacktestConfig(commission_per_trade=2.0, commission_per_share=0.003,
                                    slippage_cents=2.0, slippage_proportional=0.0005),
    "conservative": bt.BacktestConfig(commission_per_trade=4.0, commission_per_share=0.006,
                                       slippage_cents=4.0, slippage_proportional=0.001),
}

for ticker in ["AMZN", "JPM"]:
    bars, _ = bt.load_ticker(ticker)
    closes = bars.closes_array()
    sig = bt.momentum_signals(closes, lookback=5)
    # turnover: how many bars have a nonzero delta in a full run (zero cost)
    print(f"=== {ticker} (lookback 5) ===")
    for label, cfg in CFGS.items():
        res = bt.walk_forward(list(bars), sig, train_window=TRAIN, test_window=TEST,
                              warmup=WARM, overlap_window=OVERLAP, cfg=cfg)
        fold_rets = np.array([f.metrics["total_return"] for f in res.folds], dtype=np.float64)
        med = float(np.median(np.log1p(np.clip(fold_rets, -1.0 + 1e-12, None))))
        # realized commission + slippage via a single full run
        full = bt.run_bars(list(bars), sig, cfg)
        comm = sum(f.commission for f in full.trades)
        n_trades = len(full.trades)
        # count bars with position change
        deltas = [abs(full.positions[i] - (full.positions[i-1] if i > 0 else 0.0)) for i in range(len(full.positions))]
        n_rebal = sum(1 for d in deltas if d > 1e-12)
        print(f"  {label:12s}: median_log_ret={med:+.4f}  n_folds={len(res.folds)}  "
              f"full_run_commission=${comm:,.0f}  n_fills={n_trades}  n_rebal_bars={n_rebal}")
    print()