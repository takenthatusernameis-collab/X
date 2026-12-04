"""Diagnostic: confirm the cost model is actually applied to the candidate
momentum walk-forward (not just the coin-flip null).

Runs AMZN + NVDA lookback-5 momentum through walk_forward under zero vs
realistic cost configs and reports per-fold OOS total returns and trade counts.
Research/simulation only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import research.backtest as bt

TRAIN, TEST, WARM, OVERLAP = 252, 84, 60, 60

CFGS = {
    "zero": bt.BacktestConfig(initial_capital=1e6, target_exposure=1.0),
    "realistic": bt.BacktestConfig(
        initial_capital=1e6, target_exposure=1.0,
        commission_per_trade=2.0, commission_per_share=0.003,
        slippage_cents=2.0, slippage_proportional=0.0005),
    "stress2x": bt.BacktestConfig(
        initial_capital=1e6, target_exposure=1.0,
        commission_per_trade=4.0, commission_per_share=0.006,
        slippage_cents=4.0, slippage_proportional=0.0010),
}

for ticker in ("AMZN", "NVDA"):
    bars, dates = bt.load_ticker(ticker)
    closes = bars.closes_array()
    sig = bt.momentum_signals(closes, lookback=5)
    # count sign flips in the signal (turnover proxy)
    w = np.array([s.weight for s in sig])
    flips = int(np.sum(np.abs(np.diff(w)) > 0))
    print(f"\n=== {ticker}: bars={len(bars)} close[0]={closes[0]:.2f} "
          f"close[-1]={closes[-1]:.2f} signal_flips={flips} "
          f"frac_nonzero={np.mean(w != 0):.3f} ===")
    for name, cfg in CFGS.items():
        res = bt.walk_forward(list(bars), sig, train_window=TRAIN, test_window=TEST,
                              warmup=WARM, overlap_window=OVERLAP, cfg=cfg)
        fold_rets = [f.metrics["total_return"] for f in res.folds]
        fold_trades = [f.metrics["n_trades"] for f in res.folds]
        log_rets = np.log1p(np.clip(fold_rets, -1.0 + 1e-12, None))
        print(f"  {name:10s}: n_folds={res.aggregate_metrics['n_folds']} "
              f"median_log={np.median(log_rets):+.5f} "
              f"mean_log={np.mean(log_rets):+.5f} "
              f"total_trades={sum(fold_trades)} "
              f"mean_trades/fold={np.mean(fold_trades):.1f}")
        print(f"    first 5 fold total_returns: "
              f"{[round(x, 4) for x in fold_rets[:5]]}")
        print(f"    first 5 fold n_trades:      {fold_trades[:5]}")
print("\nNOTE: research/simulation only.")