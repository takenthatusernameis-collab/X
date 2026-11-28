"""Diagnostic: confirm the cost model actually bites and explain the per-asset
cost-sensitivity pattern (scratch/diagnostic; persists per policy).

For a few assets, run one full-sample walk-forward at zero / realistic /
conservative cost and report: total turnover (sum |delta| / initial_capital),
number of fills, full-sample total_return, and the per-fold median log return
(the quantity the cost-sensitivity check reports). This distinguishes a genuine
low-turnover explanation from a cost-not-applied defect.

Research / simulation only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import research.backtest as bt

TRAIN, TEST, WARM, OVERLAP = 252, 84, 60, 60


def cfg(level):
    if level == "zero":
        return bt.BacktestConfig(initial_capital=1e6, warmup_periods=WARM)
    if level == "realistic":
        return bt.BacktestConfig(initial_capital=1e6, warmup_periods=WARM,
                                 commission_per_trade=2.0, commission_per_share=0.003,
                                 slippage_cents=2.0, slippage_proportional=0.0005)
    return bt.BacktestConfig(initial_capital=1e6, warmup_periods=WARM,
                             commission_per_trade=4.0, commission_per_share=0.006,
                             slippage_cents=4.0, slippage_proportional=0.001)


def measure(ticker, lookback, level):
    bars, _ = bt.load_ticker(ticker)
    closes = bars.closes_array()
    sig = bt.momentum_signals(closes, lookback=lookback)
    res = bt.walk_forward(list(bars), sig, train_window=TRAIN, test_window=TEST,
                          warmup=WARM, overlap_window=OVERLAP, cfg=cfg(level))
    fold_log = np.array([np.log1p(np.clip(f.metrics["total_return"], -1.0 + 1e-12, None))
                         for f in res.folds], dtype=np.float64)
    # turnover from the full-sample run (representative of trading intensity)
    full = bt.run_bars(list(bars), sig, cfg(level))
    turnover = sum(abs(f.shares) for f in full.trades) / 1e6
    return dict(level=level, n_folds=len(fold_log),
                median_log=round(float(np.median(fold_log)), 4),
                mean_log=round(float(np.mean(fold_log)), 4),
                turnover_x=round(turnover, 2), n_fills=len(full.trades),
                full_total_return=round((full.equity_curve[-1] - 1e6) / 1e6, 3))


def main():
    for ticker in ["AAPL", "NVDA", "AMZN"]:
        for lb in [5]:
            print(f"=== {ticker} lookback={lb} ===")
            for level in ["zero", "realistic", "conservative"]:
                m = measure(ticker, lb, level)
                print("  {:12s} folds={:3d} median_log={:+.4f} mean_log={:+.4f} "
                      "turnover={:8.2f}x fills={:5d} full_ret={:+.3f}".format(
                          m["level"], m["n_folds"], m["median_log"], m["mean_log"],
                          m["turnover_x"], m["n_fills"], m["full_total_return"]))
            print()


if __name__ == "__main__":
    main()