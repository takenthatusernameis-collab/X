"""Diagnostic: NVDA lookback-5 coin-flip null across cost levels.

Prints the noise-benchmark baseline median and the fold-return distribution to
understand why the null median shifts under costs.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import research.backtest as bt
from research.backtest.perturbation import noise_benchmark, random_signals

TRAIN, TEST = 252, 84
CFGS = {
    "zero": bt.BacktestConfig(),
    "realistic": bt.BacktestConfig(commission_per_trade=2.0, commission_per_share=0.003,
                                    slippage_cents=2.0, slippage_proportional=0.0005),
    "conservative": bt.BacktestConfig(commission_per_trade=4.0, commission_per_share=0.006,
                                       slippage_cents=4.0, slippage_proportional=0.001),
}

bars, _ = bt.load_ticker("NVDA")
closes = bars.closes_array()

# Reproduce the segment structure used by the check (4 volatility blocks).
labels = bt.volatility_blocks(closes, n_blocks=4, window=60)
segs = []
cur = labels[0]; start = 0
for i in range(1, len(labels)):
    if labels[i] != cur:
        if i - start >= 400:
            segs.append((cur, start, i))
        cur = labels[i]; start = i
if len(labels) - start >= 400:
    segs.append((cur, start, len(labels)))
print("segments:", segs)

for label, cfg in CFGS.items():
    print(f"\n=== {label} ===")
    for name, s, e in segs:
        seg_bars = list(bars)[s:e]
        nb = noise_benchmark(seg_bars, param_grid=[{"lookback": 5}],
                             train_window=TRAIN, test_window=TEST,
                             warmup=0, overlap_window=0, cfg=cfg)
        fold = np.array(nb.noise_fold_median_log_returns, dtype=np.float64)
        print(f"  {name:10s} baseline_median={nb.baseline_median_log_return:+.4f} "
              f"n_folds={nb.n_folds} fold_log_ret: min={fold.min():+.3f} "
              f"med={np.median(fold):+.3f} max={fold.max():+.3f} "
              f"n_wipeout={(fold < -20).sum()}")