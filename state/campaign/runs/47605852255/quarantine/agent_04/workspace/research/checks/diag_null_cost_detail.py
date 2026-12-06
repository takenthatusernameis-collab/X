"""Diagnostic: fold-level detail of the coin-flip null under zero vs realistic
costs for NVDA lookback=5.

The matched null uses the SAME random position sequence for both cost regimes
(noise_benchmark seeds depend only on the lookback parameter, not on the cost
config). This diagnostic prints, per volatility segment, the per-fold total
returns and their log-median under the zero and realistic cost models, so the
mechanism behind any cost-induced change in the null is explicit.

Research/simulation only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import research.backtest as bt
from research.backtest.perturbation import noise_benchmark, random_signals

TRAIN, TEST, WARM, OVERLAP = 252, 84, 60, 60
WINDOW, N_BLOCKS, MIN_SEG = 60, 4, 400
LOOKBACK = 5
REAL = bt.BacktestConfig(initial_capital=1e6, commission_per_trade=2.0,
                         commission_per_share=0.003, slippage_cents=2.0,
                         slippage_proportional=0.0005)
ZERO = bt.BacktestConfig(initial_capital=1e6)


def main() -> int:
    bars, _ = bt.load_ticker("NVDA")
    closes = bars.closes_array()
    labels = bt.volatility_blocks(closes, n_blocks=N_BLOCKS, window=WINDOW)
    runs = []
    cur, start = labels[0], 0
    for i in range(1, len(labels)):
        if labels[i] != cur:
            if i - start >= MIN_SEG:
                runs.append((cur, start, i))
            cur, start = labels[i], i
    if len(labels) - start >= MIN_SEG:
        runs.append((cur, start, len(labels)))

    for lab, s, e in runs:
        seg_bars = list(bars)[s:e]
        n = len(seg_bars)
        # identical positions for both regimes (seed depends only on lookback)
        seed = 42 + int(round(float(LOOKBACK)) * 1000)
        pos = random_signals(n, seed=seed)
        print("segment {} bars[{}:{}] n={} seed={}".format(lab, s, e, n, seed))
        for name, cfg in (("zero", ZERO), ("realistic", REAL)):
            res = bt.walk_forward(seg_bars, pos, train_window=TRAIN,
                                  test_window=TEST, warmup=WARM,
                                  overlap_window=OVERLAP, cfg=cfg)
            tots = [f.metrics["total_return"] for f in res.folds]
            logs = [float(np.log1p(np.clip(t, -1.0 + 1e-12, None))) for t in tots]
            print("  {:9s}: n_folds={} median_log={:+.3f}".format(
                name, len(tots), float(np.median(logs))))
            print("             total_returns[:8]={}".format(
                [round(t, 3) for t in tots[:8]]))
            # count how many folds hit the -1 floor (equity wiped out)
            print("             folds<=-1: {}  folds<0: {}".format(
                sum(1 for t in tots if t <= -1.0),
                sum(1 for t in tots if t < 0)))
        # turnover of the position sequence
        flips = sum(1 for i in range(1, n) if pos[i].weight != pos[i - 1].weight)
        print("  position flips={} of {} bars".format(flips, n))
    print("NOTE: research/simulation only. Diagnostic of the matched null.")
    return 0


if __name__ == "__main__":
    sys.exit(main())