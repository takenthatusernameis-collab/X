"""Diagnostic: confirm the cost cfg actually changes walk-forward medians.

Compares one asset/segment walk-forward median under zero vs conservative
cost, and prints per-fold total returns, to rule out a wiring defect where the
cost cfg is silently ignored by the gate.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import research.backtest as bt

TRAIN, TEST, WARM, OVERLAP = 252, 84, 60, 60
WINDOW, N_BLOCKS, MIN_SEGMENT_BARS = 60, 4, 400

ZERO = bt.BacktestConfig()
CONS = bt.BacktestConfig(commission_per_trade=5.0, commission_per_share=0.005,
                         slippage_cents=5.0, slippage_proportional=0.0010)


def vol_blocks(closes, n_blocks, window):
    n = len(closes)
    block_size = n // n_blocks
    bar_vols = []
    for i in range(n):
        if i < window:
            bar_vols.append(0.0)
        else:
            bar_vols.append(float(np.std(np.log(closes[i - window:i]), ddof=1)) * np.sqrt(252.0))
    active = [v for v in bar_vols if v > 0]
    series_med = float(np.median(active))
    labels = []
    for i in range(n):
        if i < window:
            labels.append("insufficient")
        else:
            b = i // block_size
            s, e = b * block_size, (b + 1) * block_size
            bmed = float(np.median([v for v in bar_vols[s:e] if v > 0]) if e - s > window else 0.0)
            labels.append("turbulent" if bmed > series_med else "calm")
    return labels


def segments_from_labels(labels, m):
    runs = []
    cur = labels[0]
    st = 0
    for i in range(1, len(labels)):
        if labels[i] != cur:
            if i - st >= m:
                runs.append((cur, st, i))
            cur = labels[i]
            st = i
    if len(labels) - st >= m:
        runs.append((cur, st, len(labels)))
    return runs


def wf_medians(bars, s, e, lookback, cfg):
    seg_bars = list(bars)[s:e]
    closes = bars.closes_array()
    sig = bt.momentum_signals(closes, lookback=lookback)
    res = bt.walk_forward(seg_bars, sig[s:e], train_window=TRAIN, test_window=TEST,
                          warmup=WARM, overlap_window=OVERLAP, cfg=cfg)
    frets = np.array([f.metrics["total_return"] for f in res.folds], dtype=np.float64)
    logrets = np.log1p(np.clip(frets, -1.0 + 1e-12, None))
    return float(np.median(logrets)), frets


bars, dates = bt.load_ticker("AAPL")
closes = bars.closes_array()
runs = segments_from_labels(vol_blocks(closes, N_BLOCKS, WINDOW), MIN_SEGMENT_BARS)
print("segments:", [(lab, s, e) for lab, s, e in runs])
for lab, s, e in runs:
    mz, fz = wf_medians(bars, s, e, 5, ZERO)
    mc, fc = wf_medians(bars, s, e, 5, CONS)
    print(f"\nsegment {lab} [{s}:{e}] lookback 5")
    print(f"  zero        median log ret {mz:+.4f}  mean fold ret {np.mean(fz):+.4f}  n_folds {len(fz)}")
    print(f"  conservative median log ret {mc:+.4f}  mean fold ret {np.mean(fc):+.4f}")
    print(f"  first 5 fold total returns zero {np.round(fz[:5], 4)}")
    print(f"  first 5 fold total returns cons {np.round(fc[:5], 4)}")
    print(f"  mean per-fold cost drag (zero-cons) {np.mean(fz) - np.mean(fc):+.4f}")