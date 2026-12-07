"""Scratch: per-asset, per-segment signal disagreement across lookbacks 3/5/10,
and the candidate segment medians when signals are sliced from the full series
(the check's `signals` argument) vs recomputed per segment (stress_segments)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import research.backtest as bt

TRAIN, TEST, WARM, OVERLAP = 252, 84, 60, 60
WINDOW, N_BLOCKS, MIN_SEGMENT_BARS = 60, 4, 400

manifest = bt.load_universe()
for ticker in manifest:
    bars = manifest[ticker][0]
    closes = bars.closes_array()
    labels = bt.volatility_blocks(closes, n_blocks=N_BLOCKS, window=WINDOW)
    lab = labels
    segments = []
    cur = lab[0]; start = 0
    for i in range(1, len(lab)):
        if lab[i] != cur:
            if i - start >= MIN_SEGMENT_BARS:
                segments.append((cur, start, i))
            cur = lab[i]; start = i
    if len(lab) - start >= MIN_SEGMENT_BARS:
        segments.append((cur, start, len(lab)))
    bars_list = list(bars)
    tot_diff = 0
    detail = []
    for name, s, e in segments:
        w = {lb: np.array([x.weight for x in bt.momentum_signals(closes, lookback=lb)])[s:e]
             for lb in (3, 5, 10)}
        d35 = int(np.sum(w[3] != w[5]))
        d510 = int(np.sum(w[5] != w[10]))
        d310 = int(np.sum(w[3] != w[10]))
        tot_diff += d310
        detail.append(f"{name[0]}{s}:{d310}")
    print(f"{ticker:6s} total 3v10 diff bars={tot_diff:4d}  segs={detail}")