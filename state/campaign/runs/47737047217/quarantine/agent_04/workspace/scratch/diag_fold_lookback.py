"""Scratch: per-fold total_return by lookback to localize why medians match."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import research.backtest as bt

TRAIN, TEST, WARM, OVERLAP = 252, 84, 60, 60
WINDOW, N_BLOCKS, MIN_SEGMENT_BARS = 60, 4, 400

bars, dates = bt.load_ticker("META")
closes = bars.closes_array()
labels = bt.volatility_blocks(closes, n_blocks=N_BLOCKS, window=WINDOW)
seg_fn = bt.segment_fn_from_labels(labels)

# Reconstruct segments the same way stress_segments does.
lab = [seg_fn(closes, i) for i in range(len(closes))]
segments = []
cur = lab[0]; start = 0
for i in range(1, len(lab)):
    if lab[i] != cur:
        if i - start >= MIN_SEGMENT_BARS:
            segments.append((cur, start, i))
        cur = lab[i]; start = i
if len(lab) - start >= MIN_SEGMENT_BARS:
    segments.append((cur, start, len(lab)))
print("segments:", segments)

bars_list = list(bars)
for name, s, e in segments:
    seg_bars = bars_list[s:e]
    print(f"\nsegment {name} [{s}:{e}] len={e-s}")
    for lb in (3, 5, 10):
        full_sig = bt.momentum_signals(closes, lookback=lb)
        seg_sig = full_sig[s:e]
        wf = bt.walk_forward(seg_bars, seg_sig, train_window=TRAIN,
                             test_window=TEST, warmup=WARM,
                             overlap_window=OVERLAP)
        rets = np.array([f.metrics["total_return"] for f in wf.folds])
        logrets = np.log1p(np.clip(rets, -1 + 1e-12, None))
        print(f"  lb={lb}: n_folds={len(rets)} median_log={np.median(logrets):.5f} "
              f"first3_ret={np.round(rets[:3],5).tolist()}")
    # signal diff within this segment
    w = {lb: np.array([x.weight for x in bt.momentum_signals(closes, lookback=lb)])[s:e]
         for lb in (3,5,10)}
    print("  seg signal diffs 3v5:", int(np.sum(w[3]!=w[5])),
          "5v10:", int(np.sum(w[5]!=w[10])),
          "3v10:", int(np.sum(w[3]!=w[10])))