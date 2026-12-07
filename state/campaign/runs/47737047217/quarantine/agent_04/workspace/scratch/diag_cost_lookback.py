"""Scratch diagnostic: does stress_segments honor a varying lookback for the
candidate param_grid? Compare candidate medians across lookbacks directly."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import research.backtest as bt

WINDOW = 60
N_BLOCKS = 4
MIN_SEGMENT_BARS = 400
TRAIN, TEST, WARM, OVERLAP = 252, 84, 60, 60

bars, dates = bt.load_ticker("META")
closes = bars.closes_array()
labels = bt.volatility_blocks(closes, n_blocks=N_BLOCKS, window=WINDOW)
seg_fn = bt.segment_fn_from_labels(labels)

for lb in (3, 5, 10):
    sig = bt.momentum_signals(closes, lookback=lb)
    res = bt.stress_segments(
        signals_fn=bt.momentum_signals,
        bars=bars,
        signals=sig,
        param_grid=[{"lookback": lb}],
        baseline=(("lookback", lb),),
        segment_fn=seg_fn,
        train_window=TRAIN, test_window=TEST, warmup=WARM,
        overlap_window=OVERLAP, periods_per_year=252,
        min_segment_bars=MIN_SEGMENT_BARS,
    )
    meds = [round(s.baseline_median_log_return, 3) for s in res.scenarios]
    print(f"lb={lb}: candidate medians={meds}")

# Direct walk_forward on the full series per lookback (no segments) to see if
# the signal itself produces different results by lookback.
print("--- direct full-series walk_forward ---")
for lb in (3, 5, 10):
    sig = bt.momentum_signals(closes, lookback=lb)
    wf = bt.walk_forward(list(bars), sig, train_window=TRAIN, test_window=TEST,
                         warmup=WARM, overlap_window=OVERLAP)
    m = np.log1p(np.clip([f.metrics["total_return"] for f in wf.folds], -1 + 1e-12, None))
    print(f"lb={lb}: median log ret={np.median(m):.4f} n_folds={len(wf.folds)}")