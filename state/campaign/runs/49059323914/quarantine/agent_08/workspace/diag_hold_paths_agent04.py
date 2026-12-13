"""Read-only diagnostic: segment-local vs full-series signal construction
agreement at hold=1 for AMZN (both constructions coincide at H=1)."""
import sys
sys.path.insert(0, ".")
import numpy as np
import research.backtest as bt

TRAIN, TEST, WARM, OVERLAP = 252, 84, 60, 60

def medians_of(bars_list, sig_list):
    res = bt.walk_forward(bars_list, sig_list, train_window=TRAIN, test_window=TEST,
                          warmup=WARM, overlap_window=OVERLAP, cfg=bt.BacktestConfig())
    arr = np.array([np.log1p(np.clip(f.metrics["total_return"], -1.0 + 1e-12, None))
                    for f in res.folds], dtype=np.float64)
    return round(float(np.median(arr)), 3)

bars, _ = bt.load_ticker("AMZN")
closes = bars.closes_array()
labels = bt.volatility_blocks(closes, n_blocks=4, window=60)
seg_fn = bt.segment_fn_from_labels(labels)
labs = [seg_fn(closes, i) for i in range(len(closes))]
segs, cur, st = [], labs[0], 0
for i in range(1, len(labs)):
    if labs[i] != cur:
        if i - st >= 400:
            segs.append((cur, st, i))
        cur, st = labs[i], i
if len(labs) - st >= 400:
    segs.append((cur, st, len(labs)))
print("segments:", segs)
full_sig = bt.momentum_signals(closes, 5)
for name, s, e in segs:
    seg_bars = list(bars)[s:e]
    A = medians_of(seg_bars, bt.momentum_signals(closes[s:e], 5))
    B = medians_of(seg_bars, full_sig[s:e])
    print(f"{name} [{s}:{e}]  segment-local={A}  full-slice={B}")
