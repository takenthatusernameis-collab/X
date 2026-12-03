import sys
import numpy as np

sys.path.insert(0, "/home/runner/work/X/X")
import research.backtest as bt

TRAIN, TEST, WARM, OVERLAP = 252, 84, 60, 60
WINDOW, N_BLOCKS, MIN_SEG = 60, 4, 400

REAL = dict(commission_per_trade=2.0, commission_per_share=0.003,
            slippage_cents=2.0, slippage_proportional=0.0005)
zero = bt.BacktestConfig(initial_capital=1e6)
real = bt.BacktestConfig(initial_capital=1e6, **REAL)

bars, dates = bt.load_ticker("AMZN")
closes = bars.closes_array()
labels = bt.volatility_blocks(closes, n_blocks=N_BLOCKS, window=WINDOW)
segs = []
cur = labels[0]
start = 0
for i in range(1, len(labels)):
    if labels[i] != cur:
        if i - start >= MIN_SEG:
            segs.append((cur, start, i))
        cur = labels[i]
        start = i
if len(labels) - start >= MIN_SEG:
    segs.append((cur, start, len(labels)))
print("segments:", segs)

name, s, e = segs[0]
seg_bars = list(bars)[s:e]
sig = bt.momentum_signals(closes, lookback=5)[s:e]
print("segment bars:", len(seg_bars), "non-neutral signals:", sum(1 for x in sig if abs(x.weight) > 0.5))

for label, cfg in (("zero", zero), ("realistic", real)):
    res = bt.walk_forward(seg_bars, sig, train_window=TRAIN, test_window=TEST,
                          warmup=WARM, overlap_window=OVERLAP, cfg=cfg)
    tots = [f.metrics["total_return"] for f in res.folds]
    ntrades = [f.metrics["n_trades"] for f in res.folds]
    print(f"\n[{label}] n_folds={len(res.folds)}")
    print("  total_return per fold:", [round(t, 6) for t in tots])
    print("  n_trades per fold:   ", ntrades)
    print("  median log1p:", round(float(np.median(np.log1p(tots))), 6))