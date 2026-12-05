import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path.cwd()))
import research.backtest as bt

TRAIN, TEST, WARM, OVERLAP = 252, 84, 60, 60
WINDOW, N_BLOCKS, MIN_SEG = 60, 4, 400
REAL = dict(commission_per_trade=2.0, commission_per_share=0.003,
            slippage_cents=2.0, slippage_proportional=0.0005)
CONS = dict(commission_per_trade=4.0, commission_per_share=0.006,
            slippage_cents=4.0, slippage_proportional=0.0010)

bars, _ = bt.load_ticker("AMZN")
closes = bars.closes_array()
labels = bt.volatility_blocks(closes, n_blocks=N_BLOCKS, window=WINDOW)
segs = []
cur = labels[0]; start = 0
for i in range(1, len(labels)):
    if labels[i] != cur:
        if i - start >= MIN_SEG:
            segs.append((cur, start, i))
        cur = labels[i]; start = i
if len(labels) - start >= MIN_SEG:
    segs.append((cur, start, len(labels)))

lab, s, e = segs[0]
seg_bars = list(bars)[s:e]
sig = bt.momentum_signals(closes, lookback=5)[s:e]
print("segment", lab, "bars", e - s)
res0 = bt.walk_forward(seg_bars, sig, train_window=TRAIN, test_window=TEST,
                       warmup=WARM, overlap_window=OVERLAP, cfg=bt.BacktestConfig(initial_capital=1e6))
resc = bt.walk_forward(seg_bars, sig, train_window=TRAIN, test_window=TEST,
                       warmup=WARM, overlap_window=OVERLAP, cfg=bt.BacktestConfig(initial_capital=1e6, **CONS))
print("idx  tr_zero   tr_cons   diff     ntrades  turnover  eq0       eq1_zero    eq1_cons")
for i in range(min(12, len(res0.folds))):
    f0 = res0.folds[i]; fc = resc.folds[i]
    tr0 = f0.metrics["total_return"]; trc = fc.metrics["total_return"]
    print("{:3d} {:+.5f} {:+.5f} {:+.6f} {:5d} {:8.3f} {:.1f} {:.2f} {:.2f}".format(
        i, tr0, trc, trc - tr0, f0.metrics["n_trades"], f0.metrics["turnover_ratio"],
        f0.equity_curve[-TEST], f0.equity_curve[-1], fc.equity_curve[-1]))

# aggregate
trs0 = [f.metrics["total_return"] for f in res0.folds]
trsc = [f.metrics["total_return"] for f in resc.folds]
print("\nmean tr zero={:+.6f} cons={:+.6f}  median log zero={:+.5f} cons={:+.5f}".format(
    float(np.mean(trs0)), float(np.mean(trsc)),
    float(np.median(np.log1p(np.clip(trs0, -1+1e-12, None)))),
    float(np.median(np.log1p(np.clip(trsc, -1+1e-12, None))))))
print("total OOS trades zero={} cons={}".format(
    sum(f.metrics["n_trades"] for f in res0.folds),
    sum(f.metrics["n_trades"] for f in resc.folds)))