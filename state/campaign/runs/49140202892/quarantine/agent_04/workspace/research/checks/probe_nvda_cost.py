import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import research.backtest as bt

COST = {
 "zero": dict(commission_per_trade=0.0, commission_per_share=0.0, slippage_cents=0.0, slippage_proportional=0.0),
 "realistic": dict(commission_per_trade=2.0, commission_per_share=0.003, slippage_cents=2.0, slippage_proportional=0.0005),
 "stress5x": dict(commission_per_trade=10.0, commission_per_share=0.015, slippage_cents=10.0, slippage_proportional=0.0025),
}
bars, _ = bt.load_ticker("NVDA")
closes = bars.closes_array()
labels = bt.volatility_blocks(closes, n_blocks=4, window=60)
seg_fn = bt.segment_fn_from_labels(labels)
# replicate stress_segments segment boundaries
segs = []
cur, start = labels[0], 0
for i in range(1, len(labels)):
    if labels[i] != cur:
        if i - start >= 400:
            segs.append((cur, start, i))
        cur, start = labels[i], i
if len(labels) - start >= 400:
    segs.append((cur, start, len(labels)))
print("segments:", segs)
for lb in (3, 5, 10):
    sig = bt.momentum_signals(closes, lookback=lb)
    for cname, kw in COST.items():
        cfg = bt.BacktestConfig(initial_capital=1e6, warmup_periods=60, **kw)
        meds = []
        for _lab, s, e in segs:
            res = bt.walk_forward(list(bars)[s:e], sig[s:e], train_window=252, test_window=84,
                                  warmup=60, overlap_window=60, cfg=cfg)
            log = np.array([np.log1p(np.clip(f.metrics["total_return"], -1+1e-12, None)) for f in res.folds])
            meds.append(round(float(np.median(log)), 3))
            if lb == 5 and s == segs[0][1]:
                print(f" lb={lb} {cname} seg0 fold total_returns={[round(f.metrics['total_return'],3) for f in res.folds]}")
                print(f"   trades per fold={[f.metrics['n_trades'] for f in res.folds]}")
        print(f" lb={lb} {cname}: medians={meds}")
