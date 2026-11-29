import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path.cwd()))
import research.backtest as bt

bars, dates = bt.load_ticker("AMZN")
closes = bars.closes_array()
sig = bt.momentum_signals(closes, lookback=5)

for mult in (0.0, 1.0, 4.0):
    cfg = bt.BacktestConfig(
        commission_per_trade=2.0 * mult,
        commission_per_share=0.003 * mult,
        slippage_cents=2.0 * mult,
        slippage_proportional=0.0005 * mult,
        warmup_periods=60,
    )
    res = bt.walk_forward(list(bars), sig, train_window=252, test_window=84,
                          warmup=60, overlap_window=60, cfg=cfg)
    log = np.array([np.log1p(np.clip(f.metrics["total_return"], -1.0 + 1e-12, None))
                    for f in res.folds])
    print("mult", mult, "median", round(float(np.median(log)), 4),
          "mean", round(float(np.mean(log)), 4), "n_folds", len(res.folds))

# determinism probe: repeated identical calls
vals = []
for _ in range(2):
    cfg = bt.BacktestConfig(commission_per_trade=2.0, commission_per_share=0.003,
                            slippage_cents=2.0, slippage_proportional=0.0005,
                            warmup_periods=60)
    res = bt.walk_forward(list(bars), sig, train_window=252, test_window=84,
                          warmup=60, overlap_window=60, cfg=cfg)
    log = np.array([np.log1p(np.clip(f.metrics["total_return"], -1.0 + 1e-12, None))
                    for f in res.folds])
    vals.append([round(float(x), 6) for x in log])
print("determinism identical:", vals[0] == vals[1])

# probe segment_result determinism via the check module
sys.path.insert(0, str(Path.cwd() / "research" / "checks"))
import momentum_cost_sensitivity as mcs
r1 = mcs.segment_result("AMZN", bars, 5, 2.0)
r2 = mcs.segment_result("AMZN", bars, 5, 2.0)
print("segment_result identical:", r1 == r2)
if r1 != r2:
    print("r1", r1)
    print("r2", r2)