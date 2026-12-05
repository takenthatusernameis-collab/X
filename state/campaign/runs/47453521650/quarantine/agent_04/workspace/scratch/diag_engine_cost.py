import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path.cwd()))
import research.backtest as bt

# 300 bars, price oscillating, signal flips every bar (max turnover)
n = 300
rng = np.random.default_rng(0)
closes = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
bars = [bt.Bar(date=i, open=c, high=c, low=c, close=c, volume=1.0) for i, c in enumerate(closes)]
sig = [bt.Signal(date=i + 1, weight=(1.0 if i % 2 == 0 else -1.0)) for i in range(n)]

for name, kw in [
    ("zero", dict()),
    ("realistic", dict(commission_per_trade=2.0, commission_per_share=0.003,
                       slippage_cents=2.0, slippage_proportional=0.0005)),
    ("conservative", dict(commission_per_trade=4.0, commission_per_share=0.006,
                          slippage_cents=4.0, slippage_proportional=0.0010)),
    ("extreme", dict(commission_per_trade=100.0, commission_per_share=0.05,
                     slippage_cents=50.0, slippage_proportional=0.01)),
]:
    cfg = bt.BacktestConfig(initial_capital=1e6, **kw)
    res = bt.run_bars(bars, sig, cfg)
    tr = res.equity_curve[-1] / res.equity_curve[0] - 1.0
    print("{:12s} final_equity={:.2f} total_return={:+.4f} n_fills={}".format(
        name, res.equity_curve[-1], tr, len(res.trades)))

# Also test walk_forward path with costs
print("\n-- walk_forward path --")
sig2 = [bt.Signal(date=i + 1, weight=(1.0 if i % 2 == 0 else -1.0)) for i in range(n)]
for name, kw in [("zero", dict()), ("conservative", dict(
        commission_per_trade=4.0, commission_per_share=0.006,
        slippage_cents=4.0, slippage_proportional=0.0010))]:
    cfg = bt.BacktestConfig(initial_capital=1e6, **kw)
    wf = bt.walk_forward(bars, sig2, train_window=60, test_window=40, warmup=20,
                         overlap_window=10, cfg=cfg)
    trs = [f.metrics["total_return"] for f in wf.folds]
    print("{:12s} mean_fold_tr={:+.5f} median={:+.5f} n_folds={}".format(
        name, float(np.mean(trs)), float(np.median(trs)), len(trs)))