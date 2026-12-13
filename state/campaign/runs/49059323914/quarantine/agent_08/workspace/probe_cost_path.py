import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path.cwd()))
import research.backtest as bt

def cost_cfg(m):
    m = float(m)
    return bt.BacktestConfig(initial_capital=1e6,
        commission_per_trade=2.0*m, commission_per_share=0.003*m,
        slippage_cents=2.0*m, slippage_proportional=0.0005*m)

bars, dates = bt.load_ticker("AMZN")
closes = bars.closes_array()
sig = bt.momentum_signals(closes, lookback=5)

print("--- full-sample run_bars ---")
for m in (0, 1, 5):
    r = bt.run_bars(list(bars), sig, cost_cfg(m))
    print(f"  {m}x total_return={(r.equity_curve[-1]-1e6)/1e6:+.4f} trades={len(r.trades)}")

print("--- walk_forward full series ---")
for m in (0, 1, 5):
    wf = bt.walk_forward(list(bars), sig, train_window=252, test_window=84,
                         warmup=60, overlap_window=60, cfg=cost_cfg(m))
    print(f"  {m}x median_log={wf.aggregate_metrics['median_log_total_return']:+.4f} "
          f"mean_log={wf.aggregate_metrics['mean_log_total_return']:+.4f} folds={wf.aggregate_metrics['n_folds']}")

print("--- parameter_sweep on segment slice (first 1500 bars) ---")
seg_bars = list(bars)[:1500]
for m in (0, 5):
    sw = bt.parameter_sweep(signals_fn=bt.momentum_signals, bars=seg_bars,
        param_grid=[{"lookback": 5}], train_window=252, test_window=84,
        warmup=60, overlap_window=60, cfg=cost_cfg(m))
    summ = bt.sweep_summary(sw, baseline=(("lookback", 5),))
    print(f"  {m}x baseline_median={summ.baseline_median_log_return:+.4f}")

print("--- noise_benchmark same slice ---")
for m in (0, 5):
    nb = bt.noise_benchmark(seg_bars, param_grid=[{"lookback": 5}],
        train_window=252, test_window=84, warmup=0, overlap_window=0,
        cfg=cost_cfg(m), seed=42)
    print(f"  {m}x noise_baseline_median={nb.baseline_median_log_return:+.4f}")
