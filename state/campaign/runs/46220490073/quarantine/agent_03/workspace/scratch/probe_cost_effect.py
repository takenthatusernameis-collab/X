import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import research.backtest as bt

bars, dates = bt.load_ticker("AMZN")
closes = bars.closes_array()
labels = bt.volatility_blocks(closes, n_blocks=4, window=60)
seg_fn = bt.segment_fn_from_labels(labels)
lb = 5
sig = bt.momentum_signals(closes, lookback=lb)

def cand(cfg):
    res = bt.stress_segments(
        signals_fn=bt.momentum_signals, bars=bars, signals=sig,
        param_grid=[{"lookback": lb}], baseline=(("lookback", lb),),
        segment_fn=seg_fn, train_window=252, test_window=84, warmup=60,
        overlap_window=60, cfg=cfg, periods_per_year=252, min_segment_bars=400)
    return [s.baseline_median_log_return for s in res.scenarios], [s.noise_median_log_return for s in res.scenarios]

z = bt.BacktestConfig()
r = bt.BacktestConfig(commission_per_trade=2.0, commission_per_share=0.003, slippage_cents=2.0, slippage_proportional=0.0005)
c = bt.BacktestConfig(commission_per_trade=4.0, commission_per_share=0.006, slippage_cents=4.0, slippage_proportional=0.001)
for name, cfg in [("zero", z), ("real", r), ("cons", c)]:
    m, n = cand(cfg)
    print(name, "cand", [round(x,6) for x in m], "null", [round(x,6) for x in n])

# Direct single-fold check: does cfg change a fold total return?
res0 = bt.walk_forward(list(bars), sig, 252, 84, 60, 60, cfg=z)
resr = bt.walk_forward(list(bars), sig, 252, 84, 60, 60, cfg=r)
print("full-sample n_folds", len(res0.folds))
print("fold0 total_return zero", res0.folds[0].metrics["total_return"], "real", resr.folds[0].metrics["total_return"])
print("mean log zero", res0.aggregate_metrics["mean_log_total_return"], "real", resr.aggregate_metrics["mean_log_total_return"])
print("median log zero", res0.aggregate_metrics["median_log_total_return"], "real", resr.aggregate_metrics["median_log_total_return"])
print("mean trades zero", res0.aggregate_metrics.get("total_margin_calls"), "n", len(res0.folds))