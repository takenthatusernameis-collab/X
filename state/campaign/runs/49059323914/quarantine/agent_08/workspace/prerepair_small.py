import hashlib, json, sys
sys.path.insert(0, "/home/runner/work/X/X")
import numpy as np
import research.backtest as bt

# 1) Synthetic zero-cost baseline (deterministic, independent of signal semantics)
np.random.seed(42)
bars = bt.generate_bars(300, seed=42)
signals = [bt.Signal(date=i+1, weight=1.0 if i % 2 == 0 else -1.0) for i in range(len(bars))]
cfg0 = bt.BacktestConfig(initial_capital=1e6, warmup_periods=10)
res0 = bt.run_bars(list(bars), signals, cfg0)
print("SYNTH_ZERO_SHA", hashlib.sha256(res0.equity_curve.tobytes()).hexdigest())
print("SYNTH_ZERO_LAST", float(res0.equity_curve[-1]))
print("SYNTH_ZERO_NTRADES", len(res0.trades))

# 2) Real AMZN lookback-5 full-sample total returns at 0/1/2/5x (pre-repair drag)
BASE = dict(commission_per_trade=2.0, commission_per_share=0.003,
            slippage_cents=2.0, slippage_proportional=0.0005)
def cost_cfg(m):
    return bt.BacktestConfig(initial_capital=1e6,
        commission_per_trade=BASE["commission_per_trade"]*m,
        commission_per_share=BASE["commission_per_share"]*m,
        slippage_cents=BASE["slippage_cents"]*m,
        slippage_proportional=BASE["slippage_proportional"]*m)
barsA, _ = bt.load_ticker("AMZN")
closes = barsA.closes_array()
sigA = bt.momentum_signals(closes, lookback=5)
for m in (0, 1, 2, 5):
    r = bt.run_bars(list(barsA), sigA, cost_cfg(m))
    print(f"AMZN_PREREPAIR_{m}x_TOTAL", round((float(r.equity_curve[-1])-1e6)/1e6, 6), "NTRADES", len(r.trades))

# 3) One-cell pre-repair median (AMZN lb5 0x): segment medians via framework stress path
def segment_result(ticker, bars_, lookback, multiplier):
    cl = bars_.closes_array()
    labels = bt.volatility_blocks(cl, n_blocks=4, window=60)
    seg_fn = bt.segment_fn_from_labels(labels)
    sig = bt.momentum_signals(cl, lookback=lookback)
    res = bt.stress_segments(
        signals_fn=bt.momentum_signals, bars=bars_, signals=sig,
        param_grid=[{"lookback": lookback}], baseline=(("lookback", lookback),),
        segment_fn=seg_fn, train_window=252, test_window=84, warmup=60,
        overlap_window=60, cfg=cost_cfg(multiplier), periods_per_year=252,
        min_segment_bars=400)
    return [round(s.baseline_median_log_return, 3) for s in res.scenarios], res.overall_verdict
med, verd = segment_result("AMZN", barsA, 5, 0)
print("AMZN_LB5_0X_PREREPAIR_MEDIANS", med, "VERDICT", verd)
med1, verd1 = segment_result("AMZN", barsA, 5, 1)
print("AMZN_LB5_1X_PREREPAIR_MEDIANS", med1, "VERDICT", verd1)
