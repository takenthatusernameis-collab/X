import hashlib, sys
sys.path.insert(0, "/home/runner/work/X/X")
import numpy as np
import research.backtest as bt

np.random.seed(42)
bars = bt.generate_bars(300, seed=42)
signals = [bt.Signal(date=i+1, weight=1.0 if i % 2 == 0 else -1.0) for i in range(len(bars))]
cfg0 = bt.BacktestConfig(initial_capital=1e6, warmup_periods=10)
res0 = bt.run_bars(list(bars), signals, cfg0)
h0 = hashlib.sha256(res0.equity_curve.tobytes()).hexdigest()
print("ZERO_COST_EQUITY_SHA256", h0)
print("ZERO_COST_LAST_EQUITY", float(res0.equity_curve[-1]))
print("ZERO_COST_NTRADES", len(res0.trades))

cfgC = bt.BacktestConfig(initial_capital=1e6, warmup_periods=10,
    commission_per_trade=2.0, commission_per_share=0.003,
    slippage_cents=2.0, slippage_proportional=0.0005)
resc = bt.run_bars(list(bars), signals, cfgC)
print("COSTED_LAST_EQUITY", float(resc.equity_curve[-1]))
print("COSTED_NTRADES", len(resc.trades))

bar100 = bt.Bar(date=1, open=100.0, high=100.0, low=100.0, close=100.0, volume=1e6)
bar100b = bt.Bar(date=2, open=100.0, high=100.0, low=100.0, close=100.0, volume=1e6)
cfgS = bt.BacktestConfig(initial_capital=1e6, target_exposure=1.0,
    slippage_cents=5.0, slippage_proportional=0.001, warmup_periods=0)
sig = [bt.Signal(date=1, weight=1.0), bt.Signal(date=2, weight=0.0)]
r = bt.run_bars([bar100, bar100b], sig, cfgS)
for f in r.trades:
    print("FILL", f.date, f.shares, f.price, f.commission)
print("ROUNDTRIP_FLAT_FINAL_EQUITY", float(r.equity_curve[-1]), "drag_usd", 1e6 - float(r.equity_curve[-1]))
