import sys

sys.path.insert(0, "/home/runner/work/X/X")

from research.backtest.real_data import load_ticker
from research.backtest import engine as bt
from research.backtest.regime_stability import momentum_signals

tickers = [
    "AAPL",
    "MSFT",
    "GOOGL",
    "AMZN",
    "META",
    "NVDA",
    "TSLA",
    "JPM",
    "JNJ",
    "XOM",
]

cfg_real = bt.BacktestConfig(
    initial_capital=1e6,
    warmup_periods=60,
    commission_per_trade=2.0,
    commission_per_share=0.003,
    slippage_cents=2.0,
    slippage_proportional=0.0005,
)
zero = bt.BacktestConfig(initial_capital=1e6, warmup_periods=60)

rows = []
for t in tickers:
    bar_seq, dates = load_ticker(t)
    closes = bar_seq.closes_array()
    for lk in (3, 5, 10):
        sigs = momentum_signals(closes, lookback=lk)
        res0 = bt.run_bars(list(bar_seq), sigs, zero)
        resr = bt.run_bars(list(bar_seq), sigs, cfg_real)
        tr0 = (res0.equity_curve[-1] - 1e6) / 1e6
        trr = (resr.equity_curve[-1] - 1e6) / 1e6
        ntr0 = len(res0.trades)
        ntrr = len(resr.trades)
        cost0 = sum(f.commission for f in res0.trades)
        costr = sum(f.commission for f in resr.trades)
        rows.append((t, lk, tr0, trr, ntr0, ntrr, cost0, costr))

print(len(rows))
for r in rows[:3]:
    print(r)
