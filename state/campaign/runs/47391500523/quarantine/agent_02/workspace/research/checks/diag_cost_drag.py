"""Diagnostic: measure realized commission + slippage cost on 1-day momentum.

Scratch diagnostic (not a gate). Full-sample run (run_bars) at zero /
realistic / stress2x cost; reports total commission paid, number of fills,
and the terminal-equity difference vs zero cost, to confirm the cost model
bites with a sensible magnitude.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import research.backtest as bt

COST_LEVELS = {
    "zero": {},
    "realistic": dict(commission_per_trade=2.0, commission_per_share=0.003,
                      slippage_cents=2.0, slippage_proportional=0.0005),
    "stress2x": dict(commission_per_trade=4.0, commission_per_share=0.006,
                     slippage_cents=4.0, slippage_proportional=0.001),
}


def run(ticker, lookback, cost):
    bars, _ = bt.load_ticker(ticker)
    closes = bars.closes_array()
    sig = bt.momentum_signals(closes, lookback=lookback)
    cfg = bt.BacktestConfig(initial_capital=1e6, **COST_LEVELS[cost])
    res = bt.run_bars(list(bars), sig, cfg)
    total_comm = sum(f.commission for f in res.trades)
    n_fills = len(res.trades)
    # notional traded = sum |shares|*price
    notional = sum(abs(f.shares) * f.price for f in res.trades)
    eq = res.equity_curve[-1]
    return total_comm, n_fills, notional, eq


def main():
    for ticker in ["AAPL", "AMZN", "NVDA"]:
        print(f"=== {ticker} lookback=5 full sample ===")
        base_eq = None
        for cost in COST_LEVELS:
            comm, nf, notional, eq = run(ticker, 5, cost)
            if base_eq is None:
                base_eq = eq
            print(f"  {cost:10s}: fills={nf:6d} commission=${comm:,.0f} "
                  f"notional=${notional:,.0f} eq={eq:,.0f} eq_diff={eq-base_eq:,.0f}")


if __name__ == "__main__":
    main()