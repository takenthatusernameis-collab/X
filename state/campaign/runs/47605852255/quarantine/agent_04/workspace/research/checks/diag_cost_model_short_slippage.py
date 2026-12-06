"""Diagnostic: demonstrate the engine's short-leg slippage asymmetry.

The engine prices EVERY fill at ``close + slippage`` regardless of side
(`research/backtest/engine.py`). For a market BUY that is conservative (pay
more). For a market SELL / short it is generous (receive more), so a short
round trip is credited the slippage instead of charged it. With a nonzero
``slippage_proportional`` this makes the "realistic" cost model
non-conservative for short positions and can make a zero-information coin-flip
null appear to GAIN from costs.

This diagnostic isolates the mechanism with a single deterministic short
round trip: short one share at bar 0, cover at bar 1, with proportional
slippage only. It prints the fill prices and the marked equity so the sign of
the slippage effect is explicit. Research/simulation only.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import research.backtest as bt


def main() -> int:
    bars = [
        bt.Bar(date=1, open=100.0, high=101.0, low=99.0, close=100.0, volume=1e6),
        bt.Bar(date=2, open=100.0, high=101.0, low=99.0, close=100.0, volume=1e6),
    ]
    # weight -1 (short) at bar 0, then 0 (cover) at bar 1.
    signals = [bt.Signal(date=1, weight=-1.0), bt.Signal(date=2, weight=0.0)]
    slip = 0.001  # 10 bps proportional slippage
    cfg = bt.BacktestConfig(initial_capital=1e6, target_exposure=1.0,
                            slippage_proportional=slip, warmup_periods=0)
    res = bt.run_bars(bars, signals, cfg)

    print("proportional slippage:", slip)
    for f in res.trades:
        print("  fill date={} shares={:+.1f} price={:.6f}".format(
            f.date, f.shares, f.price))
    print("  equity curve:", [round(float(e), 6) for e in res.equity_curve])

    short_fill = res.trades[0]
    cover_fill = res.trades[1]
    # A conservative short should SELL at close - slippage*close = 99.9 and
    # COVER at close + slippage*close = 100.1. The engine does the opposite.
    sell_price = short_fill.price
    cover_price = cover_fill.price
    print()
    print("  short sell price (engine): {:.6f}  (conservative would be 99.900000)".format(
        sell_price))
    print("  cover buy price  (engine): {:.6f}  (conservative would be 100.100000)".format(
        cover_price))
    final_equity = float(res.equity_curve[-1])
    print("  final equity: {:.6f}  (zero-slippage round trip would return 1000000.0)".format(
        final_equity))
    if final_equity > 1e6 + 1e-6:
        print("  RESULT: short round trip GAINS {:.6f} from slippage -> cost model is "
              "non-conservative for shorts (short-leg slippage sign is inverted).".format(
                  final_equity - 1e6))
    elif final_equity < 1e6 - 1e-6:
        print("  RESULT: short round trip LOSES {:.6f} -> cost model is conservative "
              "for shorts.".format(1e6 - final_equity))
    else:
        print("  RESULT: short round trip is flat -> slippage cancels.")
    print("NOTE: research/simulation only. Diagnostic of engine cost accounting.")
    return 0


if __name__ == "__main__":
    sys.exit(main())