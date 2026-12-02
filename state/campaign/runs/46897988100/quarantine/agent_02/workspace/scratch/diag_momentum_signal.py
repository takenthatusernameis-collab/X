"""Diagnostic: is the implemented momentum signal actually a momentum signal?

The momentum signal in research/backtest/regime_stability.py is:

    ret = float(np.mean(np.log(closes[i - lookback + 1 : i + 1])))
    weight = 1.0 if ret > 0 else -1.0

`np.mean(np.log(prices))` is the mean LOG PRICE over the window, not the
lookback return. `ret > 0` therefore tests whether the geometric-mean price is
above 1.0, not whether the price rose over the lookback. For any asset priced
above $1 for the whole window this is ALWAYS +1 (always long).

This diagnostic quantifies, per asset and lookback:
  - always_long_fraction: fraction of bars with weight == +1
  - sign_agreement: fraction of bars where sign(mean log price) agrees with
    sign(actual lookback log return log(close[i]/close[i-lookback]))
  - n_sign_flips: number of +1 <-> -1 transitions (drives turnover/cost)
  - realistic-cost n_trades and total commission for a full-sample run

Research / simulation only. No live trading.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import research.backtest as bt

LOOKBACKS = (3, 5, 10)
REALISTIC_COST = bt.BacktestConfig(
    initial_capital=1e6,
    commission_per_trade=2.0,
    commission_per_share=0.003,
    slippage_cents=2.0,
    slippage_proportional=0.0005,
)


def main() -> int:
    from research.data.preflight import load_manifest
    manifest = load_manifest()
    tickers = [e["ticker"] for e in manifest["entries"]]

    print("ticker  lookback  always_long  sign_agree  n_flips  n_trades  commission  min_close")
    for ticker in tickers:
        bars, _ = bt.load_ticker(ticker)
        closes = bars.closes_array()
        n = len(closes)
        for lb in LOOKBACKS:
            sig = bt.momentum_signals(closes, lookback=lb)
            w = np.array([s.weight for s in sig])
            always_long = float(np.mean(w == 1.0))
            flips = int(np.sum(np.abs(np.diff(w)) > 0))
            # sign agreement between implemented signal and the TRUE lookback return
            agree = 0
            total = 0
            for i in range(lb, n):
                impl_pos = w[i] > 0
                true_ret = np.log(closes[i]) - np.log(closes[i - lb])
                true_pos = true_ret > 0
                agree += int(impl_pos == true_pos)
                total += 1
            sign_agree = agree / total if total else float("nan")
            res = bt.run_bars(list(bars), sig, REALISTIC_COST)
            n_trades = len(res.trades)
            commission = float(sum(f.commission for f in res.trades))
            print("{:6s}  {:8d}  {:11.3f}  {:10.3f}  {:7d}  {:8d}  {:10.1f}  {:9.2f}".format(
                ticker, lb, always_long, sign_agree, flips, n_trades, commission,
                float(np.min(closes))))
    print("\nInterpretation: always_long ~ 1.0 and sign_agree ~ 0.5 (coin flip) with")
    print("near-zero flips => the signal is a constant long position, not momentum.")
    return 0


if __name__ == "__main__":
    sys.exit(main())