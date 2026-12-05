"""Diagnostic: does hold_effective_signals actually change the signal, and do
segment medians change with hold? Read-only investigation for R-002."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import research.backtest as bt
from research.checks.momentum_hold_period_sensitivity import (
    hold_effective_signals, run_asset, LOOKBACK, N_BLOCKS, WINDOW,
    TRAIN, TEST, WARM, OVERLAP, MIN_SEGMENT_BARS, HOLD_PERIODS,
)


def main():
    bars, dates = bt.load_ticker("AMZN")
    closes = bars.closes_array()
    sig = bt.momentum_signals(closes, lookback=LOOKBACK)
    base = [s.weight for s in sig]
    print("n bars:", len(closes))
    for hold in HOLD_PERIODS:
        eff = hold_effective_signals(sig, hold)
        w = [s.weight for s in eff]
        ndiff = sum(1 for a, b in zip(w, base) if a != b)
        print(f"hold={hold}: weights differing from hold=1 base: {ndiff} / {len(w)}")

    # Now check segment medians via run_asset for AMZN across holds.
    tickers = {"AMZN": bars}
    for hold in HOLD_PERIODS:
        res = run_asset("AMZN", tickers, hold)
        meds = [round(s.baseline_median_log_return, 4) for s in res.scenarios]
        nulls = [round(s.noise_median_log_return, 4) for s in res.scenarios]
        print(f"run_asset hold={hold}: medians={meds} nulls={nulls} verdict={res.overall_verdict}")


if __name__ == "__main__":
    main()