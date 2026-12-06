"""Diagnostic: does the holding-period transform actually change the signal
and the walk-forward fold returns, or is it a no-op on this universe?

This is a read-only diagnostic for R-002. It does NOT change any result; it
inspects the effective signal series and per-fold returns for hold=1 vs hold=5
on a strongly-trending asset (AMZN) and a more volatile asset (TSLA), to
establish whether the hold-period variation has any mechanical effect at all.

Research / simulation only. No live trading or production execution.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import research.backtest as bt
from research.checks.momentum_hold_period_sensitivity import (
    hold_effective_signals, LOOKBACK, TRAIN, TEST, WARM, OVERLAP,
    WINDOW, N_BLOCKS, MIN_SEGMENT_BARS,
)


def sign_flips(sig):
    return sum(1 for i in range(1, len(sig)) if sig[i].weight != sig[i - 1].weight)


def main() -> int:
    for ticker in ["AMZN", "TSLA", "AAPL", "JPM"]:
        bars, _ = bt.load_ticker(ticker)
        closes = bars.closes_array()
        base = bt.momentum_signals(closes, lookback=LOOKBACK)
        print(f"\n=== {ticker}: {len(closes)} bars ===")
        print(f"  raw momentum(lookback={LOOKBACK}) sign flips: {sign_flips(base)}")
        weights = [s.weight for s in base]
        print(f"  weight counts: +1={weights.count(1.0)}  -1={weights.count(-1.0)}  "
              f"0={weights.count(0.0)}")
        neg_idx = [i for i in range(len(base)) if base[i].weight == -1.0]
        print(f"  bars with weight -1 (first 10): {neg_idx[:10]}")
        # Compare the (buggy) mean-log-level 'ret' vs the true lookback return.
        lvl = [float(np.mean(np.log(closes[i - LOOKBACK + 1 : i + 1])))
               for i in range(LOOKBACK, len(closes))]
        tr = [float(np.log(closes[i]) - np.log(closes[i - LOOKBACK]))
              for i in range(LOOKBACK, len(closes))]
        print(f"  mean-log-LEVEL 'ret': min={min(lvl):+.4f} max={max(lvl):+.4f} "
              f"frac>0={sum(1 for v in lvl if v > 0) / len(lvl):.3f}")
        print(f"  true LOOKBACK RETURN: min={min(tr):+.4f} max={max(tr):+.4f} "
              f"frac>0={sum(1 for v in tr if v > 0) / len(tr):.3f}")
        for hold in (1, 2, 3, 5):
            eff = hold_effective_signals(base, hold)
            diff = sum(1 for i in range(len(closes)) if eff[i].weight != base[i].weight)
            print(f"  hold={hold}: effective-vs-raw differing bars = {diff} "
                  f"(frac {diff / len(closes):.3f}); eff sign flips = {sign_flips(eff)}")

        # Compare walk-forward fold returns hold=1 vs hold=5 on the full series.
        labels = bt.volatility_blocks(closes, n_blocks=N_BLOCKS, window=WINDOW)
        seg_fn = bt.segment_fn_from_labels(labels)
        for hold in (1, 5):
            eff = hold_effective_signals(base, hold)
            res = bt.stress_segments(
                signals_fn=lambda c, h=hold, **p: hold_effective_signals(
                    bt.momentum_signals(c, lookback=LOOKBACK), h),
                bars=list(bars), signals=eff,
                param_grid=[{"hold": hold}], baseline=(("hold", hold),),
                segment_fn=seg_fn, train_window=TRAIN, test_window=TEST,
                warmup=WARM, overlap_window=OVERLAP, periods_per_year=252,
                min_segment_bars=MIN_SEGMENT_BARS,
            )
            meds = [round(s.baseline_median_log_return, 6) for s in res.scenarios]
            print(f"  hold={hold} segment medians (6dp): {meds}")
    print("\nNOTE: research/simulation only. Diagnostic of hold-transform effect.")
    return 0


if __name__ == "__main__":
    sys.exit(main())