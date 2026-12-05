"""Verify whether momentum_signals is actually a constant-long signal and how
it compares to a correct sign-of-lookback-return momentum signal."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import research.backtest as bt
from research.data.preflight import load_manifest

LOOKBACK = 5


def correct_momentum_weights(closes, lookback):
    """Sign of the lookback-day log return (the intended momentum bet)."""
    n = len(closes)
    w = [0.0] * n
    for i in range(lookback, n):
        r = np.log(closes[i]) - np.log(closes[i - lookback])
        w[i] = 1.0 if r > 0 else -1.0
    return w


def main():
    m = load_manifest()
    tickers = [e["ticker"] for e in m["entries"]]
    print(f"{'ticker':6s} {'n':>5s} {'mom+1':>7s} {'mom-1':>7s} "
          f"{'correct+1':>9s} {'correct-1':>9s} {'disagree':>8s}")
    for t in tickers:
        bars, _ = bt.load_ticker(t)
        closes = bars.closes_array()
        sig = bt.momentum_signals(closes, lookback=LOOKBACK)
        w = np.array([s.weight for s in sig])
        n = len(w)
        npos = int(np.sum(w > 0))
        nneg = int(np.sum(w < 0))
        cw = np.array(correct_momentum_weights(closes, LOOKBACK))
        cpos = int(np.sum(cw > 0))
        cneg = int(np.sum(cw < 0))
        disagree = int(np.sum(w != cw))
        print(f"{t:6s} {n:5d} {npos:7d} {nneg:7d} {cpos:9d} {cneg:9d} {disagree:8d}")


if __name__ == "__main__":
    main()