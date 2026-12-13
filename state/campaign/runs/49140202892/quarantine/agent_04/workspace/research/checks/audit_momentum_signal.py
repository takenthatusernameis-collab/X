"""Audit momentum_signals weights vs documented intent (bounded diagnostic)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import research.backtest as bt

for sym in ["AAPL", "AMZN", "JPM"]:
    bars, _ = bt.load_ticker(sym)
    c = bars.closes_array()
    print(sym, "minclose", float(c.min()), "n", len(c))
    for lb in (3, 5, 10):
        s = bt.momentum_signals(c, lookback=lb)
        w = np.array([x.weight for x in s])
        sr = bt.mean_reversion_signals(c, lookback=lb)
        wr = np.array([x.weight for x in sr])
        print(" lb", lb, "mom +1", int((w == 1).sum()), "-1", int((w == -1).sum()),
              "0", int((w == 0).sum()), "| rev +1", int((wr == 1).sum()),
              "-1", int((wr == -1).sum()))
        print("   mom w[100:105]", w[100:105].tolist(),
              "corr", float(np.corrcoef(w[lb:], wr[lb:])[0, 1]))
    # corrected intent: sign of lookback cumulative log return
    def corrected(closes, lookback):
        n = len(closes)
        out = [bt.Signal(date=i + 1, weight=0.0) for i in range(n)]
        for i in range(lookback, n):
            ret = float(np.log(closes[i]) - np.log(closes[i - lookback]))
            out[i] = bt.Signal(date=i + 1, weight=1.0 if ret > 0 else -1.0)
        return out
    for lb in (3, 5, 10):
        w = np.array([x.weight for x in corrected(c, lb)])
        print("  corrected lb", lb, "+1", int((w == 1).sum()), "-1", int((w == -1).sum()),
              "0", int((w == 0).sum()))
