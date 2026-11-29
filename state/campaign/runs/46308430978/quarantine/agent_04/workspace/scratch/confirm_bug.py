import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import research.backtest as bt

for ticker in ("AAPL", "NVDA", "JPM"):
    bars, _ = bt.load_ticker(ticker)
    closes = bars.closes_array()
    n = len(closes)
    # 1) The quantity the current signal thresholds on:
    mean_log_price_positive = all(
        np.mean(np.log(closes[i - 4:i + 1])) > 0 for i in range(5, n)
    )
    # 2) Current signal flips:
    sig = bt.momentum_signals(closes, lookback=5)
    flips = sum(1 for i in range(1, n) if sig[i].weight != sig[i - 1].weight)
    nonneutral = sum(1 for s in sig if s.weight != 0.0)
    # 3) A correct lookback-return signal (log price difference) flips:
    correct_flips = 0
    prev = None
    for i in range(5, n):
        r = np.log(closes[i]) - np.log(closes[i - 5])
        w = 1.0 if r > 0 else -1.0
        if prev is not None and w != prev:
            correct_flips += 1
        prev = w
    print(f"{ticker}: mean_log_price_always_positive={mean_log_price_positive} "
          f"current_flips={flips} nonneutral={nonneutral}/{n} "
          f"correct_return_flips={correct_flips}")