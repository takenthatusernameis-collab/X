import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import research.backtest as bt

bars, dates = bt.load_ticker("AAPL")
closes = bars.closes_array()

# Direct signal comparison
for lb in (3, 5, 10):
    sig = bt.momentum_signals(closes, lookback=lb)
    flips = sum(1 for i in range(1, len(sig)) if sig[i].weight != sig[i-1].weight)
    print("lookback", lb, "n_flips", flips, "first_nonneutral_idx", next(i for i,s in enumerate(sig) if s.weight != 0.0))

# Direct parameter_sweep comparison (full series, single param set)
for lb in (3, 5, 10):
    res = bt.parameter_sweep(
        signals_fn=bt.momentum_signals,
        bars=list(bars),
        param_grid=[{"lookback": lb}],
        train_window=252, test_window=84, warmup=60, overlap_window=60,
    )
    summ = bt.sweep_summary(res, (("lookback", lb),))
    print("sweep lookback", lb, "median", round(summ.baseline_median_log_return, 4), "n_folds", summ.n_folds)