import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import research.backtest as bt

bars, dates = bt.load_ticker("AMZN")
closes = bars.closes_array()
labels = bt.volatility_blocks(closes, n_blocks=4, window=60)
seg_fn = bt.segment_fn_from_labels(labels)
sig = bt.momentum_signals(closes, lookback=5)
t0 = time.time()
res = bt.stress_segments(
    signals_fn=bt.momentum_signals, bars=bars, signals=sig,
    param_grid=[{"lookback": 5}], baseline=(("lookback", 5),),
    segment_fn=seg_fn, train_window=252, test_window=84, warmup=60,
    overlap_window=60, periods_per_year=252, min_segment_bars=400)
dt = time.time() - t0
print("one stress_segments (AMZN lb5): %.2fs" % dt)
print("verdict", res.overall_verdict, "n_folds", res.n_folds)