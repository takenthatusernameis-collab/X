import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path.cwd()))
import research.backtest as bt

TRAIN, TEST, WARM, OVERLAP = 252, 84, 60, 60
WINDOW, N_BLOCKS, MIN_SEG = 60, 4, 400

ZERO = dict()
CONS = dict(commission_per_trade=4.0, commission_per_share=0.006,
            slippage_cents=4.0, slippage_proportional=0.0010)
REAL = dict(commission_per_trade=2.0, commission_per_share=0.003,
            slippage_cents=2.0, slippage_proportional=0.0005)

for ticker in ["AMZN", "AAPL"]:
    bars, _ = bt.load_ticker(ticker)
    closes = bars.closes_array()
    labels = bt.volatility_blocks(closes, n_blocks=N_BLOCKS, window=WINDOW)
    # reconstruct segments
    segs = []
    cur = labels[0]; start = 0
    for i in range(1, len(labels)):
        if labels[i] != cur:
            if i - start >= MIN_SEG:
                segs.append((cur, start, i))
            cur = labels[i]; start = i
    if len(labels) - start >= MIN_SEG:
        segs.append((cur, start, len(labels)))
    print("== {} segments={} ==".format(ticker, [(n, e - s) for n, s, e in segs]))
    for name, kw in [("zero", ZERO), ("realistic", REAL), ("conservative", CONS)]:
        all_folds = []
        tot_trades = 0
        tot_turn = 0.0
        for lab, s, e in segs:
            seg_bars = list(bars)[s:e]
            sig = bt.momentum_signals(closes, lookback=5)[s:e]
            cfg = bt.BacktestConfig(initial_capital=1e6, **kw)
            res = bt.walk_forward(seg_bars, sig, train_window=TRAIN, test_window=TEST,
                                  warmup=WARM, overlap_window=OVERLAP, cfg=cfg)
            for f in res.folds:
                all_folds.append(np.log1p(np.clip(f.metrics["total_return"], -1+1e-12, None)))
                tot_trades += f.metrics["n_trades"]
                tot_turn += f.metrics["turnover_ratio"]
        all_folds = np.array(all_folds)
        print("  {:12s} median={:+.4f} mean={:+.4f} folds={} trades={} turnover={:.2f}".format(
            name, float(np.median(all_folds)), float(np.mean(all_folds)),
            len(all_folds), tot_trades, tot_turn))