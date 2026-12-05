import sys
import time

sys.path.insert(0, "/home/runner/work/X/X")
sys.path.insert(0, "/home/runner/work/X/X/research/checks")
import research.backtest as bt
import momentum_cost_sensitivity as mcs

bars, _ = bt.load_ticker("AAPL")
t0 = time.time()
for name, cfg in mcs.COST_GRID:
    for lb in mcs.LOOKBACKS:
        mcs.segment_result("AAPL", bars, lb, cfg)
t1 = time.time()
for lb in mcs.LOOKBACKS:
    mcs.turnover_stats(bars, lb, mcs.COST_CFG["realistic"])
t2 = time.time()
print("9 segment_result cells: %.1fs" % (t1 - t0))
print("3 turnover_stats: %.1fs" % (t2 - t1))
print("per-cell approx: %.1fs" % ((t1 - t0) / 9.0))