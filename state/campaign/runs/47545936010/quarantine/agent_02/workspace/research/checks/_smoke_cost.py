import sys

sys.path.insert(0, "/home/runner/work/X/X")
sys.path.insert(0, "/home/runner/work/X/X/research/checks")
import research.backtest as bt
import momentum_cost_sensitivity as mcs

bars, _ = bt.load_ticker("AMZN")
for name, cfg in mcs.COST_GRID:
    cell = mcs.segment_result("AMZN", bars, 5, cfg)
    print(name, "medians", [round(x, 6) for x in cell["medians"]],
          "null", [round(x, 6) for x in cell["null_medians"]], "verdict", cell["verdict"])
print("turnover realistic", mcs.turnover_stats(bars, 5, mcs.COST_CFG["realistic"]))
prof = {name: mcs.segment_result("AMZN", bars, 5, cfg) for name, cfg in mcs.COST_GRID}
print("classify", mcs.classify(prof))