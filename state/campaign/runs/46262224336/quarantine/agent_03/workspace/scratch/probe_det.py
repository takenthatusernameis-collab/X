import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path.cwd() / "research" / "checks"))
import research.backtest as bt
import momentum_cost_sensitivity as mcs

target = ["AMZN", "JPM"]
tickers = {t: bt.load_ticker(t)[0] for t in target}

grid = {lb: {mult: {t: mcs.segment_result(t, tickers[t], lb, mult) for t in target}
               for mult in (0.0, 2.0)}
        for lb in mcs.LOOKBACKS}
res2 = {lb: {mult: {t: mcs.segment_result(t, tickers[t], lb, mult) for t in target}
               for mult in (0.0, 2.0)}
        for lb in mcs.LOOKBACKS}

out1 = json.dumps({lb: {mult: grid[lb][mult][t] for t in target}
                   for lb in mcs.LOOKBACKS for mult in (0.0, 2.0)}, sort_keys=True)
out2 = json.dumps(res2, sort_keys=True)
print("equal:", out1 == out2)
if out1 != out2:
    a = json.loads(out1)
    b = json.loads(out2)
    for lb in mcs.LOOKBACKS:
        for mult in (0.0, 2.0):
            for t in target:
                if a[str(lb)][str(mult)][t] != b[str(lb)][str(mult)][t]:
                    print("DIFF", lb, mult, t)
                    print("  out1", a[str(lb)][str(mult)][t])
                    print("  out2", b[str(lb)][str(mult)][t])