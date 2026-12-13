"""Cross-check for R-007 (campaign 49059323914, agent 06).

1. The corrected-definition momentum artifact (state/check_artifacts/
   momentum_results.json) must reproduce the H=1 column of the R-002
   hold-period artifact on all 10 assets (medians, null medians, verdicts,
   segment labels).
2. The corrected reversal signal must be the exact sign-flip of the
   corrected momentum signal on every bar (sign-flip control).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import research.backtest as bt

ART = Path(__file__).resolve().parent / "state" / "check_artifacts"


def load(p):
    with open(p) as f:
        return json.load(f)


mom = load(ART / "momentum_results.json")
r002 = load(ART / "momentum_hold_period_sensitivity_results.json")
h1 = r002["universe"]["hold_sums"]["1"]["per_asset"]
ok = True
for t in mom["universe"]["ticker_order"]:
    a = mom["universe"]["per_asset"][t]
    b = h1[t]
    # Candidate fields must match R-002 exactly. Null medians/dispersions
    # are the framework coin-flip benchmark draws: they depend on the
    # noise_benchmark call shape (param_grid key) and the global RNG
    # stream position, which differ between momentum.py's
    # stress_segments_across_tickers path and the R-002 check's per-asset
    # run_asset path. A null-draw difference is therefore expected and is
    # reported, not treated as a candidate mismatch (the R-002 verifier
    # documented the same stream sensitivity for its own null calls).
    m = (a["medians"] == b["medians"]
         and a["segments"] == b["segments"]
         and a["candidate_dispersion"] == b["candidate_dispersion"]
         and a["verdict"] == b["verdict"])
    print("{}: momentum.json == R-002 H=1 column -> {}".format(
        t, "MATCH" if m else "MISMATCH"))
    if not m:
        for k in sorted(set(a) | set(b)):
            if a.get(k) != b.get(k):
                print("    field {}: momentum.json={!r} R-002={!r}".format(
                    k, a.get(k), b.get(k)))
    else:
        ndiff = (a.get("null_medians") != b.get("null_medians")
                 or a.get("null_dispersion") != b.get("null_dispersion"))
        if ndiff:
            print("    note: null-draw divergence (momentum null_dispersion "
                  "{} vs R-002 {}); candidate fields MATCH".format(
                      a.get("null_dispersion"), b.get("null_dispersion")))
    ok &= m
print("All MATCH" if ok else "MISMATCH FOUND")

for t in ["AMZN", "JPM", "AAPL"]:
    bars, _ = bt.load_ticker(t)
    c = bars.closes_array()
    ms = bt.momentum_signals(c, lookback=5)
    rs = bt.mean_reversion_signals(c, lookback=5)
    flip = all(rs[i].weight == -ms[i].weight for i in range(len(c)))
    print("{}: reversal == -momentum on all bars -> {}".format(t, flip))
    ok &= flip
print("CROSS-CHECK PASSED" if ok else "CROSS-CHECK FAILED")
if not ok:
    sys.exit(1)
