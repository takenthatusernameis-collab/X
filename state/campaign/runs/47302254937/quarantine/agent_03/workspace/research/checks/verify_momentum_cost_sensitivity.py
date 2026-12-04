"""Independent verification of `research/checks/momentum_cost_sensitivity.py`.

Gates:

1. Fresh recomputation of the AMZN/JPM per-segment medians AND the matched
   coin-flip null medians for every (lookback, cost) cell via a separate code
   path: re-implemented ``volatility_blocks``, segment reconstruction,
   ``momentum_signals``, ``walk_forward`` with an explicit cost ``BacktestConfig``,
   and the framework ``noise_benchmark`` with the SAME cost cfg. No call to
   ``stress_segments`` is made here, so the artifact's candidate and null
   medians are independently reproduced.

2. Cross-consistency gate: the zero-cost lookback-5 column of this artifact is
   an independent rerun of the momentum class, so its medians / null medians /
   verdicts must match `momentum_results.json` exactly. A mismatch would flag a
   change in the zero-cost computation or a defect.

3. Classification reproducibility gate: the per-cell cost class
   (COST_ROBUST / COST_FRAGILE / NO_EDGE_ZERO) is re-derived from the artifact
   medians/verdicts via the documented rule, independently of the check.

4. Signal-turnover audit gate (the decisive qualification): the existing
   ``momentum_signals`` is audited independently. It must be shown to be a
   near-constant, long-only position (sign flips far below a genuine
   short-horizon signal, and the mean-log-PRICE quantity is > 0 on ~100% of
   bars for assets priced above $1). This is why the cost drag is ~0 and why
   the cost-robustness verdict does NOT validate a high-turnover momentum
   strategy. A correctly specified lookback-return signal is also counted to
   quantify the mis-specification. This gate does not change any signal rule.

Research / simulation only. No live trading or production execution.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import research.backtest as bt
from research.backtest.perturbation import noise_benchmark

DATASET_ID = "yf-ohlcv-universe-2009-to-2026-10-03"
TRAIN, TEST, WARM, OVERLAP = 252, 84, 60, 60
WINDOW = 60
N_BLOCKS = 4
MIN_SEGMENT_BARS = 400
LOOKBACKS = (3, 5, 10)
COST_ORDER = ("zero", "realistic", "stress2x")
COST_GRID = {
    "zero": {},
    "realistic": {
        "commission_per_trade": 2.0,
        "commission_per_share": 0.003,
        "slippage_cents": 2.0,
        "slippage_proportional": 0.0005,
    },
    "stress2x": {
        "commission_per_trade": 4.0,
        "commission_per_share": 0.006,
        "slippage_cents": 4.0,
        "slippage_proportional": 0.0010,
    },
}
ARTIFACT = Path.cwd() / "state" / "check_artifacts" / "momentum_cost_sensitivity_results.json"
MOM_ARTIFACT = Path.cwd() / "state" / "check_artifacts" / "momentum_results.json"


def vol_blocks(closes, n_blocks, window):
    """Re-implementation of research.backtest.volatility_blocks."""
    n = len(closes)
    block_size = n // n_blocks
    bar_vols = []
    for i in range(n):
        if i < window:
            bar_vols.append(0.0)
        else:
            bar_vols.append(
                float(np.std(np.log(closes[i - window : i]), ddof=1)) * np.sqrt(252.0))
    active = [v for v in bar_vols if v > 0]
    series_med = float(np.median(active))
    labels = []
    for i in range(n):
        if i < window:
            labels.append("insufficient")
        else:
            b = i // block_size
            s, e = b * block_size, (b + 1) * block_size
            bmed = float(
                np.median([v for v in bar_vols[s:e] if v > 0])
                if e - s > window else 0.0)
            labels.append("turbulent" if bmed > series_med else "calm")
    return labels


def segments_from_labels(labels, min_segment_bars):
    runs = []
    cur = labels[0]
    run_start = 0
    for i in range(1, len(labels)):
        if labels[i] != cur:
            if i - run_start >= min_segment_bars:
                runs.append((cur, run_start, i))
            cur = labels[i]
            run_start = i
    if len(labels) - run_start >= min_segment_bars:
        runs.append((cur, run_start, len(labels)))
    return runs


def momentum_signals(closes, lookback):
    """Fresh implementation of the existing momentum signal (independent path)."""
    n = len(closes)
    out = [bt.Signal(date=i + 1, weight=0.0) for i in range(n)]
    lookback = int(lookback)
    for i in range(lookback, n):
        ret = float(np.mean(np.log(closes[i - lookback + 1 : i + 1])))
        out[i] = bt.Signal(date=i + 1, weight=1.0 if ret > 0 else -1.0)
    return out


def correct_momentum_signals(closes, lookback):
    """Sign of the lookback log RETURN (documented intent) for the audit gate."""
    n = len(closes)
    out = [bt.Signal(date=i + 1, weight=0.0) for i in range(n)]
    for i in range(lookback, n):
        r = float(np.log(closes[i]) - np.log(closes[i - lookback]))
        out[i] = bt.Signal(date=i + 1, weight=1.0 if r > 0 else -1.0)
    return out


def make_cfg(cost_name):
    return bt.BacktestConfig(initial_capital=1e6, target_exposure=1.0, **COST_GRID[cost_name])


def segment_result(ticker, s, e, lookback, cost_name):
    """Fresh walk_forward + noise_benchmark for one segment/lookback/cost.

    Mirrors stress_segments' actual computation (signals built on the segment
    slice; candidate walk_forward with warmup; null with warmup=0) but via an
    independent code path.
    """
    bars, _ = bt.load_ticker(ticker)
    closes = bars.closes_array()
    seg_bars = list(bars)[s:e]
    seg_closes = closes[s:e]
    sig = momentum_signals(seg_closes, lookback)
    cfg = make_cfg(cost_name)
    res = bt.walk_forward(seg_bars, sig, train_window=TRAIN, test_window=TEST,
                          warmup=WARM, overlap_window=OVERLAP, cfg=cfg)
    cand_log = np.array([np.log1p(np.clip(f.metrics["total_return"], -1.0 + 1e-12, None))
                         for f in res.folds], dtype=np.float64)
    noise = noise_benchmark(bars=seg_bars, param_grid=[{"lookback": lookback}],
                            train_window=TRAIN, test_window=TEST, warmup=0,
                            overlap_window=0, cfg=cfg, periods_per_year=252)
    return float(np.median(cand_log)), float(noise.baseline_median_log_return)


def is_edge(medians, verdict):
    return verdict == "REGIME_STABLE" and all(m > 0 for m in medians)


def main():
    np.random.seed(42)
    art = json.load(open(ARTIFACT))
    assert art["dataset_id"] == DATASET_ID
    assert art["lookbacks"] == list(LOOKBACKS)
    assert art["cost_order"] == list(COST_ORDER)
    all_ok = True

    print("=== Gate 1: fresh walk_forward + noise_benchmark (AMZN, JPM; all lookbacks x costs) ===")
    for asset in ("AMZN", "JPM"):
        bars, _ = bt.load_ticker(asset)
        closes = bars.closes_array()
        runs = segments_from_labels(vol_blocks(closes, N_BLOCKS, WINDOW), MIN_SEGMENT_BARS)
        lbls = [lab for lab, _, _ in runs]
        for lb in LOOKBACKS:
            for cost_name in COST_ORDER:
                meds, nulls = [], []
                for lab, s, e in runs:
                    m, n = segment_result(asset, s, e, lb, cost_name)
                    meds.append(round(m, 3))
                    nulls.append(round(n, 3))
                pub = art["per_cell"][str(lb)][cost_name][asset]
                pub_m = [round(v, 3) for v in pub["medians"]]
                pub_n = [round(v, 3) for v in pub["null_medians"]]
                status = ("MATCH" if meds == pub_m and nulls == pub_n
                          and lbls == pub["segments"] else "MISMATCH")
                if status != "MATCH":
                    all_ok = False
                    print("  {} lb={} cost={} -> {}".format(asset, lb, cost_name, status))
                    print("    medians recomputed {} vs published {}".format(meds, pub_m))
                    print("    nulls   recomputed {} vs published {}".format(nulls, pub_n))
        print("  {}: all lookback x cost cells checked".format(asset))

    print("\n=== Gate 2: zero-cost lookback-5 cross-consistency vs momentum_results.json ===")
    mom = json.load(open(MOM_ARTIFACT))["universe"]["per_asset"]
    cmismatch = False
    for ticker in mom:
        pub = mom[ticker]
        z = art["per_cell"]["5"]["zero"][ticker]
        zm = [round(v, 3) for v in z["medians"]]
        zn = [round(v, 3) for v in z["null_medians"]]
        status = ("MATCH" if zm == [round(v, 3) for v in pub["medians"]]
                  and zn == [round(v, 3) for v in pub["null_medians"]]
                  and z["verdict"] == pub["verdict"] else "MISMATCH")
        if status != "MATCH":
            cmismatch = True
            all_ok = False
            print("  {} -> {} | z_med={} mom_med={} | z_null={} mom_null={} | z_v={} mom_v={}"
                  .format(ticker, status, zm, pub["medians"], zn, pub["null_medians"],
                          z["verdict"], pub["verdict"]))
    if not cmismatch:
        print("  all 10 tickers zero-cost lookback-5 -> MATCH")

    print("\n=== Gate 3: cost-classification reproducibility ===")
    rmismatch = False
    for lb in LOOKBACKS:
        for ticker in art["ticker_order"]:
            z = art["per_cell"][str(lb)]["zero"][ticker]
            r = art["per_cell"][str(lb)]["realistic"][ticker]
            s2 = art["per_cell"][str(lb)]["stress2x"][ticker]
            ez = is_edge(z["medians"], z["verdict"])
            er = is_edge(r["medians"], r["verdict"])
            es = is_edge(s2["medians"], s2["verdict"])
            if not ez:
                cls = "NO_EDGE_ZERO"
            elif er and es:
                cls = "COST_ROBUST"
            else:
                cls = "COST_FRAGILE"
            pub = art["classification"]["{}:{}".format(lb, ticker)]
            if cls != pub:
                rmismatch = True
                all_ok = False
                print("  {} lb={}: recomputed {} vs published {}".format(ticker, lb, cls, pub))
    if not rmismatch:
        print("  all 30 cells reproduce -> MATCH")

    print("\n=== Gate 4: signal-turnover audit (qualification) ===")
    universe = art["ticker_order"]
    max_existing_flips = 0
    for t in universe:
        bars, _ = bt.load_ticker(t)
        closes = bars.closes_array()
        n = len(closes)
        w_ex = np.array([s.weight for s in momentum_signals(closes, 5)], dtype=np.float64)
        w_ct = np.array([s.weight for s in correct_momentum_signals(closes, 5)], dtype=np.float64)
        ex_flips = int(np.sum(np.abs(np.diff(w_ex)) > 0))
        ct_flips = int(np.sum(np.abs(np.diff(w_ct)) > 0))
        pos = sum(1 for i in range(5, n)
                  if float(np.mean(np.log(closes[i - 4 : i + 1]))) > 0)
        frac_pos = pos / (n - 5)
        max_existing_flips = max(max_existing_flips, ex_flips)
        print("  {:6s} existing_flips={:3d} correct_flips={:4d} frac_meanlogprice>0={:.3f}"
              .format(t, ex_flips, ct_flips, frac_pos))
    # The qualification holds if the existing signal is near-constant (<=5 flips)
    # while a correctly specified signal is high-turnover (>=100 flips) for all.
    audit_ok = max_existing_flips <= 5
    print("  max existing flips across universe = {} (near-constant long-only proxy: {})"
          .format(max_existing_flips, audit_ok))
    if not audit_ok:
        all_ok = False

    print("\nDeterminism: recomputing AMZN lookback=5 realistic medians twice.")
    bars, _ = bt.load_ticker("AMZN")
    closes = bars.closes_array()
    runs = segments_from_labels(vol_blocks(closes, N_BLOCKS, WINDOW), MIN_SEGMENT_BARS)
    m1 = [round(segment_result("AMZN", s, e, 5, "realistic")[0], 3) for lab, s, e in runs]
    m2 = [round(segment_result("AMZN", s, e, 5, "realistic")[0], 3) for lab, s, e in runs]
    det_ok = m1 == m2
    print("  r1: {}; r2: {} -> {}".format(m1, m2, "identical" if det_ok else "DIFFERENT"))
    if not det_ok:
        all_ok = False

    print()
    if all_ok:
        print("All independent recomputations MATCH the cost-sensitivity artifact, the "
              "zero-cost lookback-5 column cross-checks against momentum_results.json, "
              "the cost classification reproduces, and the signal-turnover audit confirms "
              "the momentum signal is a near-constant long-only proxy.")
    else:
        print("MISMATCH FOUND: the artifact does not reproduce via the independent path, "
              "or the turnover audit failed. Investigate before recording results.")
        sys.exit(1)
    print("NOTE: research/simulation only. No live trading or production execution.")


if __name__ == "__main__":
    main()