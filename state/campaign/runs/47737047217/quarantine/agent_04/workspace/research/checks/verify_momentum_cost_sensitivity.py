"""Independent verification of `research/checks/momentum_cost_sensitivity.py`.

Three verification gates, all using fresh code paths that do not call
``stress_segments``:

1. Fresh recomputation of the AMZN/JPM medians and null medians for every
   (cost level, lookback) via a separate implementation path (re-implemented
   ``volatility_blocks``, segment reconstruction, momentum signals,
   ``walk_forward`` with an explicit ``BacktestConfig`` per cost level, and the
   framework's own ``noise_benchmark`` under the same cost config). Every
   per-asset, per-lookback median/null is compared to the artifact.

2. Cross-consistency gate: the zero-cost column of this artifact is an
   independent rerun of the momentum class at lookbacks 3/5/10, so its medians
   / nulls / verdicts must match `momentum_lookback_sweep_results.json` (the
   prior lookback sweep) on all 10 tickers. A mismatch would flag a change in
   the zero-cost computation or a defect.

3. Reproducibility gate: the per-cost robustness verdicts (COST_ROBUST if a
   positive REGIME_STABLE edge appears at >= 2 lookbacks) are re-derived from
   the artifact medians/verdicts via the documented rule, independently of the
   check's own verdict computation.

Determinism of the verification path itself is asserted at the end.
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
COST_ORDER = ["C0_zero_cost", "C1_realistic", "C2_conservative"]
COST_LEVELS = {
    "C0_zero_cost": dict(
        commission_per_trade=0.0, commission_per_share=0.0,
        slippage_cents=0.0, slippage_proportional=0.0),
    "C1_realistic": dict(
        commission_per_trade=2.0, commission_per_share=0.003,
        slippage_cents=2.0, slippage_proportional=0.0005),
    "C2_conservative": dict(
        commission_per_trade=5.0, commission_per_share=0.005,
        slippage_cents=5.0, slippage_proportional=0.0010),
}
ARTIFACT = Path.cwd() / "state" / "check_artifacts" / "momentum_cost_sensitivity_results.json"
SWEEP_ARTIFACT = Path.cwd() / "state" / "check_artifacts" / "momentum_lookback_sweep_results.json"

VERDICT_TOL = 0.05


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
    """Fresh implementation of the momentum signal (independent code path)."""
    n = len(closes)
    out = [bt.Signal(date=i + 1, weight=0.0) for i in range(n)]
    lookback = int(lookback)
    for i in range(lookback, n):
        ret = float(np.mean(np.log(closes[i - lookback + 1 : i + 1])))
        out[i] = bt.Signal(date=i + 1, weight=1.0 if ret > 0 else -1.0)
    return out


def cfg_for(cost_name):
    c = COST_LEVELS[cost_name]
    return bt.BacktestConfig(
        initial_capital=1e6, warmup_periods=WARM,
        commission_per_trade=c["commission_per_trade"],
        commission_per_share=c["commission_per_share"],
        slippage_cents=c["slippage_cents"],
        slippage_proportional=c["slippage_proportional"],
    )


def segment_result(ticker, s, e, lookback, cost_name):
    """Fresh walk-forward + noise_benchmark recomputation for one segment."""
    bars, dates = bt.load_ticker(ticker)
    closes = bars.closes_array()
    seg_bars = list(bars)[s:e]
    sig = momentum_signals(closes, lookback)
    seg_signals = sig[s:e]
    res = bt.walk_forward(
        seg_bars, seg_signals, train_window=TRAIN, test_window=TEST,
        warmup=WARM, overlap_window=OVERLAP, cfg=cfg_for(cost_name))
    cand_log = np.array([np.log1p(np.clip(f.metrics["total_return"], -1.0 + 1e-12, None))
                         for f in res.folds], dtype=np.float64)
    noise = noise_benchmark(
        bars=seg_bars,
        param_grid=[{"lookback": lookback}],
        train_window=TRAIN, test_window=TEST,
        warmup=0, overlap_window=0, cfg=cfg_for(cost_name),
        periods_per_year=252)
    return (float(np.median(cand_log)), noise.baseline_median_log_return, len(res.folds))


def load_artifact(path):
    with open(path) as f:
        return json.load(f)


def verdict(medians, null_medians):
    cand_disp = float(np.std(np.array(medians)))
    null_disp = float(np.std(np.array(null_medians)))
    if all(abs(m) <= VERDICT_TOL for m in medians):
        return "CONSISTENT_WITH_NOISE"
    if cand_disp > 2.0 * null_disp:
        return "REGIME_DEPENDENT"
    if all(m < 0 for m in medians):
        return "REGIME_STABLE_LOSS"
    return "REGIME_STABLE"


def edge_or_not(sr):
    if sr["verdict"] == "REGIME_STABLE" and all(m > 0 for m in sr["medians"]):
        return "EDGE"
    if sr["verdict"] == "REGIME_STABLE_LOSS":
        return "LOSS"
    return "NO_EDGE"


def main():
    np.random.seed(42)
    art = load_artifact(ARTIFACT)
    assert art["dataset_id"] == DATASET_ID
    assert art["lookbacks"] == list(LOOKBACKS)
    assert art["cost_order"] == COST_ORDER

    all_ok = True

    print("=== Gate 1: fresh walk_forward + noise_benchmark (AMZN, JPM; all costs/lookbacks) ===")
    for asset in ["AMZN", "JPM"]:
        bars, dates = bt.load_ticker(asset)
        closes = bars.closes_array()
        labels = vol_blocks(closes, N_BLOCKS, WINDOW)
        runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
        lbls = [lab for lab, _, _ in runs]
        for cost in COST_ORDER:
            for lb in LOOKBACKS:
                medians, nulls = [], []
                nfolds = None
                for lab, s, e in runs:
                    m, n, nf = segment_result(asset, s, e, lb, cost)
                    medians.append(round(m, 3))
                    nulls.append(round(n, 3))
                    nfolds = nf
                pub = art["per_asset"][asset][cost][str(lb)]
                pub_medians = [round(v, 3) for v in pub["medians"]]
                pub_nulls = [round(v, 3) for v in pub["null_medians"]]
                status = ("MATCH"
                          if medians == pub_medians
                          and nulls == pub_nulls
                          and lbls == pub["segments"]
                          else "MISMATCH")
                if status != "MATCH":
                    all_ok = False
                print("  {}: {} lookback {} segments={} -> {}".format(
                    asset, cost, lb, lbls, status))
                if status != "MATCH":
                    print("    medians recomputed {} vs published {}".format(medians, pub_medians))
                    print("    nulls  recomputed {} vs published {}".format(nulls, pub_nulls))

    print("\n=== Gate 2: zero-cost column cross-consistency vs momentum_lookback_sweep_results.json ===")
    sweep = load_artifact(SWEEP_ARTIFACT)
    sweep_lp = sweep["universe"]["per_asset"]
    cmismatch = False
    for ticker in sweep_lp:
        pub5 = sweep_lp[ticker]
        zc = art["per_asset"][ticker]["C0_zero_cost"]
        for lb in LOOKBACKS:
            sw_med = zc["lookback_medians"][str(lb)]
            sw_null = zc["lookback_null_medians"][str(lb)]
            ref_med = pub5["lookback_medians"][str(lb)]
            ref_null = pub5["lookback_null_medians"][str(lb)]
            status = "MATCH" if (sw_med == ref_med and sw_null == ref_null) else "MISMATCH"
            if status != "MATCH":
                cmismatch = True
                all_ok = False
            if status != "MATCH" or lb == 5:
                print("  {} lookback {}: medians {} vs {} | nulls {} vs {} -> {}".format(
                    ticker, lb, sw_med, ref_med, sw_null, ref_null, status))
        # verdict at each lookback must also match the reference where present
        ref_verdicts = {str(lb): verdict(pub5["lookback_medians"][str(lb)],
                                         pub5["lookback_null_medians"][str(lb)])
                        for lb in LOOKBACKS}
        for lb in LOOKBACKS:
            zv = verdict(zc["lookback_medians"][str(lb)],
                         zc["lookback_null_medians"][str(lb)])
            if zv != ref_verdicts[str(lb)]:
                cmismatch = True
                all_ok = False
                print("  {} lookback {} verdict {} vs ref {} -> MISMATCH".format(
                    ticker, lb, zv, ref_verdicts[str(lb)]))
    if not cmismatch:
        print("  all 10 tickers x 3 lookbacks cross-checked -> MATCH")

    print("\n=== Gate 3: per-cost robustness verdict reproducibility ===")
    rmismatch = False
    for ticker in art["universe"]["ticker_order"]:
        for cost in COST_ORDER:
            prof = art["per_asset"][ticker][cost]
            edge_counts = {"EDGE": 0, "LOSS": 0, "NO_EDGE": 0}
            for lb in LOOKBACKS:
                sr = {
                    "medians": [round(v, 3) for v in prof["lookback_medians"][str(lb)]],
                    "verdict": verdict(prof["lookback_medians"][str(lb)],
                                       prof["lookback_null_medians"][str(lb)]),
                }
                edge_counts[edge_or_not(sr)] += 1
            robust = "COST_ROBUST" if edge_counts["EDGE"] >= 2 else "COST_FRAGILE"
            status = "MATCH" if robust == prof["robustness_verdict"] else "MISMATCH"
            if status != "MATCH":
                rmismatch = True
                all_ok = False
            if cost == "C1_realistic" or status != "MATCH":
                print("  {} {}: edge_counts={} -> {} vs published {} -> {}".format(
                    ticker, cost, edge_counts, robust, prof["robustness_verdict"], status))

    print("\nDeterminism: recomputing AMZN C1 lookback=5 medians twice.")
    bars, dates = bt.load_ticker("AMZN")
    closes = bars.closes_array()
    labels = vol_blocks(closes, N_BLOCKS, WINDOW)
    runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
    m1 = [round(segment_result("AMZN", s, e, 5, "C1_realistic")[0], 3)
          for lab, s, e in runs]
    m2 = [round(segment_result("AMZN", s, e, 5, "C1_realistic")[0], 3)
          for lab, s, e in runs]
    print("  AMZN C1 lookback 5 r1: {}; r2: {} -> {}".format(
        m1, m2, "identical" if m1 == m2 else "DIFFERENT"))
    assert m1 == m2, "verification path not deterministic"

    print()
    if all_ok:
        print("All independent recomputations MATCH the check artifact, the "
              "zero-cost column cross-checks against "
              "momentum_lookback_sweep_results.json, and per-cost robustness "
              "verdicts reproduce.")
    else:
        print("MISMATCH FOUND: the check artifact does not reproduce via the "
              "independent path. Investigate before recording results.")
        sys.exit(1)
    print("NOTE: research/simulation only. No live trading or production "
          "execution. Momentum cost-sensitivity independent verification: "
          "exploratory simulation.")


if __name__ == "__main__":
    main()