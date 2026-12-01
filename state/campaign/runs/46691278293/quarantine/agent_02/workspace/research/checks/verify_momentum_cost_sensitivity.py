"""Independent verification of `research/checks/momentum_cost_sensitivity.py`.

Three verification gates, all on a separate implementation path from the check
(no call to ``stress_segments``):

1. Fresh recomputation of the AMZN/JPM medians and nulls for every lookback and
   every a-priori cost level, using re-implemented ``volatility_blocks``,
   segment reconstruction and momentum signals, ``walk_forward`` for the
   candidate, and the framework's own ``noise_benchmark`` (a different code path
   from ``stress_segments``) for the matched null. The SAME cost config is
   applied to candidate and null, so the comparison is cost-matched. Every
   per-asset / per-lookback / per-cost median, null and verdict is compared to
   the artifact.

2. Zero-cost cross-consistency gate: the ``zero`` cost column of this artifact
   is an independent rerun of the momentum class at zero cost, so it must match
   `momentum_lookback_sweep_results.json` exactly (medians, nulls, verdicts) for
   all 10 tickers and all lookbacks. A mismatch would flag a change in the
   zero-cost computation or a defect.

3. Reproducibility gate: the cost-robustness class and the
   ``signal_persists_high`` flag are re-derived from the artifact
   medians/verdicts via the documented a-priori rule, independently of the
   check's own classification code.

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
COST_NAMES = ("zero", "low_5bps", "mid_10bps", "high_20bps")
COST = {
    "zero": (0.0, 0.0),
    "low_5bps": (0.0005, 0.005),
    "mid_10bps": (0.001, 0.01),
    "high_20bps": (0.002, 0.02),
}
SWEEP_ARTIFACT = Path.cwd() / "state" / "check_artifacts" / "momentum_cost_sensitivity_results.json"
LOOKBACK_ARTIFACT = Path.cwd() / "state" / "check_artifacts" / "momentum_lookback_sweep_results.json"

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


def cfg_for(name):
    sp, cps = COST[name]
    return bt.BacktestConfig(initial_capital=1e6, slippage_proportional=sp,
                             commission_per_share=cps)


def segment_result(ticker, s, e, lookback, cost_name):
    """Fresh walk_forward + noise_benchmark for one asset segment, lookback and
    cost level. No call to stress_segments."""
    bars, dates = bt.load_ticker(ticker)
    closes = bars.closes_array()
    seg_bars = list(bars)[s:e]
    sig = momentum_signals(closes, lookback)
    seg_signals = sig[s:e]
    cfg = cfg_for(cost_name)
    res = bt.walk_forward(
        seg_bars, seg_signals, train_window=TRAIN, test_window=TEST,
        warmup=WARM, overlap_window=OVERLAP, cfg=cfg)
    cand_log = np.array([np.log1p(np.clip(f.metrics["total_return"], -1.0 + 1e-12, None))
                         for f in res.folds], dtype=np.float64)
    noise = noise_benchmark(
        bars=seg_bars,
        param_grid=[{"lookback": lookback}],
        train_window=TRAIN, test_window=TEST,
        warmup=0, overlap_window=0, cfg=cfg, periods_per_year=252)
    return float(np.median(cand_log)), noise.baseline_median_log_return, len(res.folds)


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


def edge_at(medians, null_medians):
    v = verdict(medians, null_medians)
    if v == "REGIME_STABLE" and all(m > 0 for m in medians):
        return "EDGE"
    if v == "REGIME_STABLE_LOSS":
        return "LOSS"
    return "NO_EDGE"


def cost_robustness(edge_by_level):
    order = {name: i for i, name in enumerate(COST_NAMES)}
    best = -1
    for name in COST_NAMES:
        if edge_by_level[name] == "EDGE":
            best = max(best, order[name])
    if best < 0:
        return "NO_EDGE"
    return {0: "COST_FRAGILE", 1: "COST_SENSITIVE", 2: "COST_MODERATE",
            3: "COST_ROBUST"}[best]


def main():
    np.random.seed(42)
    sweep = load_artifact(SWEEP_ARTIFACT)
    assert sweep["dataset_id"] == DATASET_ID
    assert sweep["lookbacks"] == list(LOOKBACKS)
    assert tuple(sweep["cost_names"]) == COST_NAMES

    all_ok = True

    print("=== Gate 1: fresh walk_forward + noise_benchmark (AMZN, JPM; all lookbacks x costs) ===")
    for asset in ["AMZN", "JPM"]:
        bars, dates = bt.load_ticker(asset)
        closes = bars.closes_array()
        labels = vol_blocks(closes, N_BLOCKS, WINDOW)
        runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
        lbls = [lab for lab, _, _ in runs]
        for lb in LOOKBACKS:
            for cost_name in COST_NAMES:
                medians, nulls = [], []
                nfolds = None
                for lab, s, e in runs:
                    m, n, nf = segment_result(asset, s, e, lb, cost_name)
                    medians.append(round(m, 3))
                    nulls.append(round(n, 3))
                    nfolds = nf
                pub = sweep["per_asset"][asset][str(lb)]["levels"][cost_name]
                pub_medians = [round(v, 3) for v in pub["medians"]]
                pub_nulls = [round(v, 3) for v in pub["null_medians"]]
                regen_v = verdict(medians, nulls)
                status = ("MATCH"
                          if medians == pub_medians
                          and nulls == pub_nulls
                          and lbls == pub["segments"]
                          and regen_v == pub["verdict"]
                          else "MISMATCH")
                if status != "MATCH":
                    all_ok = False
                    print("  {} lb={} cost={} -> {}".format(asset, lb, cost_name, status))
                    print("    medians recomputed {} vs published {}".format(medians, pub_medians))
                    print("    nulls  recomputed {} vs published {}".format(nulls, pub_nulls))
                    print("    verdict recomputed {} vs published {}".format(regen_v, pub["verdict"]))
        print("  {}: all lookback x cost columns checked".format(asset))

    print("\n=== Gate 2: zero-cost column cross-consistency vs momentum_lookback_sweep_results.json ===")
    lb_art = load_artifact(LOOKBACK_ARTIFACT)
    cmismatch = False
    for ticker in lb_art["universe"]["per_asset"]:
        for lb in LOOKBACKS:
            pub = lb_art["per_asset"][ticker][str(lb)]
            z = sweep["per_asset"][ticker][str(lb)]["levels"]["zero"]
            status = ("MATCH" if z["medians"] == pub["medians"]
                      and z["null_medians"] == pub["null_medians"]
                      and z["verdict"] == pub["verdict"]
                      else "MISMATCH")
            if status != "MATCH":
                cmismatch = True
                all_ok = False
                print("  {} lb={}: zero-cost medians {} vs {} | nulls {} vs {} | verdict {} vs {} -> {}".format(
                    ticker, lb, z["medians"], pub["medians"], z["null_medians"],
                    pub["null_medians"], z["verdict"], pub["verdict"], status))
    if not cmismatch:
        print("  all 10 tickers x 3 lookbacks zero-cost columns -> MATCH")

    print("\n=== Gate 3: cost-robustness + signal-persistence reproducibility ===")
    rmismatch = False
    for ticker in sweep["universe"]["ticker_order"]:
        for lb in LOOKBACKS:
            lv = sweep["per_asset"][ticker][str(lb)]["levels"]
            edge_by_level = {}
            for cost_name in COST_NAMES:
                edge_by_level[cost_name] = edge_at(lv[cost_name]["medians"],
                                                   lv[cost_name]["null_medians"])
            cls = cost_robustness(edge_by_level)
            gaps = [m - n for m, n in zip(lv["high_20bps"]["medians"],
                                          lv["high_20bps"]["null_medians"])]
            persists = sum(1 for g in gaps if g > 0) >= (len(gaps) + 1) // 2
            pub = sweep["per_asset"][ticker][str(lb)]
            status = "MATCH" if (cls == pub["cost_robustness"]
                                 and persists == pub["signal_persists_high"]
                                 and edge_by_level == pub["edge_by_level"]) else "MISMATCH"
            if status != "MATCH":
                rmismatch = True
                all_ok = False
                print("  {} lb={}: class {} vs {} | persists {} vs {} | edges {} vs {} -> {}".format(
                    ticker, lb, cls, pub["cost_robustness"], persists,
                    pub["signal_persists_high"], edge_by_level, pub["edge_by_level"], status))
    if not rmismatch:
        print("  all 10 tickers x 3 lookbacks classifications reproduce -> MATCH")

    print("\nDeterminism: recomputing AMZN lookback=5 high_20bps medians twice.")
    bars, dates = bt.load_ticker("AMZN")
    closes = bars.closes_array()
    labels = vol_blocks(closes, N_BLOCKS, WINDOW)
    runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
    m1 = [round(segment_result("AMZN", s, e, 5, "high_20bps")[0], 3) for lab, s, e in runs]
    m2 = [round(segment_result("AMZN", s, e, 5, "high_20bps")[0], 3) for lab, s, e in runs]
    det = m1 == m2
    print("  AMZN lb5 high_20bps r1: {}; r2: {} -> {}".format(
        m1, m2, "identical" if det else "DIFFERENT"))
    if not det:
        all_ok = False

    print()
    if all_ok:
        print("All independent recomputations MATCH the check artifact, the "
              "zero-cost column cross-checks against "
              "momentum_lookback_sweep_results.json, and the cost-robustness "
              "classifications reproduce.")
    else:
        print("MISMATCH FOUND: the check artifact does not reproduce via the "
              "independent path. Investigate before recording results.")
        sys.exit(1)
    print("NOTE: research/simulation only. No live trading or production "
          "execution. Momentum cost-sensitivity independent verification: "
          "exploratory simulation.")


if __name__ == "__main__":
    main()