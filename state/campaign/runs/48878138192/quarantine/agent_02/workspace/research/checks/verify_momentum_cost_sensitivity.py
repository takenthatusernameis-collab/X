"""Independent verification of `research/checks/momentum_cost_sensitivity.py`.

Verification gates:

1. Fresh recomputation (AMZN/JPM): re-implemented `volatility_blocks`,
   segment reconstruction, and momentum signals, aggregating fold log returns
   with `walk_forward` under each of the predeclared cost configs. The
   coin-flip null is recomputed through the framework's `noise_benchmark`
   with the same cost config (a separate code path from `stress_segments`).
   Every per-asset, per-lookback, per-cost median is compared to the
   artifact.

2. Zero-cost cross-consistency: the zero-cost column of the cost artifact
   must match `momentum_lookback_sweep_results.json` exactly (medians, nulls,
   verdicts) for all 10 tickers and all lookbacks. This flags any change in
   the baseline computation.

3. Classification reproducibility: the COST_ROBUST / COST_SENSITIVE /
   COST_FRAGILE / NEVER_ROBUST classification is re-derived from the artifact
   medians via the predeclared rule, independently of the check's own
   classification code.

4. Determinism: AMZN lookback=5 medians recomputed twice under realistic
   costs must be identical.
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
SWEEP_VERDICT_TOL = 0.05
ARTIFACT_DIR = Path.cwd() / "state" / "check_artifacts"
COST_ARTIFACT = ARTIFACT_DIR / "momentum_cost_sensitivity_results.json"
BASELINE_ARTIFACT = ARTIFACT_DIR / "momentum_lookback_sweep_results.json"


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


def segment_result(ticker, s, e, train, test, warm, overlap, lookback, cfg):
    """Walk-forward result for one asset segment / lookback / cost config,
    computed with fresh components: volatility_blocks, segment slicing,
    momentum signals, walk_forward, and the framework noise_benchmark. No
    call to stress_segments."""
    bars, dates = bt.load_ticker(ticker)
    closes = bars.closes_array()
    seg_bars = list(bars)[s:e]
    sig = momentum_signals(closes, lookback)
    seg_signals = sig[s:e]
    res = bt.walk_forward(
        seg_bars, seg_signals, train_window=train, test_window=test,
        warmup=warm, overlap_window=overlap, cfg=cfg)
    cand_log = np.array([np.log1p(np.clip(f.metrics["total_return"], -1.0 + 1e-12, None))
                         for f in res.folds], dtype=np.float64)
    noise = noise_benchmark(
        bars=seg_bars,
        param_grid=[{"lookback": lookback}],
        train_window=train, test_window=test,
        warmup=0, overlap_window=0, periods_per_year=252, cfg=cfg)
    null_log = noise.baseline_median_log_return
    return (float(np.median(cand_log)), null_log, len(res.folds))


def verdict(medians, null_medians):
    cand_disp = float(np.std(np.array(medians)))
    null_disp = float(np.std(np.array(null_medians)))
    if all(abs(m) <= SWEEP_VERDICT_TOL for m in medians):
        return "CONSISTENT_WITH_NOISE"
    if cand_disp > 2.0 * null_disp:
        return "REGIME_DEPENDENT"
    if all(m < 0 for m in medians):
        return "REGIME_STABLE_LOSS"
    return "REGIME_STABLE"


def cell_edge(medians, null_medians):
    v = verdict(medians, null_medians)
    if v == "REGIME_STABLE" and all(m > 0 for m in medians):
        return "EDGE"
    if v == "REGIME_STABLE_LOSS":
        return "LOSS"
    return "NO_EDGE"


def load_artifact(path):
    with open(path) as f:
        return json.load(f)


def main():
    np.random.seed(42)
    art = load_artifact(COST_ARTIFACT)
    assert art["dataset_id"] == DATASET_ID
    assert art["lookbacks"] == list(LOOKBACKS)
    cost_grid = [(c["label"], c["multiplier"], c["kwargs"]) for c in art["cost_grid"]]
    cost_labels = [label for label, _, _ in cost_grid]
    cost_cfgs = {
        label: bt.BacktestConfig(initial_capital=1e6, **kwargs)
        for label, _, kwargs in cost_grid
    }

    all_ok = True

    print("=== Gate 1: fresh walk_forward + noise_benchmark (AMZN, JPM, all lookbacks x all costs) ===")
    for asset in ["AMZN", "JPM"]:
        bars, dates = bt.load_ticker(asset)
        closes = bars.closes_array()
        labels = vol_blocks(closes, N_BLOCKS, WINDOW)
        runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
        lbls = [lab for lab, _, _ in runs]
        mismatch = False
        for label in cost_labels:
            cfg = cost_cfgs[label]
            for lb in LOOKBACKS:
                medians = []
                nulls = []
                nfolds = None
                for lab, s, e in runs:
                    m, n, nf = segment_result(
                        asset, s, e, TRAIN, TEST, WARM, OVERLAP, lb, cfg)
                    medians.append(round(m, 3))
                    nulls.append(round(n, 3))
                    nfolds = nf
                pub = art["per_asset"][asset][label][str(lb)]
                pub_medians = [round(v, 3) for v in pub["medians"]]
                pub_nulls = [round(v, 3) for v in pub["null_medians"]]
                status = ("MATCH"
                          if medians == pub_medians
                          and nulls == pub_nulls
                          and lbls == pub["segments"]
                          else "MISMATCH")
                if status != "MATCH":
                    mismatch = True
                    all_ok = False
                print("  {}: cost={:<14s} lookback {} -> {}".format(
                    asset, label, lb, status))
                if status != "MATCH":
                    print("    medians recomputed {} vs published {}".format(
                        medians, pub_medians))
                    print("    nulls  recomputed {} vs published {}".format(
                        nulls, pub_nulls))
                    print("    segments recomputed {} vs {}".format(lbls, pub["segments"]))

    print("\n=== Gate 2: zero-cost cross-consistency vs momentum_lookback_sweep_results.json ===")
    baseline = load_artifact(BASELINE_ARTIFACT)
    cmismatch = False
    for ticker in art["universe"]["ticker_order"]:
        for lb in LOOKBACKS:
            pub = baseline["per_asset"][ticker][str(lb)]
            got = art["per_asset"][ticker]["zero"][str(lb)]
            status = "MATCH" if (got["medians"] == pub["medians"]
                                  and got["null_medians"] == pub["null_medians"]
                                  and got["verdict"] == pub["verdict"]) \
                else "MISMATCH"
            if status != "MATCH":
                cmismatch = True
                all_ok = False
                print("  {} lookback {}: cost-artifact {} vs sweep {} -> {}".format(
                    ticker, lb, (got["medians"], got["verdict"]),
                    (pub["medians"], pub["verdict"]), status))
    if not cmismatch:
        print("  all 10 tickers x 3 lookbacks cross-checked at zero cost -> MATCH")

    print("\n=== Gate 3: cost-robustness classification reproducibility ===")
    max_mult = {label: mult for label, mult, _ in cost_grid}
    rmismatch = False
    for ticker in art["universe"]["ticker_order"]:
        edges_by_cost = {}
        for label in cost_labels:
            edges = 0
            for lb in LOOKBACKS:
                cell = art["per_asset"][ticker][label][str(lb)]
                if cell_edge(cell["medians"], cell["null_medians"]) == "EDGE":
                    edges += 1
            edges_by_cost[label] = edges
        robust_levels = [l for l in cost_labels if edges_by_cost[l] >= 2]
        if "zero" not in robust_levels:
            cls = "NEVER_ROBUST"
            survival = None
        else:
            survival = max(max_mult[l] for l in robust_levels)
            if "4x_realistic" in robust_levels:
                cls = "COST_ROBUST"
            elif "realistic" in robust_levels:
                cls = "COST_SENSITIVE"
            else:
                cls = "COST_FRAGILE"
        published = art["classification"][ticker]
        status = "MATCH" if (cls == published["classification"]
                             and edges_by_cost == published["edges_by_cost"]
                             and robust_levels == published["robust_levels"]
                             and survival == published["survival_multiplier"]) \
            else "MISMATCH"
        if status != "MATCH":
            rmismatch = True
            all_ok = False
        print("  {}: edges_by_cost={} robust_levels={} survival={} -> {} vs published {} -> {}".format(
            ticker, edges_by_cost, robust_levels, survival, cls,
            published["classification"], status))
    if not rmismatch:
        print("  all 10 assets reproduce the published classification")

    print("\nDeterminism: recomputing AMZN lookback=5 medians twice (realistic costs).")
    bars, dates = bt.load_ticker("AMZN")
    closes = bars.closes_array()
    labels = vol_blocks(closes, N_BLOCKS, WINDOW)
    runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
    cfg_r = cost_cfgs["realistic"]
    m1 = [round(segment_result("AMZN", s, e, TRAIN, TEST, WARM, OVERLAP, 5, cfg_r)[0], 3)
          for lab, s, e in runs]
    m2 = [round(segment_result("AMZN", s, e, TRAIN, TEST, WARM, OVERLAP, 5, cfg_r)[0], 3)
          for lab, s, e in runs]
    print("  AMZN lookback 5 r1: {}; r2: {} -> {}".format(m1, m2,
          "identical" if m1 == m2 else "DIFFERENT"))
    assert m1 == m2, "verification path not deterministic"

    print()
    if all_ok:
        print("All independent recomputations MATCH the check artifact, the "
              "zero-cost column cross-checks against "
              "momentum_lookback_sweep_results.json, and the cost-robustness "
              "classification reproduces.")
    else:
        print("MISMATCH FOUND: the check artifact does not reproduce via the "
              "independent path. Investigate before recording results.")
        sys.exit(1)
    print("NOTE: research/simulation only. No live trading or production "
          "execution. Momentum cost-sensitivity independent verification on "
          "AMZN/JPM: exploratory simulation.")


if __name__ == "__main__":
    main()
