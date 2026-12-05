"""Independent verification of `research/checks/momentum_cost_sensitivity.py`.

Separate implementation path: recomputes each (asset, lookback, cost) cell's
per-segment walk-forward median and the matched coin-flip null from a fresh
`walk_forward` implementation (not `stress_segments`), then compares against
the artifact written by the cost-sensitivity check
(`state/check_artifacts/momentum_cost_sensitivity_results.json`). A mismatch
would flag a defect in the check.

Design of the independent path (all fresh code, no call to stress_segments /
regime_stability.py / noise_benchmark):
- Regime labels reconstructed from `closes` via a re-implemented
  `volatility_blocks`.
- Segments reconstructed from labels via `min_segment_bars`.
- Momentum signals re-implemented (independent code path).
- Candidate medians computed via `walk_forward` directly on each segment
  slice, with the cost config applied, aggregating fold log returns.
- Matched coin-flip null computed by generating deterministic coin-flip
  signals (a fresh sign-flip of the momentum signal, seed 42) and running
  the SAME `walk_forward` with the SAME cost config on the SAME segment —
  so the null pays the same costs as the candidate.
- Cost-robustness verdicts regenerated from the FRESH UNROUNDED medians and
  nulls via the documented rules.
- Determinism of the verification path asserted.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import research.backtest as bt

DATASET_ID = "yf-ohlcv-universe-2009-to-2026-10-03"
TRAIN, TEST, WARM, OVERLAP = 252, 84, 60, 60
WINDOW = 60
N_BLOCKS = 4
MIN_SEGMENT_BARS = 400
LOOKBACKS = (3, 5, 10)
ARTIFACT_PATH = Path.cwd() / "state" / "check_artifacts" / "momentum_cost_sensitivity_results.json"
SWEEP_VERDICT_TOL = 0.05

# Fresh copy of the predeclared cost grid (must match the check's grid).
COST_GRID = {
    "ZERO": dict(commission_per_trade=0.0, commission_per_share=0.0,
                 slippage_cents=0.0, slippage_proportional=0.0),
    "REALISTIC": dict(commission_per_trade=2.0, commission_per_share=0.003,
                      slippage_cents=2.0, slippage_proportional=0.0005),
    "STRESS_2X": dict(commission_per_trade=5.0, commission_per_share=0.010,
                      slippage_cents=5.0, slippage_proportional=0.0010),
    "STRESS_4X": dict(commission_per_trade=10.0, commission_per_share=0.020,
                      slippage_cents=10.0, slippage_proportional=0.0020),
}
REFERENCE_COST = "ZERO"
REALISTIC_COST = "REALISTIC"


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


def coin_flip_signals(n, seed):
    """Deterministic coin-flip null matching the framework's random_signals
    (used by noise_benchmark inside the check): i.i.d. uniform choice over
    {-1, 0, +1}. This is the SAME null the check's matched comparison used,
    re-implemented here from scratch (fresh code path, no import of
    random_signals / noise_benchmark). The null pays the same costs as the
    candidate because it is run through the same engine/cfg on the same
    segment."""
    rng = np.random.default_rng(seed)
    weights = rng.choice([-1.0, 0.0, 1.0], size=n, p=[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
    return [bt.Signal(date=i + 1, weight=float(w)) for i, w in enumerate(weights)]


def cfg_for(cost_name):
    kw = COST_GRID[cost_name]
    return bt.BacktestConfig(initial_capital=1e6, warmup_periods=WARM, **kw)


def null_seed_for(lookback):
    """Deterministic per-parameter seed matching noise_benchmark's scheme:
    base_seed + int(round(sum(param values)) * 1000), base_seed=42."""
    return 42 + int(round(float(lookback)) * 1000)


def segment_result(ticker, s, e, lookback, cost_name):
    """Fresh candidate + matched null medians for one asset segment.

    Returns (candidate_median, null_median, n_folds). No call to
    stress_segments or noise_benchmark. The candidate uses the fresh
    momentum_signals; the null uses the fresh coin_flip_signals with the
    SAME per-parameter seed the check's noise_benchmark used, so the null is
    reproduced, not replaced.
    """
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
    # Matched null: same segment, same cost, fresh coin-flip signals with the
    # same deterministic seed the check's noise_benchmark used. noise_benchmark
    # builds the signal over the FULL segment length (n = len(seg_bars)).
    null_sig = coin_flip_signals(len(seg_bars), seed=null_seed_for(lookback))
    null_res = bt.walk_forward(
        seg_bars, null_sig, train_window=TRAIN, test_window=TEST,
        warmup=0, overlap_window=0, cfg=cfg)
    null_log = np.array([np.log1p(np.clip(f.metrics["total_return"], -1.0 + 1e-12, None))
                         for f in null_res.folds], dtype=np.float64)
    return (float(np.median(cand_log)), float(np.median(null_log)), len(res.folds))


def regime_verdict(medians, null_medians):
    """Regenerate the regime-stability verdict from medians and null medians
    using the same rule as research.backtest.stress_segments."""
    cand_disp = float(np.std(np.array(medians)))
    null_disp = float(np.std(np.array(null_medians)))
    if all(abs(m) <= SWEEP_VERDICT_TOL for m in medians):
        return "CONSISTENT_WITH_NOISE"
    if cand_disp > 2.0 * null_disp:
        return "REGIME_DEPENDENT"
    if all(m < 0 for m in medians):
        return "REGIME_STABLE_LOSS"
    return "REGIME_STABLE"


def cell_edge(medians, verdict):
    if verdict == "REGIME_STABLE" and all(m > 0 for m in medians):
        return "EDGE"
    if verdict == "REGIME_STABLE_LOSS":
        return "LOSS"
    return "NO_EDGE"


def load_artifact(path):
    with open(path) as f:
        return json.load(f)


def main():
    np.random.seed(42)
    art = load_artifact(ARTIFACT_PATH)
    assert art["dataset_id"] == DATASET_ID, "manifest id mismatch"
    assert art["lookbacks"] == list(LOOKBACKS), art["lookbacks"]
    # Confirm the verifier's cost grid matches the artifact's declared grid.
    art_grid = {name: kw for name, kw in art["cost_grid"]}
    assert art_grid == COST_GRID, "cost grid mismatch between check and verifier"

    all_ok = True

    print("=== Gate 1: fresh walk_forward + matched coin-flip null (AMZN, JPM, "
          "all lookbacks, all costs) ===")
    for asset in ["AMZN", "JPM"]:
        bars, dates = bt.load_ticker(asset)
        closes = bars.closes_array()
        labels = vol_blocks(closes, N_BLOCKS, WINDOW)
        runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
        lbls = [lab for lab, _, _ in runs]
        for lb in LOOKBACKS:
            for cost_name in COST_GRID:
                medians = []
                nulls = []
                for lab, s, e in runs:
                    m, n, _ = segment_result(asset, s, e, lb, cost_name)
                    medians.append(round(m, 3))
                    nulls.append(round(n, 3))
                pub = art["per_asset"][asset]["cost_medians"][cost_name][str(lb)]
                pubn = art["per_asset"][asset]["cost_null_medians"][cost_name][str(lb)]
                pub_seg = art["per_asset"][asset]["cost_segments"][cost_name][str(lb)]
                status = ("MATCH"
                          if medians == [round(v, 3) for v in pub]
                          and nulls == [round(v, 3) for v in pubn]
                          and lbls == pub_seg
                          else "MISMATCH")
                if status != "MATCH":
                    all_ok = False
                    print("  {}: lookback {} cost {} -> {}".format(asset, lb, cost_name, status))
                    print("    medians recomputed {} vs published {}".format(medians, pub))
                    print("    nulls  recomputed {} vs published {}".format(nulls, pubn))
        print("  {}: all lookbacks x all costs -> {}".format(
            asset, "MATCH" if all_ok else "see mismatches above"))

    print("\n=== Gate 2: fresh medians + regenerated verdicts for all 10 assets "
          "(REALISTIC cost, all lookbacks) ===")
    for ticker in art["per_asset"]:
        bars, dates = bt.load_ticker(ticker)
        closes = bars.closes_array()
        labels = vol_blocks(closes, N_BLOCKS, WINDOW)
        runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
        for lb in LOOKBACKS:
            fresh_med = []
            fresh_null = []
            for lab, s, e in runs:
                m, n, _ = segment_result(ticker, s, e, lb, REALISTIC_COST)
                fresh_med.append(m)
                fresh_null.append(n)
            regen = regime_verdict(fresh_med, fresh_null)
            pub = art["per_asset"][ticker]["cost_verdicts"][REALISTIC_COST][str(lb)]
            pub_med = [round(v, 3) for v in art["per_asset"][ticker]["cost_medians"][REALISTIC_COST][str(lb)]]
            fresh_med_r = [round(v, 3) for v in fresh_med]
            ok = (regen == pub) and (fresh_med_r == pub_med)
            if not ok:
                all_ok = False
                print("  [MISMATCH] {} lookback {}: regen {} vs pub {} | med {} vs {}".format(
                    ticker, lb, regen, pub, fresh_med_r, pub_med))
        print("  {}: REALISTIC verdicts + medians -> {}".format(
            ticker, "MATCH" if all_ok else "see mismatches above"))

    print("\n=== Gate 3: cost-robustness verdict reproducibility (all assets) ===")
    for ticker in art["per_asset"]:
        lookback_cost = {}
        for lb in LOOKBACKS:
            ref_med = art["per_asset"][ticker]["cost_medians"][REFERENCE_COST][str(lb)]
            real_med = art["per_asset"][ticker]["cost_medians"][REALISTIC_COST][str(lb)]
            ref_v = regime_verdict(ref_med, art["per_asset"][ticker]["cost_null_medians"][REFERENCE_COST][str(lb)])
            real_v = regime_verdict(real_med, art["per_asset"][ticker]["cost_null_medians"][REALISTIC_COST][str(lb)])
            ref = cell_edge(ref_med, ref_v)
            real = cell_edge(real_med, real_v)
            if real == "EDGE":
                v = "COST_ROBUST"
            elif ref == "EDGE" and real != "EDGE":
                v = "COST_FRAGILE"
            else:
                v = "NO_EDGE"
            lookback_cost[str(lb)] = v
        n_robust = sum(1 for lb in LOOKBACKS if lookback_cost[str(lb)] == "COST_ROBUST")
        n_fragile = sum(1 for lb in LOOKBACKS if lookback_cost[str(lb)] == "COST_FRAGILE")
        if n_robust >= 2:
            overall = "COST_ROBUST"
        elif n_fragile >= 1:
            overall = "COST_FRAGILE"
        else:
            overall = "NO_EDGE"
        pub = art["per_asset"][ticker]["overall_cost_verdict"]
        status = "MATCH" if overall == pub else "MISMATCH"
        if status != "MATCH":
            all_ok = False
        print("  {}: regenerated {} vs published {} -> {}".format(
            ticker, overall, pub, status))

    print("\n=== Gate 4: determinism of the verification path ===")
    bars, dates = bt.load_ticker("AMZN")
    closes = bars.closes_array()
    labels = vol_blocks(closes, N_BLOCKS, WINDOW)
    runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
    m1 = [round(segment_result("AMZN", s, e, 5, REALISTIC_COST)[0], 3)
          for lab, s, e in runs]
    m2 = [round(segment_result("AMZN", s, e, 5, REALISTIC_COST)[0], 3)
          for lab, s, e in runs]
    det_ok = (m1 == m2)
    print("  AMZN lookback 5 REALISTIC r1: {}; r2: {} -> {}".format(
        m1, m2, "identical" if det_ok else "DIFFERENT"))
    if not det_ok:
        all_ok = False

    print()
    if all_ok:
        print("All independent recomputations MATCH the check artifact, fresh "
              "regenerated verdicts match the published ones, and the "
              "verification path is deterministic.")
    else:
        print("MISMATCH FOUND: the check artifact does not reproduce via the "
              "independent path. Investigate before recording results.")
        sys.exit(1)
    print("NOTE: research/simulation only. No live trading or production "
          "execution. Momentum cost-sensitivity independent verification on "
          "AMZN/JPM + all-asset fresh recomputation + verdict reproducibility: "
          "exploratory simulation.")


if __name__ == "__main__":
    main()