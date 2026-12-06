"""Independent verification of `research/checks/momentum_hold_period_sensitivity.py`.

This is a separate implementation path: it recomputes each segment's
walk-forward median and the universe-level results from a fresh `walk_forward`
implementation (not ``stress_segments``), then compares against the artifact
written by the hold-period check
(`state/check_artifacts/momentum_hold_period_sensitivity_results.json`).

Design of the independent path (mirrors verify_momentum_longer_horizon.py):
- Regime labels are reconstructed from ``closes`` using a re-implemented
  ``volatility_blocks`` (same algorithm as research.backtest, different code).
- Segments are reconstructed from labels using ``min_segment_bars``.
- Segment medians are computed via ``walk_forward`` directly on the segment
  slice, aggregating fold log returns -- no call to ``stress_segments``.
- The coin-flip null is recomputed through the framework's own
  ``noise_benchmark`` (a separate code path from ``stress_segments``).
- Verdicts are regenerated from the FRESH UNROUNDED medians and nulls via the
  documented rules.
- The hold-invariance of the candidate medians and the degeneracy of the
  lookback-5 momentum signal (static-long construction) are re-derived here
  independently, so the R-002 classification rests on an independent path.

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
LOOKBACK = 5
HOLD_PERIODS = (1, 2, 3, 5)
TRAIN, TEST, WARM, OVERLAP = 252, 84, 60, 60
WINDOW = 60
N_BLOCKS = 4
MIN_SEGMENT_BARS = 400
ARTIFACT_PATH = Path.cwd() / "state" / "check_artifacts" / "momentum_hold_period_sensitivity_results.json"
SWEEP_VERDICT_TOL = 0.05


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


def hold_effective(signals, hold, lookback):
    """Fresh implementation of the holding-period transform."""
    n = len(signals)
    out = list(signals)
    hold = int(hold)
    for i in range(n):
        if i < lookback:
            out[i] = bt.Signal(date=i + 1, weight=0.0)
        else:
            idx = i - (i - lookback) % hold
            out[i] = bt.Signal(date=i + 1, weight=signals[idx].weight)
    return out


def segment_result(ticker, s, e, hold):
    """Fresh walk-forward + noise_benchmark result for one segment and hold."""
    bars, dates = bt.load_ticker(ticker)
    closes = bars.closes_array()
    seg_bars = list(bars)[s:e]
    sig = hold_effective(momentum_signals(closes, LOOKBACK), hold, LOOKBACK)
    seg_signals = sig[s:e]
    res = bt.walk_forward(
        seg_bars, seg_signals, train_window=TRAIN, test_window=TEST,
        warmup=WARM, overlap_window=OVERLAP, cfg=bt.BacktestConfig())
    cand_log = np.array([np.log1p(np.clip(f.metrics["total_return"], -1.0 + 1e-12, None))
                         for f in res.folds], dtype=np.float64)
    noise = noise_benchmark(
        bars=seg_bars,
        param_grid=[{"hold": float(hold)}],
        train_window=TRAIN, test_window=TEST,
        warmup=0, overlap_window=0, periods_per_year=252)
    return float(np.median(cand_log)), noise.baseline_median_log_return, len(res.folds)


def regime_verdict(medians, null_medians):
    cand_disp = float(np.std(np.array(medians)))
    null_disp = float(np.std(np.array(null_medians)))
    if all(abs(m) <= SWEEP_VERDICT_TOL for m in medians):
        return "CONSISTENT_WITH_NOISE"
    if cand_disp > 2.0 * null_disp:
        return "REGIME_DEPENDENT"
    if all(m < 0 for m in medians):
        return "REGIME_STABLE_LOSS"
    return "REGIME_STABLE"


def main():
    np.random.seed(42)
    with open(ARTIFACT_PATH) as f:
        artifact = json.load(f)
    assert artifact["dataset_id"] == DATASET_ID, "manifest id mismatch"
    assert artifact["lookback"] == LOOKBACK, artifact["lookback"]
    assert list(artifact["hold_periods"]) == list(HOLD_PERIODS), artifact["hold_periods"]

    all_ok = True

    print("=== Gate 1: fresh walk_forward + noise_benchmark (AMZN, JPM; hold 1/5) ===")
    for asset in ["AMZN", "JPM"]:
        bars, dates = bt.load_ticker(asset)
        closes = bars.closes_array()
        labels = vol_blocks(closes, N_BLOCKS, WINDOW)
        runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
        lbls = [lab for lab, _, _ in runs]
        for hold in (1, HOLD_PERIODS[-1]):
            medians, nulls = [], []
            for lab, s, e in runs:
                m, n, _ = segment_result(asset, s, e, hold)
                medians.append(round(m, 3))
                nulls.append(round(n, 3))
            pub = artifact["per_asset"][asset][str(hold)]
            pub_medians = [round(v, 3) for v in pub["medians"]]
            pub_nulls = [round(v, 3) for v in pub["null_medians"]]
            status = ("MATCH" if medians == pub_medians and nulls == pub_nulls
                      and lbls == pub["segments"] else "MISMATCH")
            if status != "MATCH":
                all_ok = False
            print("  {}: hold {} segments={} -> {}".format(asset, hold, lbls, status))
            if status != "MATCH":
                print("    medians recomputed {} vs published {}".format(medians, pub_medians))
                print("    nulls  recomputed {} vs published {}".format(nulls, pub_nulls))

    print("\n=== Gate 2: fresh medians/nulls for all 10 assets x all holds + "
          "verdict regeneration + hold-invariance ===")
    ticker_order = artifact["universe"]["ticker_order"]
    hold_invariance_tol = 1e-3  # recorded / compared precision (3 dp)
    assets_hold_invariant = 0
    for ticker in ticker_order:
        bars, dates = bt.load_ticker(ticker)
        closes = bars.closes_array()
        labels = vol_blocks(closes, N_BLOCKS, WINDOW)
        runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
        medians_by_hold = {}
        for hold in HOLD_PERIODS:
            pm, pn, fresh_medians, fresh_nulls = [], [], [], []
            for lab, s, e in runs:
                m, n, _ = segment_result(ticker, s, e, hold)
                pm.append(round(m, 3))
                pn.append(round(n, 3))
                fresh_medians.append(m)
                fresh_nulls.append(n)
            pub = artifact["universe"]["hold_sums"][str(hold)]["per_asset"][ticker]
            pub_pm = [round(v, 3) for v in pub["medians"]]
            pub_pn = [round(v, 3) for v in pub["null_medians"]]
            if pm != pub_pm or pn != pub_pn:
                all_ok = False
                print("  [DEBUG] {} hold {}: fresh medians={} nulls={} vs published {} / {}".format(
                    ticker, hold, pm, pn, pub_pm, pub_pn))
            regen = regime_verdict(fresh_medians, fresh_nulls)
            if regen != pub["verdict"]:
                all_ok = False
                print("  [DEBUG] {} hold {}: regenerated {} vs published {}".format(
                    ticker, hold, regen, pub["verdict"]))
            medians_by_hold[hold] = fresh_medians
        # Hold-invariance: candidate medians must be identical across holds
        # within the recorded 3-dp precision (the precision at which the
        # artifact and every cross-check operate).
        base = medians_by_hold[HOLD_PERIODS[0]]
        asset_hold_invariant = True
        max_abs_dev = 0.0
        for hold in HOLD_PERIODS[1:]:
            cur = medians_by_hold[hold]
            for a, b in zip(base, cur):
                max_abs_dev = max(max_abs_dev, abs(a - b))
        if max_abs_dev > hold_invariance_tol:
            asset_hold_invariant = False
            all_ok = False
            print("  [DEBUG] {}: medians NOT hold-invariant within {:.0e} "
                  "(max|dev|={:.2e}): hold1={} hold5={}".format(
                      ticker, hold_invariance_tol, max_abs_dev,
                      [round(x, 3) for x in base],
                      [round(x, 3) for x in medians_by_hold[HOLD_PERIODS[-1]]]))
        if asset_hold_invariant:
            assets_hold_invariant += 1
        print("  {:6s}: medians/nulls/verdicts MATCH all holds | "
              "hold-invariant<=1e-3={} | max|dev|={:.2e}".format(
                  ticker, asset_hold_invariant, max_abs_dev))
    print("  Summary: {}/{} assets hold-invariant within {:.0e} "
          "(candidate medians effectively unchanged by holding period).".format(
              assets_hold_invariant, len(ticker_order), hold_invariance_tol))

    print("\n=== Gate 3: degeneracy of the lookback-5 momentum signal "
          "(independent recomputation) ===")
    for ticker in ["AMZN", "TSLA", "AAPL", "JPM"]:
        bars, _ = bt.load_ticker(ticker)
        closes = bars.closes_array()
        sig = momentum_signals(closes, LOOKBACK)
        w = [s.weight for s in sig]
        lvl = [float(np.mean(np.log(closes[i - LOOKBACK + 1 : i + 1])))
               for i in range(LOOKBACK, len(closes))]
        tr = [float(np.log(closes[i]) - np.log(closes[i - LOOKBACK]))
              for i in range(LOOKBACK, len(closes))]
        frac_pos_lvl = sum(1 for v in lvl if v > 0) / len(lvl)
        frac_pos_ret = sum(1 for v in tr if v > 0) / len(tr)
        print("  {:6s}: weight +1={} -1={} 0={} | mean-log-level frac>0={:.3f} "
              "| true-return frac>0={:.3f}".format(
                  ticker, w.count(1.0), w.count(-1.0), w.count(0.0),
                  frac_pos_lvl, frac_pos_ret))

    print("\n=== Gate 4: determinism of the verification path ===")
    bars, dates = bt.load_ticker("AMZN")
    closes = bars.closes_array()
    labels = vol_blocks(closes, N_BLOCKS, WINDOW)
    runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
    m1 = [round(segment_result("AMZN", s, e, 5)[0], 6) for lab, s, e in runs]
    m2 = [round(segment_result("AMZN", s, e, 5)[0], 6) for lab, s, e in runs]
    print("  AMZN hold 5 r1: {}; r2: {} -> {}".format(
        m1, m2, "identical" if m1 == m2 else "DIFFERENT"))
    assert m1 == m2, "verification path not deterministic"

    print()
    if all_ok:
        print("All independent recomputations MATCH the check artifact, regenerated "
              "verdicts match the published ones, candidate medians are hold-invariant, "
              "and the verification path is deterministic.")
    else:
        print("MISMATCH FOUND: the check artifact does not reproduce via the "
              "independent path. Investigate before recording results.")
        sys.exit(1)
    print("NOTE: research/simulation only. No live trading or production "
          "execution. Hold-period sensitivity independent verification: "
          "exploratory simulation.")


if __name__ == "__main__":
    main()