"""Independent verification of `research/checks/momentum_hold_period_sensitivity.py`.

Three gates:
1. Fresh recomputation (AMZN, JPM x holds 1/2/3/5) via a separate
   implementation path: re-implemented `volatility_blocks`, segment
   reconstruction, momentum signals, and the hold-carry transform,
   aggregating fold log returns with `walk_forward`, with the coin-flip null
   recomputed through the framework's `noise_benchmark` on the same param
   grid as the check. No call to `stress_segments`. Every median/null/
   verdict compared to the artifact.
2. Cross-consistency: the hold=1 candidate segment medians must reproduce
   `momentum_results.json` universe medians for all 10 tickers (the admitted
   one-day-hold evidence). Verdicts are NOT cross-checked here: the check's
   null seed is keyed by its param dict ({"hold": h}) whereas momentum.py
   used ({"lookback": 5}), so verdict labels can legitimately differ while
   candidate medians reproduce exactly.
3. Classification re-derivation from the artifact (hold profiles, singular/
   stable asset lists, edge counts, universe classification) plus a
   hold-invariance diagnostic: per-asset candidate-median spread across the
   hold grid, reported (not a pass/fail gate) to distinguish magnitude
   invariance from verdict-label movement driven by null dispersion.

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
LOOKBACK = 5
HOLD_PERIODS = (1, 2, 3, 5)
ARTIFACT_PATH = Path.cwd() / "state" / "check_artifacts" / "momentum_hold_period_sensitivity_results.json"
MOMENTUM_PATH = Path.cwd() / "state" / "check_artifacts" / "momentum_results.json"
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
                float(np.std(np.log(closes[i - window:i]), ddof=1)) * np.sqrt(252.0))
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
        ret = float(np.mean(np.log(closes[i - lookback + 1:i + 1])))
        out[i] = bt.Signal(date=i + 1, weight=1.0 if ret > 0 else -1.0)
    return out


def hold_effective_signals(signals, hold, lookback=LOOKBACK):
    """Fresh implementation of the hold-carry transform (independent path)."""
    n = len(signals)
    out = list(signals)
    for i in range(n):
        if i < lookback:
            out[i] = bt.Signal(date=i + 1, weight=0.0)
        else:
            idx = i - (i - lookback) % hold
            out[i] = bt.Signal(date=i + 1, weight=signals[idx].weight)
    return out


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


def segment_result(ticker, s, e, hold):
    """Fresh-path walk-forward result for one segment/hold cell."""
    bars, dates = bt.load_ticker(ticker)
    closes = bars.closes_array()
    seg_bars = list(bars)[s:e]
    sig = hold_effective_signals(momentum_signals(closes, LOOKBACK), hold)
    seg_signals = sig[s:e]
    res = bt.walk_forward(
        seg_bars, seg_signals, train_window=TRAIN, test_window=TEST,
        warmup=WARM, overlap_window=OVERLAP, cfg=bt.BacktestConfig())
    cand_log = np.array([np.log1p(np.clip(f.metrics["total_return"], -1.0 + 1e-12, None))
                         for f in res.folds], dtype=np.float64)
    noise = noise_benchmark(
        bars=seg_bars,
        param_grid=[{"hold": hold}],
        train_window=TRAIN, test_window=TEST,
        warmup=0, overlap_window=0, periods_per_year=252)
    return float(np.median(cand_log)), float(noise.baseline_median_log_return), len(res.folds)


def load_artifact(path):
    with open(path) as f:
        return json.load(f)


def cell_is_edge(cell):
    return cell["verdict"] == "REGIME_STABLE" and all(v > 0 for v in cell["medians"])


def main():
    np.random.seed(42)
    art = load_artifact(ARTIFACT_PATH)
    assert art["dataset_id"] == DATASET_ID
    assert art["lookback"] == LOOKBACK
    assert art["hold_periods"] == list(HOLD_PERIODS)

    all_ok = True

    print("=== Gate 1: fresh walk_forward + noise_benchmark (AMZN, JPM; all holds) ===")
    for asset in ["AMZN", "JPM"]:
        bars, dates = bt.load_ticker(asset)
        closes = bars.closes_array()
        labels = vol_blocks(closes, N_BLOCKS, WINDOW)
        runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
        lbls = [lab for lab, _, _ in runs]
        for hold in HOLD_PERIODS:
            medians, nulls = [], []
            for lab, s, e in runs:
                mm, nn, _ = segment_result(asset, s, e, hold)
                medians.append(round(mm, 3))
                nulls.append(round(nn, 3))
            verdict = regime_verdict(medians, nulls)
            pub = art["per_asset"][asset][str(hold)]
            status = ("MATCH"
                      if medians == pub["medians"]
                      and nulls == pub["null_medians"]
                      and lbls == pub["segments"]
                      and verdict == pub["verdict"]
                      else "MISMATCH")
            if status != "MATCH":
                all_ok = False
            print("  {} hold={} segments={} -> {}".format(asset, hold, lbls, status))
            if status != "MATCH":
                print("    medians recomputed {} vs published {}".format(medians, pub["medians"]))
                print("    nulls  recomputed {} vs published {}".format(nulls, pub["null_medians"]))
                print("    verdict recomputed {} vs published {}".format(verdict, pub["verdict"]))

    print("\n=== Gate 2: hold=1 candidate medians vs momentum_results.json universe ===")
    mom = load_artifact(MOMENTUM_PATH)
    cmismatch = False
    for ticker in art["universe"]["ticker_order"]:
        pub1 = art["universe"]["hold_sums"]["1"]["per_asset"][ticker]
        ref = mom["universe"]["per_asset"][ticker]
        status = ("MATCH"
                  if pub1["medians"] == ref["medians"] and pub1["segments"] == ref["segments"]
                  else "MISMATCH")
        if status != "MATCH":
            cmismatch = True
            all_ok = False
            print("  {}: medians {} vs {} | segments {} vs {} -> {}".format(
                ticker, pub1["medians"], ref["medians"], pub1["segments"],
                ref["segments"], status))
    if not cmismatch:
        print("  all 10 tickers: hold=1 candidate medians + segments -> MATCH")

    print("\n=== Gate 3: classification re-derivation + hold-invariance diagnostic ===")
    edge_counts = {}
    profiles = {}
    for hold in HOLD_PERIODS:
        edge_counts[str(hold)] = sum(
            1 for t in art["universe"]["ticker_order"]
            if cell_is_edge(art["universe"]["hold_sums"][str(hold)]["per_asset"][t]))
    for ticker in art["universe"]["ticker_order"]:
        n_edge = sum(1 for hold in HOLD_PERIODS
                     if cell_is_edge(art["universe"]["hold_sums"][str(hold)]["per_asset"][ticker]))
        if n_edge == len(HOLD_PERIODS):
            profiles[ticker] = "STABLE_EDGE"
        elif n_edge == 1:
            profiles[ticker] = "SINGULAR"
        elif n_edge > 1:
            profiles[ticker] = "WEAKENS"
        else:
            profiles[ticker] = "NO_EDGE"
    stable = [t for t in art["universe"]["ticker_order"] if profiles[t] == "STABLE_EDGE"]
    singular = [t for t in art["universe"]["ticker_order"] if profiles[t] == "SINGULAR"]
    n_edge_at_h1 = edge_counts[str(HOLD_PERIODS[0])]
    n_edge_all = min(edge_counts.values())
    n_singular = len(singular)
    if n_edge_all >= 7 and n_singular == 0 and n_edge_at_h1 >= 7:
        effect_class = "HORIZON_STABLE"
    elif n_singular > 0:
        effect_class = "HORIZON_SINGULAR"
    elif n_edge_at_h1 == 0:
        effect_class = "HORIZON_DESTROYED"
    else:
        effect_class = "HORIZON_SENSITIVE"
    checks = [
        ("hold_profiles", profiles, art["universe"]["hold_profiles"]),
        ("edge_counts", edge_counts, art["universe"]["edge_counts"]),
        ("effect_classification", effect_class, art["universe"]["effect_classification"]),
        ("n_edge_at_h1", n_edge_at_h1, art["universe"]["n_edge_at_h1"]),
        ("n_edge_min_across_grid", n_edge_all, art["universe"]["n_edge_min_across_grid"]),
        ("stable_edge_assets", stable, art["universe"]["stable_edge_assets"]),
        ("singular_assets", singular, art["universe"]["singular_assets"]),
    ]
    for name, derived, published in checks:
        status = "MATCH" if derived == published else "MISMATCH"
        if status != "MATCH":
            all_ok = False
        print("  {}: re-derived {} vs published {} -> {}".format(name, derived, published, status))

    print("  Hold-invariance diagnostic (max |candidate median spread| across holds, per asset):")
    for ticker in art["universe"]["ticker_order"]:
        spreads = []
        n_seg = len(art["universe"]["hold_sums"]["1"]["per_asset"][ticker]["medians"])
        for j in range(n_seg):
            vals = [art["universe"]["hold_sums"][str(h)]["per_asset"][ticker]["medians"][j]
                    for h in HOLD_PERIODS]
            spreads.append(round(max(vals) - min(vals), 3))
        print("    {:6s} per-segment median spread across holds: {}".format(ticker, spreads))

    print("\nDeterminism: recomputing AMZN hold=3 medians twice.")
    bars, dates = bt.load_ticker("AMZN")
    closes = bars.closes_array()
    labels = vol_blocks(closes, N_BLOCKS, WINDOW)
    runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
    m1 = [round(segment_result("AMZN", s, e, 3)[0], 3) for lab, s, e in runs]
    m2 = [round(segment_result("AMZN", s, e, 3)[0], 3) for lab, s, e in runs]
    print("  AMZN hold=3 r1: {}; r2: {} -> {}".format(
        m1, m2, "identical" if m1 == m2 else "DIFFERENT"))
    assert m1 == m2, "verification path not deterministic"

    print()
    if all_ok:
        print("All independent recomputations MATCH the check artifact; hold=1 "
              "candidate medians reproduce the admitted momentum evidence; "
              "classification reproduces from the artifact.")
    else:
        print("MISMATCH FOUND: the check artifact does not reproduce via the "
              "independent path. Investigate before recording results.")
        sys.exit(1)
    print("NOTE: research/simulation only. No live trading or production "
          "execution. Momentum hold-period independent verification on "
          "AMZN/JPM + hold=1 cross-consistency vs momentum_results.json.")


if __name__ == "__main__":
    main()
