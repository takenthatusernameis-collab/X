"""Independent verification of `research/checks/momentum_vol_gate.py`.

Gates:
1. Fresh recomputation of all 10 tickers via a separate implementation path
   (re-implemented volatility_blocks, segment reconstruction, gated momentum
   signals, and walk_forward + noise_benchmark directly -- no call to
   stress_segments / vol_gated_momentum_signals). Candidate and null
   medians must MATCH the artifact (rounded to 3dp).
2. Leakage / past-only probe: perturbing closes AFTER bar t must not change
   the gated signal at bar t (strict-past gate uses closes[:t] only).
3. Verdict regeneration: per-asset EDGE/NO_EDGE classes, the predeclared
   GATE_RETAINED/GATE_UNSUPPORTED rule, and baseline-anchor consistency
   (regenerated baseline EDGE set from momentum_results.json) are re-derived
   and must MATCH the artifact.
4. Determinism: AMZN gated medians recomputed twice identically.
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
VOL_WINDOW = 60
VOL_THRESHOLD = 0.25
TRAIN, TEST, WARM, OVERLAP = 252, 84, 60, 60
WINDOW = 60
N_BLOCKS = 4
MIN_SEGMENT_BARS = 400
BASELINE_EDGE_ASSETS = ("AAPL", "MSFT", "GOOGL", "AMZN", "META", "TSLA")
ARTIFACT = Path.cwd() / "state" / "check_artifacts" / "momentum_vol_gate_results.json"
BASELINE_ARTIFACT = Path.cwd() / "state" / "check_artifacts" / "momentum_results.json"
REGIME_VERDICT_TOL = 0.05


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


def gated_momentum_signals(closes, lookback, vol_window, vol_threshold):
    """Fresh implementation of the gated momentum signal (independent path)."""
    n = len(closes)
    out = [bt.Signal(date=i + 1, weight=0.0) for i in range(n)]
    lookback = int(lookback)
    vol_window = int(vol_window)
    threshold = float(vol_threshold)
    for i in range(max(lookback, vol_window), n):
        rets = np.diff(np.log(closes[i - vol_window - 1 : i]))
        rv = float(np.std(rets, ddof=1)) * np.sqrt(252.0)
        if rv >= threshold:
            continue
        ret = float(np.mean(np.log(closes[i - lookback + 1 : i + 1])))
        out[i] = bt.Signal(date=i + 1, weight=1.0 if ret > 0 else -1.0)
    return out


PARAM_GRID = [{"lookback": LOOKBACK, "vol_window": VOL_WINDOW,
               "vol_threshold": VOL_THRESHOLD}]


def segment_result(ticker, s, e):
    """Fresh walk_forward + noise_benchmark result for one segment cell."""
    bars, dates = bt.load_ticker(ticker)
    closes = bars.closes_array()
    seg_bars = list(bars)[s:e]
    sig = gated_momentum_signals(closes, LOOKBACK, VOL_WINDOW, VOL_THRESHOLD)
    seg_signals = sig[s:e]
    res = bt.walk_forward(
        seg_bars, seg_signals, train_window=TRAIN, test_window=TEST,
        warmup=WARM, overlap_window=OVERLAP, cfg=bt.BacktestConfig())
    cand_log = np.array([np.log1p(np.clip(f.metrics["total_return"], -1.0 + 1e-12, None))
                         for f in res.folds], dtype=np.float64)
    noise = noise_benchmark(
        bars=seg_bars,
        param_grid=PARAM_GRID,
        train_window=TRAIN, test_window=TEST,
        warmup=0, overlap_window=0,
        cfg=bt.BacktestConfig(),
        periods_per_year=252)
    return float(np.median(cand_log)), float(noise.baseline_median_log_return), len(res.folds)


def load_artifact(path):
    with open(path) as f:
        return json.load(f)


def regime_verdict(medians, null_medians):
    cand_disp = float(np.std(np.array(medians)))
    null_disp = float(np.std(np.array(null_medians)))
    if all(abs(m) <= REGIME_VERDICT_TOL for m in medians):
        return "CONSISTENT_WITH_NOISE"
    if cand_disp > 2.0 * null_disp:
        return "REGIME_DEPENDENT"
    if all(m < 0 for m in medians):
        return "REGIME_STABLE_LOSS"
    return "REGIME_STABLE"


def asset_class(medians, verdict):
    if verdict == "REGIME_STABLE" and all(m > 0 for m in medians):
        return "EDGE"
    if verdict == "REGIME_STABLE_LOSS":
        return "LOSS"
    return "NO_EDGE"


def main():
    np.random.seed(42)
    art = load_artifact(ARTIFACT)
    assert art["dataset_id"] == DATASET_ID
    assert art["lookback"] == LOOKBACK
    assert art["vol_window"] == VOL_WINDOW
    assert art["vol_threshold"] == VOL_THRESHOLD

    all_ok = True

    print("=== Gate 1: fresh walk_forward + noise_benchmark (all 10 tickers) ===")
    for ticker in art["universe"]["ticker_order"]:
        bars, dates = bt.load_ticker(ticker)
        closes = bars.closes_array()
        labels = vol_blocks(closes, N_BLOCKS, WINDOW)
        runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
        lbls = [lab for lab, _, _ in runs]
        medians, nulls = [], []
        for lab, s, e in runs:
            m, n, nf = segment_result(ticker, s, e)
            medians.append(round(m, 3))
            nulls.append(round(n, 3))
        pub = art["per_asset"][ticker]
        status = ("MATCH"
                  if medians == pub["medians"] and nulls == pub["null_medians"]
                  and lbls == pub["segments"]
                  else "MISMATCH")
        if status != "MATCH":
            all_ok = False
            print(f"  {ticker} -> {status}")
            print(f"    cand recomputed {medians} vs published {pub['medians']}")
            print(f"    null recomputed {nulls} vs published {pub['null_medians']}")
            print(f"    segs recomputed {lbls} vs published {pub['segments']}")
        else:
            print(f"  {ticker} segments={lbls} medians={medians} -> MATCH")

    print("\n=== Gate 2: past-only probe (future perturbation must not alter signal) ===")
    bars, dates = bt.load_ticker("AMZN")
    closes = bars.closes_array().copy()
    t_probe = len(closes) // 2
    sigs_ref = gated_momentum_signals(closes, LOOKBACK, VOL_WINDOW, VOL_THRESHOLD)
    perturbed = closes.copy()
    perturbed[t_probe + 1:] *= 1.5  # shock strictly after bar t_probe
    sigs_pert = gated_momentum_signals(perturbed, LOOKBACK, VOL_WINDOW, VOL_THRESHOLD)
    # Signal at bar i uses closes[:i] plus the lookback window ending at i;
    # bars i <= t_probe must be identical under a post-t_probe perturbation.
    probe_ok = all(sigs_ref[i].weight == sigs_pert[i].weight
                   for i in range(0, t_probe + 1))
    print(f"  AMZN probe bar {t_probe}: signals[0..{t_probe}] identical after "
          f"post-bar shock -> {'PASS' if probe_ok else 'FAIL'}")
    if not probe_ok:
        all_ok = False

    print("\n=== Gate 3: verdict regeneration + baseline anchor ===")
    regen_classes = {}
    for ticker in art["universe"]["ticker_order"]:
        pub = art["per_asset"][ticker]
        regen_v = regime_verdict(pub["medians"], pub["null_medians"])
        regen_c = asset_class(pub["medians"], regen_v)
        regen_classes[ticker] = regen_c
        v_ok = regen_v == pub["verdict"]
        c_ok = regen_c == pub["class"]
        if not (v_ok and c_ok):
            all_ok = False
        print(f"  {ticker}: regen verdict {regen_v} vs published {pub['verdict']} "
              f"({'MATCH' if v_ok else 'MISMATCH'}); class {regen_c} vs {pub['class']} "
              f"({'MATCH' if c_ok else 'MISMATCH'})")
    regen_edge = sorted(t for t, c in regen_classes.items() if c == "EDGE")
    pub_edge = art["universe"]["edge_assets"]
    edge_ok = regen_edge == pub_edge
    if not edge_ok:
        all_ok = False
    print(f"  regenerated EDGE {regen_edge} vs published {pub_edge} -> "
          f"{'MATCH' if edge_ok else 'MISMATCH'}")

    baseline_art = load_artifact(BASELINE_ARTIFACT)
    regen_baseline_edge = sorted(
        t for t, r in baseline_art["universe"]["per_asset"].items()
        if r["verdict"] == "REGIME_STABLE" and all(m > 0 for m in r["medians"]))
    base_ok = regen_baseline_edge == sorted(BASELINE_EDGE_ASSETS)
    if not base_ok:
        all_ok = False
    print(f"  baseline EDGE regenerated {regen_baseline_edge} vs expected "
          f"{list(BASELINE_EDGE_ASSETS)} -> {'MATCH' if base_ok else 'MISMATCH'}")

    retained = all(t in regen_edge for t in BASELINE_EDGE_ASSETS)
    regen_class = "GATE_RETAINED" if (len(regen_edge) >= 7 and retained) else "GATE_UNSUPPORTED"
    pub_class = art["universe"]["gate_classification"]
    class_ok = regen_class == pub_class
    if not class_ok:
        all_ok = False
    print(f"  regenerated gate classification {regen_class} "
          f"(edge={len(regen_edge)}, retained={retained}) vs published {pub_class} "
          f"-> {'MATCH' if class_ok else 'MISMATCH'}")

    print("\nDeterminism: recomputing AMZN gated medians twice.")
    bars, dates = bt.load_ticker("AMZN")
    closes = bars.closes_array()
    labels = vol_blocks(closes, N_BLOCKS, WINDOW)
    runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
    m1 = [round(segment_result("AMZN", s, e)[0], 3) for lab, s, e in runs]
    m2 = [round(segment_result("AMZN", s, e)[0], 3) for lab, s, e in runs]
    print("  AMZN r1: {}; r2: {} -> {}".format(m1, m2,
          "identical" if m1 == m2 else "DIFFERENT"))
    assert m1 == m2, "verification path not deterministic"

    print()
    if all_ok:
        print("All independent recomputations MATCH the check artifact; the "
              "past-only probe passes and verdicts reproduce under the "
              "predeclared improvement rule.")
    else:
        print("MISMATCH FOUND: the check artifact does not reproduce via the "
              "independent path. Investigate before recording results.")
        sys.exit(1)
    print("NOTE: research/simulation only. No live trading or production "
          "execution. Volatility-gated momentum independent verification: "
          "exploratory simulation.")


if __name__ == "__main__":
    main()
