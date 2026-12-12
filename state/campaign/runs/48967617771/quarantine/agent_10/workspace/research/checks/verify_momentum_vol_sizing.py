"""Independent verification of `research/checks/momentum_vol_sizing.py`.

Gates:
1. Fresh recomputation of all 10 tickers via a separate implementation path
   (re-implemented volatility_blocks, segment reconstruction, vol-sized
   momentum signals, and walk_forward + noise_benchmark directly -- no call
   to stress_segments / vol_sized_momentum_signals). Candidate, null medians
   and sizing statistics must MATCH the artifact (rounded).
2. Leakage / past-only probe: perturbing closes AFTER bar t must not change
   the sized signal at bar t (strict-past vol uses closes[:t] only).
3. No-leverage audit: max |weight| <= 1.0 on every asset (artifact + fresh).
4. Verdict regeneration: per-asset EDGE/NO_EDGE classes, the predeclared
   SIZING_PRESERVED/SIZING_NOT_PRESERVED rule, and baseline-anchor
   consistency (regenerated 1x lb5 EDGE set from
   momentum_cost_sensitivity_results.json) are re-derived and must MATCH.
5. Determinism: AMZN sized medians recomputed twice identically.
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
VOL_TARGET = 0.15
TRAIN, TEST, WARM, OVERLAP = 252, 84, 60, 60
WINDOW = 60
N_BLOCKS = 4
MIN_SEGMENT_BARS = 400
BASE_COST = dict(
    commission_per_trade=2.0,
    commission_per_share=0.003,
    slippage_cents=2.0,
    slippage_proportional=0.0005,
)
COST_MULTIPLIER = 1.0
ARTIFACT = Path.cwd() / "state" / "check_artifacts" / "momentum_vol_sizing_results.json"
BASELINE_ARTIFACT = Path.cwd() / "state" / "check_artifacts" / "momentum_cost_sensitivity_results.json"
REGIME_VERDICT_TOL = 0.05


def cost_cfg(warm):
    m = float(COST_MULTIPLIER)
    return bt.BacktestConfig(
        initial_capital=1e6,
        warmup_periods=warm,
        commission_per_trade=BASE_COST["commission_per_trade"] * m,
        commission_per_share=BASE_COST["commission_per_share"] * m,
        slippage_cents=BASE_COST["slippage_cents"] * m,
        slippage_proportional=BASE_COST["slippage_proportional"] * m,
    )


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


def sized_momentum_signals(closes, lookback, vol_window, vol_target):
    """Fresh implementation of the vol-sized momentum signal (indep. path)."""
    n = len(closes)
    out = [bt.Signal(date=i + 1, weight=0.0) for i in range(n)]
    lookback = int(lookback)
    vol_window = int(vol_window)
    target = float(vol_target)
    for i in range(max(lookback, vol_window + 1), n):
        rets = np.diff(np.log(closes[i - vol_window - 1 : i]))
        rv = float(np.std(rets, ddof=1)) * np.sqrt(252.0)
        if not (rv > 0.0):
            continue
        size = min(1.0, target / rv)
        ret = float(np.mean(np.log(closes[i - lookback + 1 : i + 1])))
        out[i] = bt.Signal(date=i + 1, weight=size if ret > 0 else -size)
    return out


PARAM_GRID = [{"lookback": LOOKBACK, "vol_window": VOL_WINDOW,
               "vol_target": VOL_TARGET}]


def segment_result(ticker, s, e):
    """Fresh walk_forward + noise_benchmark result for one segment cell."""
    bars, dates = bt.load_ticker(ticker)
    closes = bars.closes_array()
    seg_bars = list(bars)[s:e]
    sig = sized_momentum_signals(closes, LOOKBACK, VOL_WINDOW, VOL_TARGET)
    seg_signals = sig[s:e]
    res = bt.walk_forward(
        seg_bars, seg_signals, train_window=TRAIN, test_window=TEST,
        warmup=WARM, overlap_window=OVERLAP, cfg=cost_cfg(WARM))
    cand_log = np.array([np.log1p(np.clip(f.metrics["total_return"], -1.0 + 1e-12, None))
                         for f in res.folds], dtype=np.float64)
    noise = noise_benchmark(
        bars=seg_bars,
        param_grid=PARAM_GRID,
        train_window=TRAIN, test_window=TEST,
        warmup=0, overlap_window=0,
        cfg=cost_cfg(0),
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
    assert art["vol_target"] == VOL_TARGET
    assert art["base_cost"] == BASE_COST
    assert art["cost_multiplier"] == COST_MULTIPLIER
    assert art["max_abs_weight"] == 1.0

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
        # Fresh sizing statistics (independent path).
        sig = sized_momentum_signals(closes, LOOKBACK, VOL_WINDOW, VOL_TARGET)
        w = np.array([x.weight for x in sig], dtype=np.float64)
        act = w[w != 0.0]
        fresh_stats = dict(
            active_share=round(float(len(act)) / float(len(w)), 4),
            mean_abs_weight=round(float(np.mean(np.abs(act))), 4) if len(act) else 0.0,
            max_abs_weight=round(float(np.max(np.abs(w))), 6),
        )
        stats_ok = all(pub["sizing"][k] == v for k, v in fresh_stats.items())
        status = ("MATCH"
                  if medians == pub["medians"] and nulls == pub["null_medians"]
                  and lbls == pub["segments"] and stats_ok
                  else "MISMATCH")
        if status != "MATCH":
            all_ok = False
            print(f"  {ticker} -> {status}")
            print(f"    cand recomputed {medians} vs published {pub['medians']}")
            print(f"    null recomputed {nulls} vs published {pub['null_medians']}")
            print(f"    segs recomputed {lbls} vs published {pub['segments']}")
            print(f"    stats recomputed {fresh_stats} vs published {pub['sizing']}")
        else:
            print(f"  {ticker} segments={lbls} medians={medians} -> MATCH")

    print("\n=== Gate 2: past-only probe (future perturbation must not alter signal) ===")
    bars, dates = bt.load_ticker("AMZN")
    closes = bars.closes_array().copy()
    t_probe = len(closes) // 2
    sigs_ref = sized_momentum_signals(closes, LOOKBACK, VOL_WINDOW, VOL_TARGET)
    perturbed = closes.copy()
    perturbed[t_probe + 1:] *= 1.5  # shock strictly after bar t_probe
    sigs_pert = sized_momentum_signals(perturbed, LOOKBACK, VOL_WINDOW, VOL_TARGET)
    probe_ok = all(sigs_ref[i].weight == sigs_pert[i].weight
                   for i in range(0, t_probe + 1))
    print(f"  AMZN probe bar {t_probe}: signals[0..{t_probe}] identical after "
          f"post-bar shock -> {'PASS' if probe_ok else 'FAIL'}")
    if not probe_ok:
        all_ok = False

    print("\n=== Gate 3: no-leverage audit ===")
    lev_ok = True
    for ticker in art["universe"]["ticker_order"]:
        if art["per_asset"][ticker]["sizing"]["max_abs_weight"] > 1.0:
            lev_ok = False
    print(f"  artifact max|weight| <= 1.0 for all 10 assets -> "
          f"{'PASS' if lev_ok else 'FAIL'}")
    if not lev_ok:
        all_ok = False

    print("\n=== Gate 4: verdict regeneration + baseline anchor ===")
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
        t for t, per_mult in baseline_art["per_asset"].items()
        if per_mult[str(COST_MULTIPLIER)][str(LOOKBACK)]["verdict"] == "REGIME_STABLE"
        and all(m > 0 for m in per_mult[str(COST_MULTIPLIER)][str(LOOKBACK)]["medians"]))
    base_ok = regen_baseline_edge == art["baseline_edge_assets"]
    if not base_ok:
        all_ok = False
    print(f"  baseline EDGE regenerated {regen_baseline_edge} vs artifact "
          f"{art['baseline_edge_assets']} -> {'MATCH' if base_ok else 'MISMATCH'}")

    retained = all(t in regen_edge for t in regen_baseline_edge)
    regen_class = ("SIZING_PRESERVED"
                   if len(regen_edge) >= len(regen_baseline_edge) and retained
                   else "SIZING_NOT_PRESERVED")
    pub_class = art["universe"]["sizing_classification"]
    class_ok = regen_class == pub_class
    if not class_ok:
        all_ok = False
    print(f"  regenerated sizing classification {regen_class} "
          f"(edge={len(regen_edge)}, baseline={len(regen_baseline_edge)}, "
          f"retained={retained}) vs published {pub_class} "
          f"-> {'MATCH' if class_ok else 'MISMATCH'}")

    print("\n=== Gate 5: determinism (AMZN recomputed twice) ===")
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
              "past-only probe passes, no leverage is present, and verdicts "
              "reproduce under the predeclared preservation rule.")
    else:
        print("MISMATCH FOUND: the check artifact does not reproduce via the "
              "independent path. Investigate before recording results.")
        sys.exit(1)
    print("NOTE: research/simulation only. No live trading or production "
          "execution. Volatility-sized momentum independent verification: "
          "exploratory simulation.")


if __name__ == "__main__":
    main()
