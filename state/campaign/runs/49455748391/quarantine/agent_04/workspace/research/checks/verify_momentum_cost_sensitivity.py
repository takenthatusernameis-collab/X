"""Independent verification of `research/checks/momentum_cost_sensitivity.py`.

Gates (per the campaign contract: independent recomputation, determinism):
  1. Fresh `walk_forward` + `noise_benchmark` recomputation of the AMZN/JPM
     cells (both tracks, all lookbacks, all cost levels) via re-implemented
     volatility blocks, segment reconstruction, and documented-rule signals
     (Track A) / framework `momentum_signals` (Track B). No call to
     `stress_segments` or to the check's own code.
  2. Track B 0x cross-consistency vs `momentum_lookback_sweep_results.json`
     (the prior admitted artifact) on all 10 tickers.
  3. Classification-rule reproducibility: EDGE_COST and the universe
     COST_ROBUST/COST_FRAGILE rules re-derived from the artifact medians.
  4. Determinism: AMZN Track A lookback=5 at 1x recomputed twice.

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
COST_LABELS = ("0x", "1x", "2x", "5x")
REALISTIC = dict(
    commission_per_trade=2.0,
    commission_per_share=0.003,
    slippage_cents=2.0,
    slippage_proportional=0.0005,
)
COST_ARTIFACT = Path.cwd() / "state" / "check_artifacts" / "momentum_cost_sensitivity_results.json"
SWEEP_ARTIFACT = Path.cwd() / "state" / "check_artifacts" / "momentum_lookback_sweep_results.json"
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


def documented_signals(closes, lookback):
    """Fresh implementation of the documented momentum rule (independent path)."""
    n = len(closes)
    out = [bt.Signal(date=i + 1, weight=0.0) for i in range(n)]
    lookback = int(lookback)
    logc = np.log(np.asarray(closes, dtype=np.float64))
    for i in range(lookback, n):
        ret = float(logc[i] - logc[i - lookback])
        out[i] = bt.Signal(date=i + 1, weight=1.0 if ret > 0 else -1.0)
    return out


def framework_signals(closes, lookback):
    """Fresh re-implementation of the framework's (defective) momentum signal:
    sign of the mean of log price LEVELS -- reproduced only to verify the
    Track B artifact numbers."""
    n = len(closes)
    out = [bt.Signal(date=i + 1, weight=0.0) for i in range(n)]
    lookback = int(lookback)
    for i in range(lookback, n):
        ret = float(np.mean(np.log(closes[i - lookback + 1 : i + 1])))
        out[i] = bt.Signal(date=i + 1, weight=1.0 if ret > 0 else -1.0)
    return out


def cost_config(multiplier):
    kw = {k: v * float(multiplier) for k, v in REALISTIC.items()}
    return bt.BacktestConfig(initial_capital=1e6, **kw)


def segment_result(ticker, s, e, lookback, cfg, sig_fn):
    """Walk-forward result for one asset segment, fresh components only.
    Returns (candidate median, null median, n_folds)."""
    bars, dates = bt.load_ticker(ticker)
    closes = bars.closes_array()
    seg_bars = list(bars)[s:e]
    sig = sig_fn(closes, lookback)
    seg_signals = sig[s:e]
    res = bt.walk_forward(
        seg_bars, seg_signals, train_window=TRAIN, test_window=TEST,
        warmup=WARM, overlap_window=OVERLAP, cfg=cfg)
    cand_log = np.array([np.log1p(np.clip(f.metrics["total_return"], -1.0 + 1e-12, None))
                         for f in res.folds], dtype=np.float64)
    noise = noise_benchmark(
        bars=seg_bars,
        param_grid=[{"lookback": lookback}],
        train_window=TRAIN, test_window=TEST,
        warmup=0, overlap_window=0, periods_per_year=252, cfg=cfg)
    return (float(np.median(cand_log)), noise.baseline_median_log_return, len(res.folds))


def load_artifact(path):
    with open(path) as f:
        return json.load(f)


def main():
    np.random.seed(42)
    art = load_artifact(COST_ARTIFACT)
    assert art["dataset_id"] == DATASET_ID
    assert art["lookbacks"] == list(LOOKBACKS)

    all_ok = True

    def cost_mult(cl):
        return art["tracks"]["A_documented"][cl]["multiplier"]

    print("=== Gate 1: fresh walk_forward + noise_benchmark (AMZN, JPM; both tracks, all lookbacks, all costs) ===")
    track_fns = {"A_documented": documented_signals, "B_framework": framework_signals}
    for track, fn in track_fns.items():
        for asset in ["AMZN", "JPM"]:
            bars, dates = bt.load_ticker(asset)
            closes = bars.closes_array()
            labels = vol_blocks(closes, N_BLOCKS, WINDOW)
            runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
            lbls = [lab for lab, _, _ in runs]
            for lb in LOOKBACKS:
                for cl in COST_LABELS:
                    cfg = cost_config(cost_mult(cl))
                    medians, nulls = [], []
                    for lab, s, e in runs:
                        m, n, nf = segment_result(asset, s, e, lb, cfg, fn)
                        medians.append(round(m, 3))
                        nulls.append(round(n, 3))
                    cell = art["tracks"][track][cl]["per_asset"][asset][str(lb)]
                    pub_medians = [round(v, 3) for v in cell["medians"]]
                    pub_nulls = [round(v, 3) for v in cell["null_medians"]]
                    status = ("MATCH" if medians == pub_medians and nulls == pub_nulls
                              and lbls == cell["segments"] else "MISMATCH")
                    if status != "MATCH":
                        all_ok = False
                        print(f"  [{track}] {asset} lb={lb} cost={cl} segments={lbls} -> {status}")
                        print(f"    medians recomputed {medians} vs published {pub_medians}")
                        print(f"    nulls   recomputed {nulls} vs published {pub_nulls}")
                    else:
                        print(f"  [{track}] {asset} lb={lb} cost={cl} -> MATCH")

    print("\n=== Gate 2: Track B 0x cross-consistency vs momentum_lookback_sweep_results.json ===")
    sweep = load_artifact(SWEEP_ARTIFACT)
    sweep_lp = sweep["universe"]["per_asset"]
    cmismatch = False
    for ticker in sweep_lp:
        pub = sweep_lp[ticker]
        b5 = art["tracks"]["B_framework"]["0x"]["per_asset"][ticker]["5"]
        status = ("MATCH" if (pub["lookback_medians"]["5"] == b5["medians"]
                              and pub["lookback_null_medians"]["5"] == b5["null_medians"]
                              and pub["verdicts_5"] == b5["verdict"]) else "MISMATCH")
        if status != "MATCH":
            cmismatch = True
            all_ok = False
        print(f"  {ticker}: medians {pub['lookback_medians']['5']} vs {b5['medians']} | "
              f"nulls {pub['lookback_null_medians']['5']} vs {b5['null_medians']} | "
              f"verdict {pub['verdicts_5']} vs {b5['verdict']} -> {status}")
    if not cmismatch:
        print("  all 10 tickers cross-checked -> MATCH")

    print("\n=== Gate 3: classification-rule reproducibility ===")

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

    def edge_cost(medians, null_medians):
        if verdict(medians, null_medians) != "REGIME_STABLE":
            return False
        if not all(m > 0 for m in medians):
            return False
        return all(c > n for c, n in zip(medians, null_medians))

    rmismatch = False
    for track in track_fns:
        for cl in COST_LABELS:
            recomputed = {}
            for ticker in art["ticker_order"]:
                ec = 0
                for lb in LOOKBACKS:
                    cell = art["tracks"][track][cl]["per_asset"][ticker][str(lb)]
                    if edge_cost(cell["medians"], cell["null_medians"]):
                        ec += 1
                recomputed[ticker] = ec
            published = art["per_cost_counts"][track][cl]["edge_counts_per_asset"]
            status = "MATCH" if recomputed == published else "MISMATCH"
            if status != "MATCH":
                rmismatch = True
                all_ok = False
            print(f"  [{track}] cost {cl}: recomputed {recomputed} vs published {published} -> {status}")
        n1 = art["per_cost_counts"][track]["1x"]["n_cost_robust_assets"]
        n2 = art["per_cost_counts"][track]["2x"]["n_cost_robust_assets"]
        cls = "COST_ROBUST" if (n1 >= 5 and n2 >= 3) else "COST_FRAGILE"
        published_cls = (art["universe_classification"] if track == "A_documented"
                         else art["framework_classification"])
        status = "MATCH" if cls == published_cls else "MISMATCH"
        if status != "MATCH":
            rmismatch = True
            all_ok = False
        print(f"  [{track}] universe class recomputed {cls} vs published {published_cls} -> {status}")

    print("\nDeterminism: recomputing AMZN Track A lb=5 at 1x twice.")
    bars, dates = bt.load_ticker("AMZN")
    closes = bars.closes_array()
    labels = vol_blocks(closes, N_BLOCKS, WINDOW)
    runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
    cfg1 = cost_config(1.0)
    m1 = [round(segment_result("AMZN", s, e, 5, cfg1, documented_signals)[0], 3)
          for lab, s, e in runs]
    m2 = [round(segment_result("AMZN", s, e, 5, cfg1, documented_signals)[0], 3)
          for lab, s, e in runs]
    print("  AMZN Track A lb=5 1x r1: {}; r2: {} -> {}".format(
        m1, m2, "identical" if m1 == m2 else "DIFFERENT"))
    assert m1 == m2, "verification path not deterministic"

    print()
    if all_ok:
        print("All independent recomputations MATCH the check artifact, Track B "
              "0x cross-checks against the prior sweep artifact, "
              "classifications reproduce, and determinism holds.")
    else:
        print("MISMATCH FOUND: the check artifact does not reproduce via the "
              "independent path. Investigate before recording results.")
        sys.exit(1)
    print("NOTE: research/simulation only. No live trading or production "
          "execution. Momentum cost-sensitivity independent verification "
          "(AMZN/JPM both tracks + cross-consistency vs prior sweep): "
          "exploratory simulation.")


if __name__ == "__main__":
    main()
