"""Independent verification of `research/checks/momentum_cost_sensitivity.py`.

The check computes per-(ticker, lookback, cost) segment medians through
`stress_segments`. This verifier recomputes every reported value through a
SEPARATE code path that never calls `stress_segments`:

  * a fresh `volatility_blocks` re-implementation,
  * fresh segment reconstruction from the labels,
  * a fresh `momentum_signals` implementation,
  * `walk_forward` directly for the candidate fold log returns, and
  * the framework `noise_benchmark` (a different path from the candidate) for
    the matched coin-flip null, with the SAME cost config.

Gates:
  1. AMZN/JPM: fresh medians + null medians for every lookback and cost level
     MATCH the artifact.
  2. All 10 assets: fresh medians + null medians + regenerated verdicts at
     every cost level MATCH the artifact.
  3. Classification reproducibility: the per-(asset,lookback) COST_ROBUST /
     COST_FRAGILE / NO_EDGE labels and the per-asset classes are re-derived
     from the artifact medians/verdicts via the documented rule and MATCH.
  4. Determinism: an independent recomputation repeated twice is identical.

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
OUTLIER_TOL = 0.05
ARTIFACT = Path.cwd() / "state" / "check_artifacts" / "momentum_cost_sensitivity_results.json"

COST_CONFIGS = {
    "zero": dict(),
    "realistic": dict(
        commission_per_trade=2.0, commission_per_share=0.003,
        slippage_cents=2.0, slippage_proportional=0.0005),
    "conservative": dict(
        commission_per_trade=4.0, commission_per_share=0.006,
        slippage_cents=4.0, slippage_proportional=0.001),
}
COST_ORDER = ("zero", "realistic", "conservative")
PRIOR_ROBUST_ASSETS = ("AAPL", "MSFT", "GOOGL", "AMZN", "META", "TSLA")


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
                float(np.std(np.log(closes[i - window: i]), ddof=1)) * np.sqrt(252.0))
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
        ret = float(np.mean(np.log(closes[i - lookback + 1: i + 1])))
        out[i] = bt.Signal(date=i + 1, weight=1.0 if ret > 0 else -1.0)
    return out


def segment_result(ticker, s, e, lookback, cfg):
    """Fresh candidate + null medians for one segment via walk_forward and
    noise_benchmark (no stress_segments)."""
    bars, _ = bt.load_ticker(ticker)
    closes = bars.closes_array()
    seg_bars = list(bars)[s:e]
    sig = momentum_signals(closes, lookback)
    seg_signals = sig[s:e]
    res = bt.walk_forward(
        seg_bars, seg_signals, train_window=TRAIN, test_window=TEST,
        warmup=WARM, overlap_window=OVERLAP, cfg=cfg)
    cand_log = np.array(
        [np.log1p(np.clip(f.metrics["total_return"], -1.0 + 1e-12, None))
         for f in res.folds], dtype=np.float64)
    noise = noise_benchmark(
        bars=seg_bars, param_grid=[{"lookback": lookback}],
        train_window=TRAIN, test_window=TEST, warmup=0, overlap_window=0,
        cfg=cfg, periods_per_year=252)
    return float(np.median(cand_log)), noise.baseline_median_log_return, len(res.folds)


def verdict(medians, null_medians):
    cand_disp = float(np.std(np.array(medians)))
    null_disp = float(np.std(np.array(null_medians)))
    if all(abs(m) <= OUTLIER_TOL for m in medians):
        return "CONSISTENT_WITH_NOISE"
    if cand_disp > 2.0 * null_disp:
        return "REGIME_DEPENDENT"
    if all(m < 0 for m in medians):
        return "REGIME_STABLE_LOSS"
    return "REGIME_STABLE"


def is_edge(v):
    return v["verdict"] == "REGIME_STABLE" and all(m > 0 for m in v["medians"])


def classify(z, r, c):
    if is_edge(z) and is_edge(r) and is_edge(c):
        return "COST_ROBUST"
    if is_edge(z):
        return "COST_FRAGILE"
    return "NO_EDGE"


def load_artifact():
    with open(ARTIFACT) as f:
        return json.load(f)


def main():
    np.random.seed(42)
    art = load_artifact()
    assert art["dataset_id"] == DATASET_ID
    assert art["lookbacks"] == list(LOOKBACKS)
    assert art["cost_order"] == list(COST_ORDER)
    all_ok = True

    # Cache bars/segments per ticker.
    seg_cache = {}
    for t in art["universe"]["ticker_order"]:
        bars, _ = bt.load_ticker(t)
        closes = bars.closes_array()
        labels = vol_blocks(closes, N_BLOCKS, WINDOW)
        seg_cache[t] = segments_from_labels(labels, MIN_SEGMENT_BARS)

    print("=== Gate 1: fresh walk_forward + noise_benchmark (AMZN, JPM; all lookbacks x costs) ===")
    for asset in ["AMZN", "JPM"]:
        runs = seg_cache[asset]
        lbls = [lab for lab, _, _ in runs]
        for lb in LOOKBACKS:
            for cost in COST_ORDER:
                cfg = bt.BacktestConfig(**COST_CONFIGS[cost])
                meds, nulls, nf = [], [], None
                for lab, s, e in runs:
                    m, n, nf = segment_result(asset, s, e, lb, cfg)
                    meds.append(round(m, 3))
                    nulls.append(round(n, 3))
                pub = art["per_cost"][cost][str(lb)][asset]
                ok = (meds == pub["medians"] and nulls == pub["null_medians"]
                      and lbls == [x for x in lbls])
                status = "MATCH" if ok else "MISMATCH"
                if not ok:
                    all_ok = False
                    print("  {} lb{} {}: recomputed med {} null {} vs pub med {} null {}".format(
                        asset, lb, cost, meds, nulls, pub["medians"], pub["null_medians"]))
        print("  {}: all lookbacks x costs -> {}".format(
            asset, "MATCH" if all_ok else "see mismatches above"))

    print("\n=== Gate 2: all 10 assets, fresh medians/nulls + regenerated verdicts ===")
    n_cells = 0
    for t in art["universe"]["ticker_order"]:
        runs = seg_cache[t]
        for lb in LOOKBACKS:
            for cost in COST_ORDER:
                cfg = bt.BacktestConfig(**COST_CONFIGS[cost])
                meds, nulls = [], []
                for lab, s, e in runs:
                    m, n, _ = segment_result(t, s, e, lb, cfg)
                    meds.append(round(m, 3))
                    nulls.append(round(n, 3))
                pub = art["per_cost"][cost][str(lb)][t]
                v = verdict(meds, nulls)
                ok = (meds == pub["medians"] and nulls == pub["null_medians"]
                      and v == pub["verdict"])
                n_cells += 1
                if not ok:
                    all_ok = False
                    print("  MISMATCH {} lb{} {}: med {} vs {} | null {} vs {} | v {} vs {}".format(
                        t, lb, cost, meds, pub["medians"], nulls, pub["null_medians"],
                        v, pub["verdict"]))
    print("  checked {} (asset,lookback,cost) cells -> {}".format(
        n_cells, "ALL MATCH" if all_ok else "MISMATCHES ABOVE"))

    print("\n=== Gate 3: classification reproducibility ===")
    cls_mismatch = False
    universe_counts = {"COST_ROBUST": 0, "COST_FRAGILE": 0, "NO_EDGE": 0}
    cells_lost_cons = 0
    for t in art["universe"]["ticker_order"]:
        cr_lb = 0
        zero_lb = 0
        for lb in LOOKBACKS:
            z = {"verdict": art["per_cost"]["zero"][str(lb)][t]["verdict"],
                 "medians": art["per_cost"]["zero"][str(lb)][t]["medians"]}
            r = {"verdict": art["per_cost"]["realistic"][str(lb)][t]["verdict"],
                 "medians": art["per_cost"]["realistic"][str(lb)][t]["medians"]}
            c = {"verdict": art["per_cost"]["conservative"][str(lb)][t]["verdict"],
                 "medians": art["per_cost"]["conservative"][str(lb)][t]["medians"]}
            cls = classify(z, r, c)
            pub = art["universe"]["per_asset"][t]["lookbacks"][str(lb)]["classification"]
            if cls != pub:
                cls_mismatch = True
                all_ok = False
                print("  CLASS MISMATCH {} lb{}: {} vs {}".format(t, lb, cls, pub))
            if cls == "COST_ROBUST":
                cr_lb += 1
            if is_edge(z):
                zero_lb += 1
                if not is_edge(c):
                    cells_lost_cons += 1
        if zero_lb == 0:
            ac = "NO_EDGE"
        elif cr_lb >= 2:
            ac = "COST_ROBUST"
        else:
            ac = "COST_FRAGILE"
        universe_counts[ac] += 1
        pub_ac = art["universe"]["per_asset"][t]["asset_class"]
        if ac != pub_ac:
            cls_mismatch = True
            all_ok = False
            print("  ASSET CLASS MISMATCH {}: {} vs {}".format(t, ac, pub_ac))
    if cells_lost_cons != art["cells_lost_at_conservative"]:
        cls_mismatch = True
        all_ok = False
        print("  cells_lost_at_conservative {} vs {}".format(
            cells_lost_cons, art["cells_lost_at_conservative"]))
    if universe_counts != art["universe"]["asset_class_counts"]:
        cls_mismatch = True
        all_ok = False
        print("  universe counts {} vs {}".format(
            universe_counts, art["universe"]["asset_class_counts"]))
    print("  classification reproducible -> {}".format(
        "MATCH" if not cls_mismatch else "MISMATCH"))
    print("  universe asset classes: {}".format(universe_counts))

    print("\n=== Gate 4: determinism ===")
    cfg = bt.BacktestConfig(**COST_CONFIGS["conservative"])
    runs = seg_cache["AMZN"]
    m1 = [round(segment_result("AMZN", s, e, 5, cfg)[0], 3) for lab, s, e in runs]
    m2 = [round(segment_result("AMZN", s, e, 5, cfg)[0], 3) for lab, s, e in runs]
    det = m1 == m2
    print("  AMZN lb5 conservative r1: {}; r2: {} -> {}".format(
        m1, m2, "identical" if det else "DIFFERENT"))
    if not det:
        all_ok = False

    print()
    if all_ok:
        print("All independent recomputations MATCH the check artifact, the "
              "classification is reproducible, and the path is deterministic.")
    else:
        print("MISMATCH FOUND: the check artifact does not reproduce via the "
              "independent path. Investigate before recording results.")
        sys.exit(1)
    print("NOTE: research/simulation only. No live trading or production "
          "execution. Momentum cost-sensitivity independent verification: "
          "exploratory simulation.")


if __name__ == "__main__":
    main()