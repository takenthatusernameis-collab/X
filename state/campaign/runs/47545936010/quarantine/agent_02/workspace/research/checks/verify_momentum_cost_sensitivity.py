"""Independent verification of `research/checks/momentum_cost_sensitivity.py`.

Four verification gates, all independent of the check's own code path:

1. Fresh recomputation (AMZN, JPM; all lookbacks 3/5/10; all three costs) via a
   separate implementation path: re-implemented ``volatility_blocks``, segment
   reconstruction, and momentum signals, aggregating fold log returns with
   ``walk_forward`` and drawing the null with the framework ``noise_benchmark``
   (a separate code path from ``stress_segments``). Every per-asset, per-cost,
   per-lookback median and null median is compared to the artifact at 6 dp.

2. Classification reproducibility: the predeclared cost-robustness rule is
   re-derived from the artifact medians/verdicts and compared to the stored
   classification for all 30 asset x lookback cells.

3. Zero-cost cross-consistency: the zero-cost column of this artifact is an
   independent rerun of the momentum class at zero cost, so its medians must
   reproduce ``momentum_lookback_sweep_results.json`` (the admitted lookback
   sweep) at 3 dp for all 10 tickers and all lookbacks.

4. Determinism: the AMZN lookback=5 medians are recomputed twice and must be
   identical.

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

# Predeclared cost grid, hardcoded here (independent of the check module).
COST_CFG = {
    "zero": bt.BacktestConfig(),
    "realistic": bt.BacktestConfig(
        commission_per_trade=2.0, commission_per_share=0.003,
        slippage_cents=2.0, slippage_proportional=0.0005),
    "conservative_2x": bt.BacktestConfig(
        commission_per_trade=4.0, commission_per_share=0.006,
        slippage_cents=4.0, slippage_proportional=0.0010),
}
COST_NAMES = ["zero", "realistic", "conservative_2x"]

ARTIFACT = Path.cwd() / "state" / "check_artifacts" / "momentum_cost_sensitivity_results.json"
LOOKBACK_ARTIFACT = Path.cwd() / "state" / "check_artifacts" / "momentum_lookback_sweep_results.json"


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
    start = 0
    for i in range(1, len(labels)):
        if labels[i] != cur:
            if i - start >= min_segment_bars:
                runs.append((cur, start, i))
            cur = labels[i]
            start = i
    if len(labels) - start >= min_segment_bars:
        runs.append((cur, start, len(labels)))
    return runs


def momentum_signals(closes, lookback):
    """Fresh implementation: long the previous lookback-day return."""
    n = len(closes)
    out = [bt.Signal(date=i + 1, weight=0.0) for i in range(n)]
    lookback = int(lookback)
    for i in range(lookback, n):
        ret = float(np.mean(np.log(closes[i - lookback + 1 : i + 1])))
        out[i] = bt.Signal(date=i + 1, weight=1.0 if ret > 0 else -1.0)
    return out


def segment_result(ticker, s, e, lookback, cfg):
    """Fresh walk_forward + noise_benchmark for one segment; no stress_segments."""
    bars, _ = bt.load_ticker(ticker)
    closes = bars.closes_array()
    seg_bars = list(bars)[s:e]
    sig = momentum_signals(closes, lookback)
    res = bt.walk_forward(
        seg_bars, sig[s:e], train_window=TRAIN, test_window=TEST,
        warmup=WARM, overlap_window=OVERLAP, cfg=cfg)
    cand_log = np.array([np.log1p(np.clip(f.metrics["total_return"], -1.0 + 1e-12, None))
                         for f in res.folds], dtype=np.float64)
    noise = noise_benchmark(
        bars=seg_bars, param_grid=[{"lookback": lookback}],
        train_window=TRAIN, test_window=TEST,
        warmup=0, overlap_window=0, cfg=cfg, periods_per_year=252)
    return float(np.median(cand_log)), float(noise.baseline_median_log_return)


def is_positive_edge(medians, verdict):
    return verdict == "REGIME_STABLE" and all(m > 0 for m in medians)


def classify(prof):
    """Predeclared rule re-derived from {cost: {medians, verdict}}."""
    if not is_positive_edge(prof["zero"]["medians"], prof["zero"]["verdict"]):
        return "NO_ZERO_EDGE"
    r = is_positive_edge(prof["realistic"]["medians"], prof["realistic"]["verdict"])
    c = is_positive_edge(prof["conservative_2x"]["medians"], prof["conservative_2x"]["verdict"])
    return "COST_ROBUST" if (r and c) else "COST_FRAGILE"


def main():
    np.random.seed(42)
    art = json.load(open(ARTIFACT))
    assert art["dataset_id"] == DATASET_ID
    assert art["lookbacks"] == list(LOOKBACKS)
    all_ok = True

    print("=== Gate 1: fresh walk_forward + noise_benchmark (AMZN, JPM; all costs/lookbacks) ===")
    for asset in ["AMZN", "JPM"]:
        bars, _ = bt.load_ticker(asset)
        closes = bars.closes_array()
        labels = vol_blocks(closes, N_BLOCKS, WINDOW)
        runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
        lbls = [lab for lab, _, _ in runs]
        for lb in LOOKBACKS:
            for name in COST_NAMES:
                meds, nulls = [], []
                for _lab, s, e in runs:
                    m, n = segment_result(asset, s, e, lb, COST_CFG[name])
                    meds.append(round(m, 6))
                    nulls.append(round(n, 6))
                pub = art["per_asset"][asset][str(lb)]["profile"][name]
                status = ("MATCH" if meds == [round(v, 6) for v in pub["medians"]]
                          and nulls == [round(v, 6) for v in pub["null_medians"]]
                          and lbls == pub["segments"] else "MISMATCH")
                if status != "MATCH":
                    all_ok = False
                    print("  {} lb={} cost={} -> {}".format(asset, lb, name, status))
                    print("    recomputed medians {} vs published {}".format(meds, pub["medians"]))
                    print("    recomputed nulls   {} vs published {}".format(nulls, pub["null_medians"]))
        print("  {}: all lookbacks x costs recomputed -> {}".format(
            asset, "MATCH" if all_ok else "SEE MISMATCH ABOVE"))

    print("\n=== Gate 2: classification reproducibility (30 cells) ===")
    cmismatch = 0
    for ticker in art["ticker_order"]:
        for lb in LOOKBACKS:
            prof = art["per_asset"][ticker][str(lb)]["profile"]
            derived = classify(prof)
            stored = art["per_asset"][ticker][str(lb)]["classification"]
            if derived != stored:
                cmismatch += 1
                all_ok = False
                print("  {} lb={}: derived {} vs stored {} -> MISMATCH".format(
                    ticker, lb, derived, stored))
    print("  classification mismatches: {} / 30 -> {}".format(
        cmismatch, "MATCH" if cmismatch == 0 else "MISMATCH"))

    print("\n=== Gate 3: zero-cost column cross-consistency vs momentum_lookback_sweep_results.json ===")
    lb_art = json.load(open(LOOKBACK_ARTIFACT))
    zmismatch = 0
    for ticker in art["ticker_order"]:
        for lb in LOOKBACKS:
            pub = [round(v, 3) for v in lb_art["per_asset"][ticker][str(lb)]["medians"]]
            new = [round(v, 3) for v in art["per_asset"][ticker][str(lb)]["profile"]["zero"]["medians"]]
            if pub != new:
                zmismatch += 1
                all_ok = False
                print("  {} lb={}: sweep {} vs zero-cost {} -> MISMATCH".format(
                    ticker, lb, pub, new))
    print("  zero-cost cross-check mismatches: {} / 30 -> {}".format(
        zmismatch, "MATCH" if zmismatch == 0 else "MISMATCH"))

    print("\n=== Gate 4: determinism (AMZN lookback=5 medians recomputed twice) ===")
    bars, _ = bt.load_ticker("AMZN")
    closes = bars.closes_array()
    runs = segments_from_labels(vol_blocks(closes, N_BLOCKS, WINDOW), MIN_SEGMENT_BARS)
    m1 = [round(segment_result("AMZN", s, e, 5, COST_CFG["realistic"])[0], 6) for _l, s, e in runs]
    m2 = [round(segment_result("AMZN", s, e, 5, COST_CFG["realistic"])[0], 6) for _l, s, e in runs]
    det = m1 == m2
    print("  r1: {}; r2: {} -> {}".format(m1, m2, "identical" if det else "DIFFERENT"))
    if not det:
        all_ok = False

    print()
    if all_ok:
        print("All independent recomputations MATCH the check artifact; the "
              "cost-robustness classification reproduces; the zero-cost column "
              "cross-checks against the admitted lookback sweep; determinism holds.")
    else:
        print("MISMATCH FOUND: the check artifact does not reproduce via the "
              "independent path. Investigate before recording results.")
        sys.exit(1)
    print("NOTE: research/simulation only. No live trading or production "
          "execution. Momentum cost-sensitivity independent verification: "
          "exploratory simulation.")


if __name__ == "__main__":
    main()