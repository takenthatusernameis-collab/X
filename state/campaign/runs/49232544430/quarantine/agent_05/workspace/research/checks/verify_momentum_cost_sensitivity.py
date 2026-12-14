"""Independent verification of `research/checks/momentum_cost_sensitivity.py`.

Three gates:
1. Fresh recomputation (AMZN, JPM x lookbacks 3/5/10 x all cost multipliers)
   via a separate implementation path: re-implemented `volatility_blocks`,
   segment reconstruction, and momentum signals, aggregating fold log returns
   with `walk_forward` under the artifact's cost config, with the coin-flip
   null recomputed through the framework's `noise_benchmark`. No call to
   `stress_segments`. Every median/null/verdict compared to the artifact.
2. Cross-consistency: the cost x0 column must reproduce
   `momentum_lookback_sweep_results.json` exactly (medians, nulls, verdicts)
   for all 10 tickers — the zero-cost anchor proves the cost machinery is
   additive and did not perturb the prior computation.
3. Margin diagnostic (reported, not a pass/fail gate): per-segment candidate
   median margin above the matched null at each cost level, proving whether
   the positive edge and its margin over the null survive realistic costs
   even where the dispersion-based verdict flips. Also re-derives the
   universe classification and breakeven brackets from the artifact.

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
COST_MULTIPLIERS = (0.0, 0.5, 1.0, 2.0, 3.0)
BASE_COST = dict(
    commission_per_trade=2.0,
    commission_per_share=0.003,
    slippage_cents=2.0,
    slippage_proportional=0.0005,
)
ARTIFACT = Path.cwd() / "state" / "check_artifacts" / "momentum_cost_sensitivity_results.json"
SWEEP_ARTIFACT = Path.cwd() / "state" / "check_artifacts" / "momentum_lookback_sweep_results.json"
SWEEP_VERDICT_TOL = 0.05


def cost_config(multiplier):
    m = float(multiplier)
    return bt.BacktestConfig(
        initial_capital=1e6,
        commission_per_trade=BASE_COST["commission_per_trade"] * m,
        commission_per_share=BASE_COST["commission_per_share"] * m,
        slippage_cents=BASE_COST["slippage_cents"] * m,
        slippage_proportional=BASE_COST["slippage_proportional"] * m,
    )


def mult_key(multiplier):
    return str(multiplier)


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


def segment_result(ticker, s, e, lookback, multiplier):
    """Fresh-path walk-forward result for one segment/lookback/cost cell."""
    bars, dates = bt.load_ticker(ticker)
    closes = bars.closes_array()
    seg_bars = list(bars)[s:e]
    sig = momentum_signals(closes, lookback)
    seg_signals = sig[s:e]
    cfg = cost_config(multiplier)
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
    return float(np.median(cand_log)), float(noise.baseline_median_log_return), len(res.folds)


def load_artifact(path):
    with open(path) as f:
        return json.load(f)


def main():
    np.random.seed(42)
    art = load_artifact(ARTIFACT)
    assert art["dataset_id"] == DATASET_ID
    assert art["lookbacks"] == list(LOOKBACKS)
    assert [float(m) for m in art["cost_multipliers"]] == list(COST_MULTIPLIERS)
    assert art["base_cost"] == BASE_COST

    all_ok = True

    print("=== Gate 1: fresh walk_forward + noise_benchmark (AMZN, JPM; all lookbacks x costs) ===")
    for asset in ["AMZN", "JPM"]:
        bars, dates = bt.load_ticker(asset)
        closes = bars.closes_array()
        labels = vol_blocks(closes, N_BLOCKS, WINDOW)
        runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
        lbls = [lab for lab, _, _ in runs]
        for lb in LOOKBACKS:
            for m in COST_MULTIPLIERS:
                medians, nulls, nfolds = [], [], None
                for lab, s, e in runs:
                    mm, nn, nf = segment_result(asset, s, e, lb, m)
                    medians.append(round(mm, 3))
                    nulls.append(round(nn, 3))
                    nfolds = nf
                verdict = regime_verdict(medians, nulls)
                pub = art["per_asset"][asset][str(lb)][mult_key(m)]
                status = ("MATCH"
                          if medians == pub["medians"]
                          and nulls == pub["null_medians"]
                          and lbls == pub["segments"]
                          and verdict == pub["verdict"]
                          else "MISMATCH")
                if status != "MATCH":
                    all_ok = False
                print("  {} lookback {} cost x{} segments={} -> {}".format(
                    asset, lb, m, lbls, status))
                if status != "MATCH":
                    print("    medians recomputed {} vs published {}".format(medians, pub["medians"]))
                    print("    nulls  recomputed {} vs published {}".format(nulls, pub["null_medians"]))
                    print("    verdict recomputed {} vs published {}".format(verdict, pub["verdict"]))

    print("\n=== Gate 2: cost-x0 column cross-consistency vs momentum_lookback_sweep_results.json ===")
    sweep = load_artifact(SWEEP_ARTIFACT)
    cmismatch = False
    for ticker in sweep["universe"]["ticker_order"]:
        for lb in LOOKBACKS:
            pub0 = art["per_asset"][ticker][str(lb)][mult_key(0.0)]
            ref = sweep["per_asset"][ticker][str(lb)]
            status = ("MATCH"
                      if pub0["medians"] == ref["medians"]
                      and pub0["null_medians"] == ref["null_medians"]
                      and pub0["verdict"] == ref["verdict"]
                      else "MISMATCH")
            if status != "MATCH":
                cmismatch = True
                all_ok = False
                print("  {} lookback {}: medians {} vs {} | nulls {} vs {} | verdict {} vs {} -> {}".format(
                    ticker, lb, pub0["medians"], ref["medians"], pub0["null_medians"],
                    ref["null_medians"], pub0["verdict"], ref["verdict"], status))
    if not cmismatch:
        print("  all 10 tickers x 3 lookbacks at x0 -> MATCH")

    print("\n=== Gate 3: margin diagnostic + classification re-derivation ===")
    def cell_is_edge(cell):
        return cell["verdict"] == "REGIME_STABLE" and all(v > 0 for v in cell["medians"])

    def robustness(ticker_costs, cost_k):
        edges = sum(1 for lb in LOOKBACKS
                    if cell_is_edge(ticker_costs[str(lb)][cost_k]))
        return ("ROBUST" if edges >= 2 else ("SENSITIVE" if edges == 1 else "NO_EDGE")), edges

    robust_counts = {}
    for m in COST_MULTIPLIERS:
        robust_counts[mult_key(m)] = 0
    for ticker in art["universe"]["ticker_order"]:
        tc = art["per_asset"][ticker]
        for m in COST_MULTIPLIERS:
            v, _ = robustness(tc, mult_key(m))
            if v == "ROBUST":
                robust_counts[mult_key(m)] += 1
            pub_v = tc["robustness_by_cost"][mult_key(m)]["verdict"]
            if v != pub_v:
                all_ok = False
                print("  {} cost x{}: re-derived {} vs published {} -> MISMATCH".format(
                    ticker, m, v, pub_v))
        # Breakeven re-derivation.
        for lb in LOOKBACKS:
            bracket = None
            for m in COST_MULTIPLIERS:
                if cell_is_edge(tc[str(lb)][mult_key(m)]):
                    bracket = m
            if bracket != tc["breakeven_bracket"][str(lb)]:
                all_ok = False
                print("  {} lookback {} breakeven re-derived {} vs published {} -> MISMATCH".format(
                    ticker, lb, bracket, tc["breakeven_bracket"][str(lb)]))
    if robust_counts != art["universe"]["robust_counts"]:
        all_ok = False
        print("  robust_counts re-derived {} vs published {} -> MISMATCH".format(
            robust_counts, art["universe"]["robust_counts"]))
    else:
        print("  robust_counts re-derived {} -> MATCH".format(robust_counts))

    # Margin diagnostic: candidate median minus matched null median, x0 -> x1 -> x3,
    # for the six ROBUST-at-x0 tickers (MSFT/GOOGL/AMZN/META/TSLA + AAPL) at lookback 5.
    print("  Candidate-minus-null median margins (lookback=5), x0 / x1 / x3:")
    for ticker in art["universe"]["ticker_order"]:
        margins = []
        for m in (0.0, 1.0, 3.0):
            cell = art["per_asset"][ticker]["5"][mult_key(m)]
            margins.append([round(c - n, 3) for c, n in zip(cell["medians"], cell["null_medians"])])
        print("    {:6s} x0={} x1={} x3={}".format(ticker, margins[0], margins[1], margins[2]))

    print("\nDeterminism: recomputing AMZN lookback=5 cost-x1 medians twice.")
    bars, dates = bt.load_ticker("AMZN")
    closes = bars.closes_array()
    labels = vol_blocks(closes, N_BLOCKS, WINDOW)
    runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
    m1 = [round(segment_result("AMZN", s, e, 5, 1.0)[0], 3) for lab, s, e in runs]
    m2 = [round(segment_result("AMZN", s, e, 5, 1.0)[0], 3) for lab, s, e in runs]
    print("  AMZN lookback 5 x1 r1: {}; r2: {} -> {}".format(
        m1, m2, "identical" if m1 == m2 else "DIFFERENT"))
    assert m1 == m2, "verification path not deterministic"

    print()
    if all_ok:
        print("All independent recomputations MATCH the check artifact and the x0 "
              "column cross-checks against momentum_lookback_sweep_results.json; "
              "classification and breakeven brackets reproduce.")
    else:
        print("MISMATCH FOUND: the check artifact does not reproduce via the "
              "independent path. Investigate before recording results.")
        sys.exit(1)
    print("NOTE: research/simulation only. No live trading or production "
          "execution. Momentum cost-sensitivity independent verification on "
          "AMZN/JPM + cross-consistency vs momentum_lookback_sweep_results.json.")


if __name__ == "__main__":
    main()
