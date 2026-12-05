"""Independent verification of `research/checks/momentum_cost_sensitivity.py`.

Four verification gates, none of which call ``stress_segments``:

1. Zero-cost cross-consistency: the ``zero`` column of the cost-sensitivity
   artifact is an independent rerun of the momentum class at zero cost, so it
   must match ``momentum_lookback_sweep_results.json`` exactly (medians, null
   medians, verdicts) for all 10 tickers and all three lookbacks. A mismatch
   would flag a harness difference that would confound the cost comparison.

2. Fresh recomputation: for a subset of assets (AMZN, JPM, TSLA) the per-segment
   candidate medians and the matched coin-flip null medians are recomputed via a
   separate path (re-implemented ``volatility_blocks``, segment reconstruction,
   momentum signals, ``walk_forward`` and ``noise_benchmark`` with the SAME cost
   config) for every cost level and lookback, and compared to the artifact.

3. Verdict + classification reproducibility: the regime verdicts and the
   cost-robustness classification are re-derived from the recomputed unrounded
   medians/nulls via the documented rules, independently of the check's own
   verdict/classification code.

4. Determinism: the fresh recomputation is run twice and must be identical.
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

COST_CONFIGS = {
    "zero": dict(),
    "realistic": dict(
        commission_per_trade=2.0,
        commission_per_share=0.003,
        slippage_cents=2.0,
        slippage_proportional=0.0005,
    ),
    "conservative": dict(
        commission_per_trade=4.0,
        commission_per_share=0.006,
        slippage_cents=4.0,
        slippage_proportional=0.0010,
    ),
}
COST_NAMES = ["zero", "realistic", "conservative"]

ARTIFACT = Path.cwd() / "state" / "check_artifacts" / "momentum_cost_sensitivity_results.json"
SWEEP_ARTIFACT = Path.cwd() / "state" / "check_artifacts" / "momentum_lookback_sweep_results.json"

VERDICT_TOL = 0.05


def vol_blocks(closes, n_blocks, window):
    """Re-implementation of research.backtest.volatility_blocks (independent)."""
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


def fresh_segment_result(bars, s, e, lookback, cost_kwargs):
    """Per-segment candidate median + matched null median via a fresh path.

    No call to ``stress_segments``: uses ``walk_forward`` for the candidate and
    ``noise_benchmark`` (same cost config) for the matched null.
    """
    closes = bars.closes_array()
    seg_bars = list(bars)[s:e]
    sig = momentum_signals(closes, lookback)
    seg_signals = sig[s:e]
    cfg = bt.BacktestConfig(initial_capital=1e6, **cost_kwargs)
    res = bt.walk_forward(
        seg_bars, seg_signals, train_window=TRAIN, test_window=TEST,
        warmup=WARM, overlap_window=OVERLAP, cfg=cfg)
    cand_log = np.array(
        [np.log1p(np.clip(f.metrics["total_return"], -1.0 + 1e-12, None))
         for f in res.folds], dtype=np.float64)
    noise = noise_benchmark(
        bars=seg_bars,
        param_grid=[{"lookback": lookback}],
        train_window=TRAIN, test_window=TEST,
        warmup=0, overlap_window=0, cfg=cfg, periods_per_year=252)
    return float(np.median(cand_log)), float(noise.baseline_median_log_return), len(res.folds)


def regenerate_verdict(cand_medians, null_medians):
    cand = np.array(cand_medians, dtype=np.float64)
    null = np.array(null_medians, dtype=np.float64)
    cand_disp = float(np.std(cand))
    null_disp = float(np.std(null))
    if all(abs(m) <= VERDICT_TOL for m in cand):
        return "CONSISTENT_WITH_NOISE"
    if cand_disp > 2.0 * null_disp:
        return "REGIME_DEPENDENT"
    if all(m < 0 for m in cand):
        return "REGIME_STABLE_LOSS"
    return "REGIME_STABLE"


def framework_edge(verdict, medians):
    if verdict == "REGIME_STABLE" and all(m > 0 for m in medians):
        return "EDGE"
    if verdict == "REGIME_STABLE_LOSS":
        return "LOSS"
    return "NO_EDGE"


def classify(n_edge):
    if n_edge["conservative"] >= 2:
        return "COST_ROBUST"
    if n_edge["realistic"] >= 2:
        return "COST_FRAGILE"
    return "NO_EDGE"


def load(path):
    with open(path) as f:
        return json.load(f)


def main():
    np.random.seed(42)
    art = load(ARTIFACT)
    assert art["dataset_id"] == DATASET_ID
    assert art["lookbacks"] == list(LOOKBACKS)
    assert art["cost_levels"] == COST_NAMES

    all_ok = True

    # ---- Gate 1: zero-cost cross-consistency vs momentum_lookback_sweep ----
    print("=== Gate 1: zero-cost column cross-consistency vs momentum_lookback_sweep_results.json ===")
    sweep = load(SWEEP_ARTIFACT)
    sw_lp = sweep["per_asset"]
    zc = art["per_cost"]["zero"]
    g1_bad = 0
    for ticker in art["universe"]["ticker_order"]:
        for lb in LOOKBACKS:
            pub = zc[ticker][str(lb)]
            ref = sw_lp[ticker][str(lb)]
            ok = (pub["medians"] == ref["medians"]
                  and pub["null_medians"] == ref["null_medians"]
                  and pub["verdict"] == ref["verdict"]
                  and pub["segments"] == ref["segments"])
            if not ok:
                g1_bad += 1
                all_ok = False
                print("  MISMATCH {} lb={}: art {} vs ref {}".format(
                    ticker, lb,
                    (pub["medians"], pub["null_medians"], pub["verdict"]),
                    (ref["medians"], ref["null_medians"], ref["verdict"])))
    if g1_bad == 0:
        print("  all 10 tickers x 3 lookbacks -> MATCH (zero cost reproduces admitted evidence)")
    else:
        print("  {} mismatches".format(g1_bad))

    # ---- Gate 2: fresh recomputation for AMZN, JPM, TSLA, all costs/lookbacks ----
    print("\n=== Gate 2: fresh walk_forward + noise_benchmark (AMZN, JPM, TSLA; all costs/lookbacks) ===")
    subset = ["AMZN", "JPM", "TSLA"]
    g2_bad = 0
    for ticker in subset:
        bars, dates = bt.load_ticker(ticker)
        closes = bars.closes_array()
        labels = vol_blocks(closes, N_BLOCKS, WINDOW)
        runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
        lbls = [lab for lab, _, _ in runs]
        for cost in COST_NAMES:
            for lb in LOOKBACKS:
                cand = []
                null = []
                nf = None
                for lab, s, e in runs:
                    m, n, nf = fresh_segment_result(bars, s, e, lb, COST_CONFIGS[cost])
                    cand.append(round(m, 3))
                    null.append(round(n, 3))
                pub = art["per_cost"][cost][ticker][str(lb)]
                ok = (cand == pub["medians"] and null == pub["null_medians"]
                      and lbls == pub["segments"])
                if not ok:
                    g2_bad += 1
                    all_ok = False
                    print("  MISMATCH {} cost={} lb={}".format(ticker, cost, lb))
                    print("    cand {} vs {}".format(cand, pub["medians"]))
                    print("    null {} vs {}".format(null, pub["null_medians"]))
    if g2_bad == 0:
        print("  all 3 assets x 3 costs x 3 lookbacks -> MATCH")
    else:
        print("  {} mismatches".format(g2_bad))

    # ---- Gate 3: verdict + classification reproducibility (from fresh values) ----
    print("\n=== Gate 3: verdict + cost-robustness classification reproducibility ===")
    g3_bad = 0
    for ticker in subset:
        bars, dates = bt.load_ticker(ticker)
        closes = bars.closes_array()
        labels = vol_blocks(closes, N_BLOCKS, WINDOW)
        runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
        n_edge = {c: 0 for c in COST_NAMES}
        for cost in COST_NAMES:
            for lb in LOOKBACKS:
                cand, null, nf = [], [], None
                for lab, s, e in runs:
                    m, n, nf = fresh_segment_result(bars, s, e, lb, COST_CONFIGS[cost])
                    cand.append(m)
                    null.append(n)
                v = regenerate_verdict(cand, null)
                pub_v = art["per_cost"][cost][ticker][str(lb)]["verdict"]
                if v != pub_v:
                    g3_bad += 1
                    all_ok = False
                    print("  VERDICT MISMATCH {} cost={} lb={}: fresh {} vs art {}".format(
                        ticker, cost, lb, v, pub_v))
                if framework_edge(v, [round(x, 3) for x in cand]) == "EDGE":
                    n_edge[cost] += 1
        cls = classify(n_edge)
        pub_cls = art["universe"]["per_asset"][ticker]["cost_robustness_verdict"]
        if cls != pub_cls:
            g3_bad += 1
            all_ok = False
            print("  CLASS MISMATCH {}: fresh {} vs art {}".format(ticker, cls, pub_cls))
        else:
            print("  {}: n_edge={} -> {} MATCH".format(ticker, n_edge, cls))
    if g3_bad == 0:
        print("  all subset verdicts + classifications reproduce")

    # ---- Gate 4: determinism of the fresh path ----
    print("\n=== Gate 4: determinism (fresh path run twice) ===")
    bars, dates = bt.load_ticker("AMZN")
    closes = bars.closes_array()
    labels = vol_blocks(closes, N_BLOCKS, WINDOW)
    runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
    r1 = [round(fresh_segment_result(bars, s, e, 5, COST_CONFIGS["conservative"])[0], 3)
          for lab, s, e in runs]
    r2 = [round(fresh_segment_result(bars, s, e, 5, COST_CONFIGS["conservative"])[0], 3)
          for lab, s, e in runs]
    det_ok = r1 == r2
    print("  AMZN conservative lookback 5 r1: {}; r2: {} -> {}".format(
        r1, r2, "identical" if det_ok else "DIFFERENT"))
    if not det_ok:
        all_ok = False
        print("  [FAIL] fresh path not deterministic")

    print()
    if all_ok:
        print("All independent gates PASS: zero-cost column reproduces the "
              "admitted evidence, fresh recomputation matches every subset "
              "cell, verdicts/classifications reproduce, and the fresh path is "
              "deterministic.")
    else:
        print("MISMATCH FOUND: the cost-sensitivity artifact does not reproduce "
              "via the independent path. Investigate before recording results.")
        sys.exit(1)
    print("NOTE: research/simulation only. No live trading or production "
          "execution. Momentum cost-sensitivity independent verification: "
          "exploratory simulation.")


if __name__ == "__main__":
    main()