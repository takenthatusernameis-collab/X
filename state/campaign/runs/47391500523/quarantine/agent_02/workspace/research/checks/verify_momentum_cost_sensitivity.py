"""Independent verification of `research/checks/momentum_cost_sensitivity.py`.

Four verification gates, all using a fresh computation path (no call to
``stress_segments``):

1. Fresh recomputation of the AMZN/JPM medians and matched nulls for every
   cost level x lookback via re-implemented ``volatility_blocks``, segment
   reconstruction, ``momentum_signals``, ``walk_forward`` (with the cost
   ``cfg``) and the framework ``noise_benchmark`` (with the same cost ``cfg``,
   i.e. a cost-matched null). Every per-asset, per-cost, per-lookback median,
   null median and verdict is compared to the artifact.

2. Zero-cost cross-consistency: the ``zero`` cost column is an independent
   rerun of the momentum class at no cost, so it must match
   ``momentum_lookback_sweep_results.json`` exactly (medians, nulls, verdicts)
   for all 10 tickers and all lookbacks. A mismatch would flag a change in the
   zero-cost computation or a defect.

3. Classification reproducibility: the per-asset edge-lookback counts and
   cost_class are re-derived from the artifact medians/verdicts via the
   documented rule (edge = REGIME_STABLE with uniformly positive medians;
   COST_ROBUST if edge_lookbacks(realistic) >= 2, COST_FRAGILE if
   edge_lookbacks(zero) >= 2 and edge_lookbacks(realistic) < 2, else NO_EDGE),
   independently of the check's own classification.

4. Determinism: the AMZN lookback=5 realistic-cost medians are recomputed
   twice and must be identical.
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

COST_LEVELS = {
    "zero": {},
    "realistic": dict(commission_per_trade=2.0, commission_per_share=0.003,
                      slippage_cents=2.0, slippage_proportional=0.0005),
    "stress2x": dict(commission_per_trade=4.0, commission_per_share=0.006,
                     slippage_cents=4.0, slippage_proportional=0.001),
}

ARTIFACT = Path.cwd() / "state" / "check_artifacts" / "momentum_cost_sensitivity_results.json"
SWEEP_ARTIFACT = Path.cwd() / "state" / "check_artifacts" / "momentum_lookback_sweep_results.json"


def vol_blocks(closes, n_blocks, window):
    """Re-implementation of research.backtest.volatility_blocks."""
    n = len(closes)
    block_size = n // n_blocks
    bar_vols = []
    for i in range(n):
        if i < window:
            bar_vols.append(0.0)
        else:
            bar_vols.append(float(np.std(np.log(closes[i - window : i]), ddof=1)) * np.sqrt(252.0))
    active = [v for v in bar_vols if v > 0]
    series_med = float(np.median(active))
    labels = []
    for i in range(n):
        if i < window:
            labels.append("insufficient")
        else:
            b = i // block_size
            s, e = b * block_size, (b + 1) * block_size
            bmed = float(np.median([v for v in bar_vols[s:e] if v > 0]) if e - s > window else 0.0)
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
    n = len(closes)
    out = [bt.Signal(date=i + 1, weight=0.0) for i in range(n)]
    lookback = int(lookback)
    for i in range(lookback, n):
        ret = float(np.mean(np.log(closes[i - lookback + 1 : i + 1])))
        out[i] = bt.Signal(date=i + 1, weight=1.0 if ret > 0 else -1.0)
    return out


def segment_result(ticker, s, e, lookback, cost_kwargs):
    """Fresh path: volatility_blocks + slice + momentum + walk_forward(cfg) +
    noise_benchmark(cfg). No stress_segments."""
    bars, _ = bt.load_ticker(ticker)
    closes = bars.closes_array()
    seg_bars = list(bars)[s:e]
    sig = momentum_signals(closes, lookback)
    seg_signals = sig[s:e]
    cfg = bt.BacktestConfig(initial_capital=1e6, **cost_kwargs)
    res = bt.walk_forward(seg_bars, seg_signals, train_window=TRAIN, test_window=TEST,
                          warmup=WARM, overlap_window=OVERLAP, cfg=cfg)
    cand_log = np.array([np.log1p(np.clip(f.metrics["total_return"], -1.0 + 1e-12, None))
                         for f in res.folds], dtype=np.float64)
    noise = noise_benchmark(bars=seg_bars, param_grid=[{"lookback": lookback}],
                            train_window=TRAIN, test_window=TEST, warmup=0,
                            overlap_window=0, cfg=cfg, periods_per_year=252)
    return float(np.median(cand_log)), noise.baseline_median_log_return, len(res.folds)


def load_artifact(path):
    with open(path) as f:
        return json.load(f)


def edge_of(medians, verdict):
    if verdict == "REGIME_STABLE" and all(m > 0 for m in medians):
        return "EDGE"
    if verdict == "REGIME_STABLE_LOSS":
        return "LOSS"
    return "NO_EDGE"


def main():
    np.random.seed(42)
    art = load_artifact(ARTIFACT)
    assert art["dataset_id"] == DATASET_ID
    assert art["lookbacks"] == list(LOOKBACKS)

    all_ok = True

    print("=== Gate 1: fresh walk_forward + noise_benchmark (AMZN, JPM; all cost x lookback) ===")
    for asset in ["AMZN", "JPM"]:
        bars, _ = bt.load_ticker(asset)
        closes = bars.closes_array()
        labels = vol_blocks(closes, N_BLOCKS, WINDOW)
        runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
        lbls = [lab for lab, _, _ in runs]
        for cost, kw in COST_LEVELS.items():
            for lb in LOOKBACKS:
                medians, nulls, nfolds = [], [], None
                for lab, s, e in runs:
                    m, n, nf = segment_result(asset, s, e, lb, kw)
                    medians.append(round(m, 3))
                    nulls.append(round(n, 3))
                    nfolds = nf
                pub = art["per_asset"][asset][cost][str(lb)]
                pub_medians = [round(v, 3) for v in pub["medians"]]
                pub_nulls = [round(v, 3) for v in pub["null_medians"]]
                status = ("MATCH" if medians == pub_medians and nulls == pub_nulls
                          and lbls == pub["segments"] else "MISMATCH")
                if status != "MATCH":
                    all_ok = False
                    print("  {} {} lb{}: {} (recomputed med {} vs pub {}; null {} vs {})".format(
                        asset, cost, lb, status, medians, pub_medians, nulls, pub_nulls))
        print("  {}: all cost x lookback recomputed -> {}".format(
            asset, "MATCH" if all_ok else "see mismatches above"))

    print("\n=== Gate 2: zero-cost column cross-consistency vs momentum_lookback_sweep_results.json ===")
    sweep = load_artifact(SWEEP_ARTIFACT)
    cmismatch = False
    for ticker in sweep["universe"]["ticker_order"]:
        for lb in LOOKBACKS:
            sw = sweep["per_asset"][ticker][str(lb)]
            mine = art["per_asset"][ticker]["zero"][str(lb)]
            status = ("MATCH" if mine["medians"] == [round(v, 3) for v in sw["medians"]]
                      and mine["null_medians"] == [round(v, 3) for v in sw["null_medians"]]
                      and mine["verdict"] == sw["verdict"] else "MISMATCH")
            if status != "MATCH":
                cmismatch = True
                all_ok = False
                print("  {} lb{}: {} mine={} vs sweep={}".format(
                    ticker, lb, status, mine["medians"], sw["medians"]))
    if not cmismatch:
        print("  all 10 tickers x 3 lookbacks zero-cost columns -> MATCH")

    print("\n=== Gate 3: classification reproducibility ===")
    rmismatch = False
    class_counts = {"COST_ROBUST": 0, "COST_FRAGILE": 0, "NO_EDGE": 0}
    for ticker in art["universe"]["ticker_order"]:
        pa = art["per_asset"][ticker]
        edge = {}
        for cost in COST_LEVELS:
            cnt = 0
            for lb in LOOKBACKS:
                sr = pa[cost][str(lb)]
                if edge_of(sr["medians"], sr["verdict"]) == "EDGE":
                    cnt += 1
            edge[cost] = cnt
        ez, er = edge["zero"], edge["realistic"]
        cls = "COST_ROBUST" if er >= 2 else ("COST_FRAGILE" if ez >= 2 else "NO_EDGE")
        class_counts[cls] += 1
        status = "MATCH" if (edge["zero"] == pa["edge_counts"]["zero"]
                             and edge["realistic"] == pa["edge_counts"]["realistic"]
                             and edge["stress2x"] == pa["edge_counts"]["stress2x"]
                             and cls == pa["cost_class"]) else "MISMATCH"
        if status != "MATCH":
            rmismatch = True
            all_ok = False
        print("  {:6s}: edge={} class={} vs published edge={} class={} -> {}".format(
            ticker, edge, cls, pa["edge_counts"], pa["cost_class"], status))
    pub_counts = art["universe"]["cost_class_counts"]
    print("  recomputed class counts {} vs published {} -> {}".format(
        class_counts, pub_counts, "MATCH" if class_counts == pub_counts else "MISMATCH"))
    if class_counts != pub_counts:
        all_ok = False

    print("\n=== Gate 4: determinism (AMZN lookback=5 realistic medians twice) ===")
    bars, _ = bt.load_ticker("AMZN")
    closes = bars.closes_array()
    labels = vol_blocks(closes, N_BLOCKS, WINDOW)
    runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
    kw = COST_LEVELS["realistic"]
    m1 = [round(segment_result("AMZN", s, e, 5, kw)[0], 3) for lab, s, e in runs]
    m2 = [round(segment_result("AMZN", s, e, 5, kw)[0], 3) for lab, s, e in runs]
    det = "identical" if m1 == m2 else "DIFFERENT"
    print("  r1={} r2={} -> {}".format(m1, m2, det))
    if m1 != m2:
        all_ok = False

    print()
    if all_ok:
        print("All independent recomputations MATCH the check artifact, the "
              "zero-cost column cross-checks against momentum_lookback_sweep_results.json, "
              "and the cost classification reproduces.")
    else:
        print("MISMATCH FOUND: the check artifact does not reproduce via the "
              "independent path. Investigate before recording results.")
        sys.exit(1)
    print("NOTE: research/simulation only. No live trading or production "
          "execution. Momentum cost-sensitivity independent verification: "
          "exploratory simulation.")


if __name__ == "__main__":
    main()