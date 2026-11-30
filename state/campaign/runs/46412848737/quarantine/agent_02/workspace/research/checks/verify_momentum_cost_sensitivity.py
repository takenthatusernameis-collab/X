"""Independent verification of `research/checks/momentum_cost_sensitivity.py`.

Four verification gates, all using fresh code paths that do not call the
check's own functions:

1. Fresh recomputation (AMZN, JPM; all cost levels x lookbacks): volatility
   blocks, segment reconstruction, momentum signals, candidate walk_forward,
   and the framework ``noise_benchmark`` are re-implemented / re-invoked with
   the SAME cost ``cfg`` (cost-matched null). Every per-asset, per-cost,
   per-lookback median and null median is compared to the artifact.

2. Zero-cost cross-consistency: the artifact's zero-cost column must match
   ``momentum_lookback_sweep_results.json`` exactly (medians, null medians,
   verdicts, segments) for every ticker and lookback.

3. Classification reproducibility: the per-asset cost-robustness class and the
   lookback-5 EDGE survival counts are re-derived from the artifact's stored
   medians/nulls/verdicts via the documented rule, independently of the
   check's own verdict computation.

4. Determinism: the AMZN lookback-5 medians are recomputed twice at each cost
   level and must be identical.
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
COST_ORDER = ["zero", "realistic", "conservative"]
COST_GRID = {
    "zero": {},
    "realistic": {
        "commission_per_trade": 2.0,
        "commission_per_share": 0.003,
        "slippage_cents": 2.0,
        "slippage_proportional": 0.0005,
    },
    "conservative": {
        "commission_per_trade": 4.0,
        "commission_per_share": 0.006,
        "slippage_cents": 4.0,
        "slippage_proportional": 0.001,
    },
}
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


def segment_result(ticker, s, e, lookback, cfg):
    """Fresh walk_forward + noise_benchmark for one asset segment/lookback/cost.

    No call to stress_segments: candidate via walk_forward, null via the
    framework noise_benchmark, both with the same cost cfg.
    """
    bars, dates = bt.load_ticker(ticker)
    closes = bars.closes_array()
    seg_bars = list(bars)[s:e]
    sig = momentum_signals(closes, lookback)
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
        warmup=0, overlap_window=0, cfg=cfg, periods_per_year=252)
    return float(np.median(cand_log)), noise.baseline_median_log_return, len(res.folds)


def load_artifact(path):
    with open(path) as f:
        return json.load(f)


def main():
    np.random.seed(42)
    art = load_artifact(ARTIFACT)
    assert art["dataset_id"] == DATASET_ID
    assert art["lookbacks"] == list(LOOKBACKS)
    assert art["cost_order"] == COST_ORDER

    all_ok = True

    print("=== Gate 1: fresh walk_forward + noise_benchmark (AMZN, JPM; all costs x lookbacks) ===")
    for asset in ["AMZN", "JPM"]:
        bars, dates = bt.load_ticker(asset)
        closes = bars.closes_array()
        labels = vol_blocks(closes, N_BLOCKS, WINDOW)
        runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
        lbls = [lab for lab, _, _ in runs]
        for cname in COST_ORDER:
            cfg = bt.BacktestConfig(initial_capital=1e6, **COST_GRID[cname])
            for lb in LOOKBACKS:
                medians, nulls, nfolds = [], [], None
                for lab, s, e in runs:
                    m, n, nf = segment_result(asset, s, e, lb, cfg)
                    medians.append(round(m, 3))
                    nulls.append(round(n, 3))
                    nfolds = nf
                pub = art["per_asset"][asset]["cost_profiles"][cname][str(lb)]
                pub_medians = [round(v, 3) for v in pub["medians"]]
                pub_nulls = [round(v, 3) for v in pub["null_medians"]]
                status = ("MATCH"
                          if medians == pub_medians
                          and nulls == pub_nulls
                          and lbls == pub["segments"]
                          else "MISMATCH")
                if status != "MATCH":
                    all_ok = False
                    print("  {} cost={} lookback={} segments={} -> {}".format(
                        asset, cname, lb, lbls, status))
                    print("    medians recomputed {} vs published {}".format(medians, pub_medians))
                    print("    nulls  recomputed {} vs published {}".format(nulls, pub_nulls))
        print("  {}: all cost x lookback recomputations checked".format(asset))

    print("\n=== Gate 2: zero-cost column cross-consistency vs momentum_lookback_sweep_results.json ===")
    prior = load_artifact(LOOKBACK_ARTIFACT)
    cmismatch = False
    for ticker in prior["per_asset"]:
        for lb in LOOKBACKS:
            pub = prior["per_asset"][ticker][str(lb)]
            cur = art["per_asset"][ticker]["cost_profiles"]["zero"][str(lb)]
            status = ("MATCH" if (cur["medians"] == pub["medians"]
                                  and cur["null_medians"] == pub["null_medians"]
                                  and cur["verdict"] == pub["verdict"]
                                  and cur["segments"] == pub["segments"])
                      else "MISMATCH")
            if status != "MATCH":
                cmismatch = True
                all_ok = False
                print("  {} lookback {} -> {}".format(ticker, lb, status))
    if not cmismatch:
        print("  all 10 tickers x 3 lookbacks zero-cost columns -> MATCH")

    print("\n=== Gate 3: cost-robustness classification reproducibility ===")
    def verdict_of(medians, null_medians, verdict):
        # Re-derive the stored verdict from medians/nulls to confirm the stored
        # verdict is consistent with the documented rule (0.05 band, 2x null).
        cand_disp = float(np.std(np.array(medians)))
        null_disp = float(np.std(np.array(null_medians)))
        if all(abs(m) <= 0.05 for m in medians):
            return "CONSISTENT_WITH_NOISE"
        if cand_disp > 2.0 * null_disp:
            return "REGIME_DEPENDENT"
        if all(m < 0 for m in medians):
            return "REGIME_STABLE_LOSS"
        return "REGIME_STABLE"

    def edge_or_not(medians, verdict):
        if verdict == "REGIME_STABLE" and all(m > 0 for m in medians):
            return "EDGE"
        if verdict == "REGIME_STABLE_LOSS":
            return "LOSS"
        return "NO_EDGE"

    rmismatch = False
    counts = {"COST_ROBUST": 0, "COST_DEGRADES": 0, "NO_ROBUST_EDGE": 0}
    lb5_survival = {c: 0 for c in COST_ORDER}
    for ticker in art["universe"]["ticker_order"]:
        rob_by_cost = {}
        for cname in COST_ORDER:
            edge_counts = {"EDGE": 0, "LOSS": 0, "NO_EDGE": 0}
            for lb in LOOKBACKS:
                cp = art["per_asset"][ticker]["cost_profiles"][cname][str(lb)]
                v = verdict_of(cp["medians"], cp["null_medians"], cp["verdict"])
                if v != cp["verdict"]:
                    rmismatch = True
                    all_ok = False
                    print("  VERDICT MISMATCH {} cost={} lb={}: derived {} vs stored {}"
                          .format(ticker, cname, lb, v, cp["verdict"]))
                edge_counts[edge_or_not(cp["medians"], cp["verdict"])] += 1
            rob = ("ROBUST" if edge_counts["EDGE"] >= 2
                   else ("SENSITIVE" if edge_counts["EDGE"] == 1 else "NO_EDGE"))
            rob_by_cost[cname] = rob
            lb5 = art["per_asset"][ticker]["cost_profiles"][cname]["5"]
            if edge_or_not(lb5["medians"], lb5["verdict"]) == "EDGE":
                lb5_survival[cname] += 1
        zero = rob_by_cost["zero"]
        if zero != "ROBUST":
            cls = "NO_ROBUST_EDGE"
        elif all(rob_by_cost[c] == "ROBUST" for c in COST_ORDER):
            cls = "COST_ROBUST"
        else:
            cls = "COST_DEGRADES"
        counts[cls] += 1
        pub_cls = art["per_asset"][ticker]["cost_robustness"]
        pub_rob = art["per_asset"][ticker]["robustness_by_cost"]
        status = "MATCH" if (cls == pub_cls and rob_by_cost == pub_rob) else "MISMATCH"
        if status != "MATCH":
            rmismatch = True
            all_ok = False
        print("  {}: rob={} class={} vs published rob={} class={} -> {}".format(
            ticker, rob_by_cost, cls, pub_rob, pub_cls, status))
    pub_counts = art["universe"]["cost_robustness_counts"]
    pub_surv = art["universe"]["lookback5_edge_survival"]
    if counts != pub_counts or lb5_survival != pub_surv:
        rmismatch = True
        all_ok = False
        print("  SUMMARY MISMATCH: derived counts {} survival {} vs published counts {} survival {}"
              .format(counts, lb5_survival, pub_counts, pub_surv))
    else:
        print("  derived counts {} and lookback-5 survival {} MATCH published"
              .format(counts, lb5_survival))

    print("\n=== Gate 4: determinism (AMZN lookback 5, all costs, recomputed twice) ===")
    bars, dates = bt.load_ticker("AMZN")
    closes = bars.closes_array()
    labels = vol_blocks(closes, N_BLOCKS, WINDOW)
    runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
    for cname in COST_ORDER:
        cfg = bt.BacktestConfig(initial_capital=1e6, **COST_GRID[cname])
        m1 = [round(segment_result("AMZN", s, e, 5, cfg)[0], 3) for lab, s, e in runs]
        m2 = [round(segment_result("AMZN", s, e, 5, cfg)[0], 3) for lab, s, e in runs]
        ok = m1 == m2
        if not ok:
            all_ok = False
        print("  cost={}: r1={} r2={} -> {}".format(cname, m1, m2, "identical" if ok else "DIFFERENT"))
        assert ok, "verification path not deterministic"

    print()
    if all_ok:
        print("All independent recomputations MATCH the check artifact, the "
              "zero-cost column cross-checks against momentum_lookback_sweep_results.json, "
              "the cost-robustness classification reproduces, and the path is deterministic.")
    else:
        print("MISMATCH FOUND: the check artifact does not reproduce via the "
              "independent path. Investigate before recording results.")
        sys.exit(1)
    print("NOTE: research/simulation only. No live trading or production "
          "execution. Momentum cost-sensitivity independent verification: "
          "exploratory simulation.")


if __name__ == "__main__":
    main()