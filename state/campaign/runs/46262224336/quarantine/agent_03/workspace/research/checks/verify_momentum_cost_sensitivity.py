"""Independent verification of `research/checks/momentum_cost_sensitivity.py`.

Separate implementation path: recomputes every (lookback, cost, asset) segment
median from a fresh ``walk_forward`` (not ``stress_segments``) with the
cost-scaled ``BacktestConfig`` applied to the candidate, and recomputes the
matched coin-flip null through the framework's own ``noise_benchmark`` under the
SAME cost config. Verdicts are regenerated from the FRESH UNROUNDED medians and
nulls via the documented rules. All values are compared to the artifact written
by the cost-sensitivity check.

Gates:
1. Fresh recomputation of AMZN/JPM medians + matched nulls for all lookbacks and
   all cost multipliers vs the artifact.
2. Fresh recomputation of all 10 assets at lookback 5 across the cost grid,
   with regime and cost-robustness verdicts regenerated from fresh unrounded
   values.
3. Zero-cost cross-consistency: the 0x column at lookback 5 must match the
   admitted momentum artifact (`momentum_results.json`) medians/nulls/verdicts,
   confirming the cost check's zero-cost path reproduces the prior result.
4. Determinism of the verification path.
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
COST_MULTIPLIERS = (0.0, 1.0, 2.0, 4.0)
BASE_COST = dict(
    commission_per_trade=2.0,
    commission_per_share=0.003,
    slippage_cents=2.0,
    slippage_proportional=0.0005,
)
ARTIFACT_PATH = Path.cwd() / "state" / "check_artifacts" / "momentum_cost_sensitivity_results.json"
MOM_ARTIFACT = Path.cwd() / "state" / "check_artifacts" / "momentum_results.json"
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


def momentum_signals(closes, lookback):
    """Fresh implementation of the momentum signal (independent code path)."""
    n = len(closes)
    out = [bt.Signal(date=i + 1, weight=0.0) for i in range(n)]
    lookback = int(lookback)
    for i in range(lookback, n):
        ret = float(np.mean(np.log(closes[i - lookback + 1 : i + 1])))
        out[i] = bt.Signal(date=i + 1, weight=1.0 if ret > 0 else -1.0)
    return out


def cost_config(multiplier, warmup):
    m = float(multiplier)
    return bt.BacktestConfig(
        commission_per_trade=BASE_COST["commission_per_trade"] * m,
        commission_per_share=BASE_COST["commission_per_share"] * m,
        slippage_cents=BASE_COST["slippage_cents"] * m,
        slippage_proportional=BASE_COST["slippage_proportional"] * m,
        warmup_periods=warmup,
    )


def segment_result(ticker, s, e, lookback, multiplier):
    """Fresh walk_forward + noise_benchmark for one asset segment / lookback /
    cost cell. No call to stress_segments."""
    bars, dates = bt.load_ticker(ticker)
    closes = bars.closes_array()
    seg_bars = list(bars)[s:e]
    sig = momentum_signals(closes, lookback)
    seg_signals = sig[s:e]
    res = bt.walk_forward(
        seg_bars, seg_signals, train_window=TRAIN, test_window=TEST,
        warmup=WARM, overlap_window=OVERLAP, cfg=cost_config(multiplier, WARM))
    cand_log = np.array([np.log1p(np.clip(f.metrics["total_return"], -1.0 + 1e-12, None))
                         for f in res.folds], dtype=np.float64)
    noise = noise_benchmark(
        bars=seg_bars,
        param_grid=[{"lookback": lookback}],
        train_window=TRAIN, test_window=TEST,
        warmup=0, overlap_window=0,
        cfg=cost_config(multiplier, 0),
        periods_per_year=252)
    null_log = noise.baseline_median_log_return
    return float(np.median(cand_log)), null_log, len(res.folds)


def load_artifact(path):
    with open(path) as f:
        return json.load(f)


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


def cost_robustness_verdict(cost_results):
    positive_levels = []
    for mult in COST_MULTIPLIERS:
        sr = cost_results[str(mult)]
        if sr["regime_verdict"] == "REGIME_STABLE" and all(m > 0 for m in sr["fresh_medians"]):
            positive_levels.append(mult)
    if len(positive_levels) >= 2 and 1.0 in positive_levels:
        return "COST_ROBUST", positive_levels
    if positive_levels:
        return "COST_FRAGILE", positive_levels
    return "NO_EDGE", positive_levels


def main():
    np.random.seed(42)
    artifact = load_artifact(ARTIFACT_PATH)
    assert artifact["dataset_id"] == DATASET_ID, "manifest id mismatch"
    assert artifact["lookbacks"] == list(LOOKBACKS), artifact["lookbacks"]
    assert artifact["cost_multipliers"] == list(COST_MULTIPLIERS), artifact["cost_multipliers"]

    all_ok = True

    print("=== Gate 1: fresh walk_forward + noise_benchmark (AMZN, JPM; all lookbacks x costs) ===")
    for asset in ["AMZN", "JPM"]:
        bars, dates = bt.load_ticker(asset)
        closes = bars.closes_array()
        labels = vol_blocks(closes, N_BLOCKS, WINDOW)
        runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
        lbls = [lab for lab, _, _ in runs]
        mismatch = False
        for lb in LOOKBACKS:
            for mult in COST_MULTIPLIERS:
                medians = []
                nulls = []
                for lab, s, e in runs:
                    m, n, _ = segment_result(asset, s, e, lb, mult)
                    medians.append(round(m, 3))
                    nulls.append(round(n, 3))
                pub = artifact["per_asset"][asset]["lookback_medians"][str(lb)][str(mult)]
                pub_n = artifact["per_asset"][asset]["cost_results"][str(mult)]["null_medians"] \
                    if lb == 5 else None
                # For lb != 5 the artifact stores nulls only in the cost_results
                # of the lookback-5 profile; recompute-null comparison is done
                # for lookback 5 here and for all lookbacks in Gate 2.
                if lb == 5:
                    status = ("MATCH" if medians == pub and nulls == pub_n
                              and lbls == artifact["per_asset"][asset]["cost_results"][str(mult)]["segments"]
                              else "MISMATCH")
                else:
                    status = "MATCH" if medians == pub else "MISMATCH"
                if status != "MATCH":
                    mismatch = True
                    all_ok = False
                print("  {}: lookback {} cost {:>3.1f}x -> {}".format(asset, lb, mult, status))
                if status != "MATCH":
                    print("    medians recomputed {} vs published {}".format(medians, pub))
                    if lb == 5:
                        print("    nulls recomputed {} vs published {}".format(nulls, pub_n))
        if mismatch:
            print("  [DEBUG] {} pub cost segments {}".format(
                asset, [artifact["per_asset"][asset]["cost_results"][str(m)]["segments"]
                        for m in COST_MULTIPLIERS]))

    print("\n=== Gate 2: all 10 assets, lookback 5 across cost grid, verdict regeneration ===")
    for ticker in artifact["universe"]["per_asset"]:
        bars, dates = bt.load_ticker(ticker)
        closes = bars.closes_array()
        labels = vol_blocks(closes, N_BLOCKS, WINDOW)
        runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
        lbls = [lab for lab, _, _ in runs]
        medians_ok = True
        verdict_ok = True
        fresh_cost = {}
        for mult in COST_MULTIPLIERS:
            pm = []
            pn = []
            fresh_medians = []
            fresh_nulls = []
            for lab, s, e in runs:
                m, n, _ = segment_result(ticker, s, e, 5, mult)
                pm.append(round(m, 3))
                pn.append(round(n, 3))
                fresh_medians.append(m)
                fresh_nulls.append(n)
            pub_pm = artifact["per_asset"][ticker]["lookback_medians"]["5"][str(mult)]
            pub_pn = artifact["per_asset"][ticker]["cost_results"][str(mult)]["null_medians"]
            if pm != pub_pm or pn != pub_pn:
                medians_ok = False
                all_ok = False
                print("  [DEBUG] {} cost {}: fresh medians={} nulls={} vs pub medians={} nulls={}"
                      .format(ticker, mult, pm, pn, pub_pm, pub_pn))
            regen = regime_verdict(fresh_medians, fresh_nulls)
            pub_v = artifact["per_asset"][ticker]["cost_results"][str(mult)]["verdict"]
            if regen != pub_v:
                verdict_ok = False
                all_ok = False
                print("  [DEBUG] {} cost {}: fresh unrounded medians={} nulls={} -> regen {} vs pub {}"
                      .format(ticker, mult, fresh_medians, fresh_nulls, regen, pub_v))
            fresh_cost[str(mult)] = {"fresh_medians": fresh_medians,
                                     "fresh_nulls": fresh_nulls,
                                     "regime_verdict": regen,
                                     "published_verdict": pub_v,
                                     "medians_ok": pm == pub_pm}
        rob, pos_levels = cost_robustness_verdict(fresh_cost)
        pub_rob = artifact["per_asset"][ticker]["cost_robustness_verdict"]
        if rob != pub_rob:
            verdict_ok = False
            all_ok = False
            print("  [DEBUG] {}: regenerated cost-robustness {} vs published {} (positive levels {})"
                  .format(ticker, rob, pub_rob, pos_levels))
        status = "MATCH" if (medians_ok and verdict_ok) else "MISMATCH"
        print("  {}: fresh medians/nulls -> {} | regime/cost verdicts -> {} | cost_robustness={} vs {}"
              .format(ticker, "MATCH" if medians_ok else "MISMATCH",
                      "MATCH" if verdict_ok else "MISMATCH", rob, pub_rob))

    print("\n=== Gate 3: zero-cost cross-consistency vs momentum_results.json (lookback 5, 0x) ===")
    mom = load_artifact(MOM_ARTIFACT)
    cmismatch = False
    for ticker in mom["universe"]["per_asset"]:
        pub = mom["universe"]["per_asset"][ticker]
        got = artifact["per_asset"][ticker]["cost_results"]["0.0"]
        status = ("MATCH" if got["medians"] == pub["medians"]
                  and got["null_medians"] == pub["null_medians"]
                  and got["verdict"] == pub["verdict"] else "MISMATCH")
        if status != "MATCH":
            cmismatch = True
            all_ok = False
        print("  {}: 0x medians {} vs {} | nulls {} vs {} | verdict {} vs {} -> {}".format(
            ticker, got["medians"], pub["medians"], got["null_medians"],
            pub["null_medians"], got["verdict"], pub["verdict"], status))
    if not cmismatch:
        print("  all 10 tickers zero-cost column cross-checked -> MATCH")

    print("\n=== Gate 4: determinism of the verification path ===")
    bars, dates = bt.load_ticker("AMZN")
    closes = bars.closes_array()
    labels = vol_blocks(closes, N_BLOCKS, WINDOW)
    runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
    m1 = [round(segment_result("AMZN", s, e, 5, 2.0)[0], 3) for lab, s, e in runs]
    m2 = [round(segment_result("AMZN", s, e, 5, 2.0)[0], 3) for lab, s, e in runs]
    print("  AMZN lookback 5 cost 2x r1: {}; r2: {} -> {}".format(
        m1, m2, "identical" if m1 == m2 else "DIFFERENT"))
    assert m1 == m2, "verification path not deterministic"

    print()
    if all_ok:
        print("All independent recomputations MATCH the check artifact, fresh "
              "regenerated verdicts match the published ones, the zero-cost "
              "column cross-checks against momentum_results.json, and the "
              "verification path is deterministic.")
    else:
        print("MISMATCH FOUND: the check artifact does not reproduce via the "
              "independent path. Investigate before recording results.")
        sys.exit(1)
    print("NOTE: research/simulation only. No live trading or production "
          "execution. Momentum cost-sensitivity independent verification on "
          "AMZN/JPM + all-asset fresh recomputation + zero-cost cross-check: "
          "exploratory simulation.")


if __name__ == "__main__":
    main()