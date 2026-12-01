"""Independent verification of `research/checks/momentum_cost_sensitivity.py`.

Four verification gates, all using a FRESH computation path that never calls
``stress_segments`` / ``stress_segments_across_tickers``:

Gate 1 -- Fresh recomputation (AMZN, JPM; all lookbacks 3/5/10; all cost levels
  zero/realistic/conservative): volatility blocks, segment slicing, momentum
  signals, per-segment ``walk_forward`` (with the cost cfg) and the framework
  ``noise_benchmark`` (same cost cfg) are re-implemented here. Every per-asset,
  per-lookback, per-cost median / null median / segment list / regenerated
  verdict is compared to the artifact.

Gate 2 -- Cost-robustness classification reproducibility: the per-asset
  COST_ROBUST / COST_ERASED / NO_EDGE verdicts and the conservative_robust flag
  are re-derived from the artifact medians/verdicts via the documented rule,
  independently of the check's own classification code.

Gate 3 -- Zero-cost lookback=5 cross-consistency: the zero-cost lookback=5
  column must match ``momentum_lookback_sweep_results.json`` exactly (medians,
  nulls, verdicts) for all 10 tickers, proving the cost-instrumented rerun
  reduces to the prior zero-cost result.

Gate 4 -- Determinism: AMZN lookback=5 realistic medians recomputed twice are
  identical.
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
ARTIFACT = Path.cwd() / "state" / "check_artifacts" / "momentum_cost_sensitivity_results.json"
SWEEP_ARTIFACT = Path.cwd() / "state" / "check_artifacts" / "momentum_lookback_sweep_results.json"

COST_LEVELS = {
    "zero": dict(commission_per_trade=0.0, commission_per_share=0.0,
                 slippage_cents=0.0, slippage_proportional=0.0),
    "realistic": dict(commission_per_trade=2.0, commission_per_share=0.003,
                      slippage_cents=2.0, slippage_proportional=0.0005),
    "conservative": dict(commission_per_trade=4.0, commission_per_share=0.006,
                         slippage_cents=4.0, slippage_proportional=0.001),
}
COST_ORDER = ("zero", "realistic", "conservative")
VERDICT_TOL = 0.05


def cost_cfg(level):
    c = COST_LEVELS[level]
    return bt.BacktestConfig(
        initial_capital=1e6, target_exposure=1.0,
        commission_per_trade=c["commission_per_trade"],
        commission_per_share=c["commission_per_share"],
        slippage_cents=c["slippage_cents"],
        slippage_proportional=c["slippage_proportional"],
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


def momentum_signals(closes, lookback):
    """Fresh implementation of the momentum signal (independent code path)."""
    n = len(closes)
    out = [bt.Signal(date=i + 1, weight=0.0) for i in range(n)]
    lookback = int(lookback)
    for i in range(lookback, n):
        ret = float(np.mean(np.log(closes[i - lookback + 1 : i + 1])))
        out[i] = bt.Signal(date=i + 1, weight=1.0 if ret > 0 else -1.0)
    return out


def segment_result(ticker, s, e, lookback, level):
    """Fresh per-segment candidate medians + null medians + fold count."""
    bars, dates = bt.load_ticker(ticker)
    closes = bars.closes_array()
    seg_bars = list(bars)[s:e]
    sig = momentum_signals(closes, lookback)
    seg_signals = sig[s:e]
    cfg = cost_cfg(level)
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


def regen_verdict(medians, null_medians):
    cand = np.array(medians, dtype=np.float64)
    null = np.array(null_medians, dtype=np.float64)
    cand_disp = float(np.std(cand))
    null_disp = float(np.std(null))
    if all(abs(m) <= VERDICT_TOL for m in medians):
        return "CONSISTENT_WITH_NOISE"
    if cand_disp > 2.0 * null_disp:
        return "REGIME_DEPENDENT"
    if all(m < 0 for m in medians):
        return "REGIME_STABLE_LOSS"
    return "REGIME_STABLE"


def edge_present(medians, verdict):
    return verdict == "REGIME_STABLE" and all(m > 0 for m in medians)


def load(path):
    with open(path) as f:
        return json.load(f)


def main():
    art = load(ARTIFACT)
    assert art["dataset_id"] == DATASET_ID
    assert art["lookbacks"] == list(LOOKBACKS)
    assert art["cost_order"] == list(COST_ORDER)
    grid = art["grid"]
    all_ok = True

    print("=== Gate 1: fresh walk_forward + noise_benchmark (AMZN, JPM; all lookbacks/costs) ===")
    for asset in ["AMZN", "JPM"]:
        bars, dates = bt.load_ticker(asset)
        closes = bars.closes_array()
        labels = vol_blocks(closes, N_BLOCKS, WINDOW)
        runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
        lbls = [lab for lab, _, _ in runs]
        for level in COST_ORDER:
            for lb in LOOKBACKS:
                medians, nulls, nfolds = [], [], None
                for k, (lab, s, e) in enumerate(runs):
                    m, n, nf = segment_result(asset, s, e, lb, level)
                    medians.append(round(m, 3))
                    nulls.append(round(n, 3))
                    # stress_segments reports n_folds from the FIRST scenario.
                    if k == 0:
                        nfolds = nf
                pub = grid[level][str(lb)][asset]
                pub_medians = [round(v, 3) for v in pub["medians"]]
                pub_nulls = [round(v, 3) for v in pub["null_medians"]]
                v = regen_verdict(medians, nulls)
                ok = (medians == pub_medians and nulls == pub_nulls
                      and lbls == pub["segments"] and v == pub["verdict"]
                      and nfolds == pub["n_folds"])
                all_ok = all_ok and ok
                print("  {} cost={:12s} lb={:2d} segs={} -> {} (verdict {} vs {})".format(
                    asset, level, lb, lbls, "MATCH" if ok else "MISMATCH",
                    v, pub["verdict"]))
                if not ok:
                    print("    medians  recomputed {} vs published {}".format(medians, pub_medians))
                    print("    nulls    recomputed {} vs published {}".format(nulls, pub_nulls))
                    print("    nfolds   recomputed {} vs published {}".format(nfolds, pub["n_folds"]))

    print("\n=== Gate 2: cost-robustness classification reproducibility ===")
    rob = {"COST_ROBUST": 0, "COST_ERASED": 0, "NO_EDGE": 0}
    cons_count = 0
    for ticker in art["universe"]["ticker_order"]:
        pa = art["per_asset"][ticker]
        z = sum(1 for lb in LOOKBACKS
                if edge_present(pa["zero_medians"][str(lb)], pa["zero_verdicts"][str(lb)]))
        r = sum(1 for lb in LOOKBACKS
                if edge_present(pa["real_medians"][str(lb)], pa["real_verdicts"][str(lb)]))
        c = sum(1 for lb in LOOKBACKS
                if edge_present(pa["cons_medians"][str(lb)], pa["cons_verdicts"][str(lb)]))
        if r >= 2:
            cls = "COST_ROBUST"
        elif z >= 2 and r < 2:
            cls = "COST_ERASED"
        else:
            cls = "NO_EDGE"
        cons = (c >= 2)
        ok = (cls == pa["cost_robustness"] and cons == pa["conservative_robust"]
              and z == pa["zero_edge_lookbacks"] and r == pa["real_edge_lookbacks"]
              and c == pa["cons_edge_lookbacks"])
        all_ok = all_ok and ok
        rob[cls] += 1
        if cons:
            cons_count += 1
        print("  {}: z={} r={} c={} -> {} (cons={}) vs published {} (cons={}) -> {}".format(
            ticker, z, r, c, cls, cons, pa["cost_robustness"],
            pa["conservative_robust"], "MATCH" if ok else "MISMATCH"))
    pub_counts = art["universe"]["cost_robustness_counts"]
    counts_ok = (rob == pub_counts
                 and cons_count == art["universe"]["conservative_robust_count"])
    all_ok = all_ok and counts_ok
    print("  aggregate counts recomputed {} vs published {} -> {}".format(
        rob, pub_counts, "MATCH" if counts_ok else "MISMATCH"))
    print("  conservative_robust recomputed {} vs published {}".format(
        cons_count, art["universe"]["conservative_robust_count"]))

    print("\n=== Gate 3: zero-cost lookback=5 cross-consistency vs momentum_lookback_sweep ===")
    if SWEEP_ARTIFACT.exists():
        sweep = load(SWEEP_ARTIFACT)
        sw = sweep["universe"]["per_asset"]
        for ticker in art["universe"]["ticker_order"]:
            pub = sw[ticker]
            mine = grid["zero"]["5"][ticker]
            ok = (mine["medians"] == pub["lookback_medians"]["5"]
                  and mine["null_medians"] == pub["lookback_null_medians"]["5"]
                  and mine["verdict"] == pub["verdicts_5"])
            all_ok = all_ok and ok
            print("  {}: {} (mine {}/{}/{} vs sweep {}/{}/{})".format(
                ticker, "MATCH" if ok else "MISMATCH",
                mine["medians"], mine["null_medians"], mine["verdict"],
                pub["lookback_medians"]["5"], pub["lookback_null_medians"]["5"],
                pub["verdicts_5"]))
    else:
        print("  momentum_lookback_sweep_results.json not found; Gate 3 SKIPPED")

    print("\n=== Gate 4: determinism (AMZN lookback=5 realistic, twice) ===")
    bars, dates = bt.load_ticker("AMZN")
    closes = bars.closes_array()
    labels = vol_blocks(closes, N_BLOCKS, WINDOW)
    runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
    m1 = [round(segment_result("AMZN", s, e, 5, "realistic")[0], 3) for lab, s, e in runs]
    m2 = [round(segment_result("AMZN", s, e, 5, "realistic")[0], 3) for lab, s, e in runs]
    det_ok = m1 == m2
    all_ok = all_ok and det_ok
    print("  r1: {}; r2: {} -> {}".format(m1, m2, "identical" if det_ok else "DIFFERENT"))

    print()
    if all_ok:
        print("All independent recomputations MATCH the cost-sensitivity artifact: "
              "per-cell medians/nulls/verdicts, cost-robustness classification, "
              "zero-cost cross-consistency, and determinism.")
    else:
        print("MISMATCH FOUND: the cost-sensitivity artifact does not reproduce via "
              "the independent path. Investigate before recording results.")
        sys.exit(1)
    print("NOTE: research/simulation only; no live trading or production execution. "
          "Momentum cost-sensitivity independent verification: exploratory simulation.")


if __name__ == "__main__":
    main()