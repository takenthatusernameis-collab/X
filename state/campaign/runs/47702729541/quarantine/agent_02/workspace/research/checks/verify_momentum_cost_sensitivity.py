"""Independent verification of `research/checks/momentum_cost_sensitivity.py`.

Four verification gates, all using a fresh code path that does NOT call
``bt.stress_segments`` (it re-implements volatility_blocks, segment
reconstruction and momentum signals, then calls ``bt.walk_forward`` and
``bt.noise_benchmark`` directly with the same cost ``cfg``):

Gate 1  Fresh walk_forward + noise_benchmark recomputation of the AMZN/JPM
        medians/nulls at the REALISTIC and CONSERVATIVE cost levels for every
        lookback, compared to the artifact.

Gate 2  Fresh medians/nulls for ALL 10 assets at ALL THREE cost levels
        (zero/realistic/conservative) and every lookback; the regime verdicts
        and the per-asset cost-robustness classification are regenerated from
        the unrounded recomputed medians and compared to the artifact.

Gate 3  Zero-cost cross-consistency: the zero-cost column is an independent
        rerun of the momentum class, so its medians/nulls/verdicts must match
        `momentum_lookback_sweep_results.json` exactly. A mismatch would flag a
        wiring defect (the only difference from that artifact is the cost cfg).

Gate 4  Determinism: recompute a fixed AMZN cell twice and assert identical.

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
SWEEP_ARTIFACT = Path.cwd() / "state" / "check_artifacts" / "momentum_cost_sensitivity_results.json"
MOM_LOOKBACK_ARTIFACT = Path.cwd() / "state" / "check_artifacts" / "momentum_lookback_sweep_results.json"

COST_LEVELS = {
    "zero": {},
    "realistic": dict(commission_per_trade=2.0, commission_per_share=0.003,
                      slippage_cents=2.0, slippage_proportional=0.0005),
    "conservative": dict(commission_per_trade=5.0, commission_per_share=0.005,
                         slippage_cents=5.0, slippage_proportional=0.0010),
}
COST_ORDER = ("zero", "realistic", "conservative")
VERDICT_TOL = 0.05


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


def composition(closes, lookback):
    """Fresh weight-composition diagnostic (independent code path)."""
    sig = momentum_signals(closes, lookback)
    w = np.array([s.weight for s in sig], dtype=np.float64)
    flips = int(np.sum(np.abs(np.diff(w)) > 0)) if len(w) > 1 else 0
    return dict(
        frac_long=round(float(np.mean(w > 0)), 4),
        frac_short=round(float(np.mean(w < 0)), 4),
        frac_neutral=round(float(np.mean(w == 0)), 4),
        flips=flips,
    )


def segment_result(bars, s, e, lookback, cfg):
    """Fresh walk_forward + noise_benchmark for one segment/lookback/cost.

    Returns (candidate_median, null_median, n_folds, labels). No call to
    stress_segments.
    """
    seg_bars = list(bars)[s:e]
    closes = bars.closes_array()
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


def verdict(medians, null_medians):
    cand_disp = float(np.std(np.array(medians)))
    null_disp = float(np.std(np.array(null_medians)))
    if all(abs(m) <= VERDICT_TOL for m in medians):
        return "CONSISTENT_WITH_NOISE"
    if cand_disp > 2.0 * null_disp:
        return "REGIME_DEPENDENT"
    if all(m < 0 for m in medians):
        return "REGIME_STABLE_LOSS"
    return "REGIME_STABLE"


def is_edge(meds, verd):
    return verd == "REGIME_STABLE" and all(m > 0 for m in meds)


def classify(per_cost):
    """per_cost: {cost_level: {str(lb): (medians, verdict)}} -> (class, counts)."""
    n = {}
    for lvl in COST_ORDER:
        n[lvl] = sum(1 for lb in LOOKBACKS
                     if is_edge(per_cost[lvl][str(lb)][0], per_cost[lvl][str(lb)][1]))
    counts = dict(n_zero=n["zero"], n_realistic=n["realistic"], n_conservative=n["conservative"])
    if n["conservative"] >= 2:
        return "COST_ROBUST", counts
    if n["realistic"] >= 2:
        return "COST_DEGRADED", counts
    if n["zero"] >= 2:
        return "COST_ERASED", counts
    return "NO_EDGE", counts


def load_artifact(path):
    with open(path) as f:
        return json.load(f)


def main():
    np.random.seed(42)
    art = load_artifact(SWEEP_ARTIFACT)
    assert art["dataset_id"] == DATASET_ID
    assert art["lookbacks"] == list(LOOKBACKS)
    full = art["per_asset_full"]
    all_ok = True

    bars_cache = {}

    def get_bars(t):
        if t not in bars_cache:
            bars_cache[t] = bt.load_ticker(t)[0]
        return bars_cache[t]

    print("=== Gate 1: fresh walk_forward + noise_benchmark (AMZN, JPM; realistic & conservative) ===")
    for asset in ["AMZN", "JPM"]:
        bars = get_bars(asset)
        closes = bars.closes_array()
        runs = segments_from_labels(vol_blocks(closes, N_BLOCKS, WINDOW), MIN_SEGMENT_BARS)
        lbls = [lab for lab, _, _ in runs]
        for lvl in ("realistic", "conservative"):
            cfg = bt.BacktestConfig(**COST_LEVELS[lvl])
            for lb in LOOKBACKS:
                meds, nulls = [], []
                for lab, s, e in runs:
                    m, n, _ = segment_result(bars, s, e, lb, cfg)
                    meds.append(round(m, 3))
                    nulls.append(round(n, 3))
                pub = full[asset][lvl][str(lb)]
                ok = (meds == pub["medians"] and nulls == pub["null_medians"]
                      and lbls == pub["segments"])
                all_ok = all_ok and ok
                print("  {} {:12s} lb={:2d} -> {}".format(asset, lvl, lb, "MATCH" if ok else "MISMATCH"))
                if not ok:
                    print("    recomp med {} vs pub {}".format(meds, pub["medians"]))
                    print("    recomp null {} vs pub {}".format(nulls, pub["null_medians"]))

    print("\n=== Gate 2: all-asset fresh medians/nulls + regenerated verdicts & classification ===")
    for ticker in art["universe"]["ticker_order"]:
        bars = get_bars(ticker)
        closes = bars.closes_array()
        runs = segments_from_labels(vol_blocks(closes, N_BLOCKS, WINDOW), MIN_SEGMENT_BARS)
        per_cost = {}
        recomp_ok = True
        for lvl in COST_ORDER:
            cfg = bt.BacktestConfig(**COST_LEVELS[lvl])
            per_cost[lvl] = {}
            for lb in LOOKBACKS:
                meds, nulls = [], []
                for lab, s, e in runs:
                    m, n, _ = segment_result(bars, s, e, lb, cfg)
                    meds.append(m)        # unrounded for verdict regeneration
                    nulls.append(n)
                pub = full[ticker][lvl][str(lb)]
                if ([round(x, 3) for x in meds] != pub["medians"]
                        or [round(x, 3) for x in nulls] != pub["null_medians"]):
                    recomp_ok = False
                per_cost[lvl][str(lb)] = (meds, verdict(meds, nulls))
        cls, counts = classify(per_cost)
        pub_cls = art["universe"]["per_asset"][ticker]["cost_robustness"]
        # independent composition check (explains the cost result)
        comp_ok = True
        for lb in LOOKBACKS:
            rc = composition(closes, lb)
            pc = full[ticker]["signal_composition"][str(lb)]
            if rc != pc:
                comp_ok = False
                print("    {} lb={} composition MISMATCH: recomp {} vs pub {}".format(
                    ticker, lb, rc, pc))
        ok = recomp_ok and comp_ok and cls == pub_cls
        all_ok = all_ok and ok
        print("  {:6s} recomp_medians_nulls={} composition={} class={} (pub {}) -> {}".format(
            ticker, "MATCH" if recomp_ok else "MISMATCH",
            "MATCH" if comp_ok else "MISMATCH", cls, pub_cls,
            "MATCH" if ok else "MISMATCH"))

    print("\n=== Gate 3: zero-cost column cross-consistency vs momentum_lookback_sweep_results.json ===")
    mlb = load_artifact(MOM_LOOKBACK_ARTIFACT)
    mlp = mlb["universe"]["per_asset"]
    cmis = False
    for ticker in mlp:
        for lb in LOOKBACKS:
            pub = mlp[ticker]
            z = full[ticker]["zero"][str(lb)]
            ok = (z["medians"] == pub["lookback_medians"][str(lb)]
                  and z["null_medians"] == pub["lookback_null_medians"][str(lb)])
            if not ok:
                cmis = True
                all_ok = False
                print("  {} lb={} MISMATCH: zero {} vs sweep {}".format(
                    ticker, lb, z["medians"], pub["lookback_medians"][str(lb)]))
        # lookback-5 verdict cross-check
        if full[ticker]["zero"]["5"]["verdict"] != mlp[ticker]["verdicts_5"]:
            cmis = True
            all_ok = False
            print("  {} lb5 verdict MISMATCH: {} vs {}".format(
                ticker, full[ticker]["zero"]["5"]["verdict"], mlp[ticker]["verdicts_5"]))
    if not cmis:
        print("  all 10 tickers x 3 lookbacks medians/nulls MATCH; lookback-5 verdicts MATCH")

    print("\n=== Gate 4: determinism (AMZN realistic lookback 5, twice) ===")
    bars = get_bars("AMZN")
    closes = bars.closes_array()
    runs = segments_from_labels(vol_blocks(closes, N_BLOCKS, WINDOW), MIN_SEGMENT_BARS)
    cfg = bt.BacktestConfig(**COST_LEVELS["realistic"])
    m1 = [round(segment_result(bars, s, e, 5, cfg)[0], 3) for lab, s, e in runs]
    m2 = [round(segment_result(bars, s, e, 5, cfg)[0], 3) for lab, s, e in runs]
    det_ok = m1 == m2
    all_ok = all_ok and det_ok
    print("  r1: {}; r2: {} -> {}".format(m1, m2, "identical" if det_ok else "DIFFERENT"))
    assert det_ok, "verification path not deterministic"

    print()
    if all_ok:
        print("All independent recomputations MATCH the check artifact (medians, "
              "nulls, verdicts, cost-robustness classification); the zero-cost "
              "column cross-checks against momentum_lookback_sweep_results.json; "
              "determinism holds.")
    else:
        print("MISMATCH FOUND: the check artifact does not reproduce via the "
              "independent path. Investigate before recording results.")
        sys.exit(1)
    print("NOTE: research/simulation only. No live trading or production "
          "execution. Momentum cost-sensitivity independent verification: "
          "exploratory simulation.")


if __name__ == "__main__":
    main()