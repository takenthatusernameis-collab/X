"""Independent verification of `research/checks/momentum_cost_sensitivity.py`.

Four verification gates:

1. Fresh recomputation (separate code path) of the AMZN/JPM candidate medians
   and coin-flip null medians via re-implemented `volatility_blocks`, segment
   reconstruction, momentum signals, `walk_forward` (explicit cfg per cost
   level) and the framework `noise_benchmark` (same cfg => matched null). Every
   per-asset, per-lookback, per-cost segment median/null/verdict is recomputed
   and compared to the artifact. No call to `stress_segments`.

2. Zero-cost cross-consistency: the "zero" column is an independent rerun of
   the momentum class at zero cost, so its lookback 3/5/10 medians, nulls,
   segments and verdicts must match `momentum_lookback_sweep_results.json`
   exactly, and the lookback-5 column must also match `momentum_results.json`.

3. Classification reproducibility: the per-asset `cost_class` (REGIME_STABLE /
   candidate-median based) and `cost_drag_class` (null-independent) are
   re-derived from the artifact medians/verdicts via the documented rules,
   independently of the check's own computation.

4. Determinism: the AMZN lookback-5 candidate medians are recomputed twice.

Research / simulation only. No live trading or production execution.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import research.backtest as bt
from research.backtest.perturbation import noise_benchmark, random_signals

DATASET_ID = "yf-ohlcv-universe-2009-to-2026-10-03"
TRAIN, TEST, WARM, OVERLAP = 252, 84, 60, 60
WINDOW = 60
N_BLOCKS = 4
MIN_SEGMENT_BARS = 400
LOOKBACKS = (3, 5, 10)
DRAG_TOL = 0.01

ARTIFACT = Path.cwd() / "state" / "check_artifacts" / "momentum_cost_sensitivity_results.json"
SWEEP_ARTIFACT = Path.cwd() / "state" / "check_artifacts" / "momentum_lookback_sweep_results.json"
MOM_ARTIFACT = Path.cwd() / "state" / "check_artifacts" / "momentum_results.json"

# Fresh cost configs (must mirror the check's predeclared grid).
CFGS = {
    "zero": bt.BacktestConfig(),
    "realistic": bt.BacktestConfig(commission_per_trade=2.0, commission_per_share=0.003,
                                    slippage_cents=2.0, slippage_proportional=0.0005),
    "conservative": bt.BacktestConfig(commission_per_trade=4.0, commission_per_share=0.006,
                                       slippage_cents=4.0, slippage_proportional=0.001),
}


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


def _median_log(fold_returns):
    arr = np.array(fold_returns, dtype=np.float64)
    return float(np.median(np.log1p(np.clip(arr, -1.0 + 1e-12, None))))


def segment_result(ticker, s, e, lookback, cfg):
    """Fresh per-segment candidate median + matched null median + verdict.

    Mirrors stress_segments: candidate walk_forward uses warmup=WARM,
    overlap=OVERLAP; the coin-flip null uses warmup=0, overlap=0 and the same
    cfg (matched costs). The null seed matches the framework's deterministic
    params->seed mapping (base 42 + round(sum(params))*1000).
    """
    bars, _ = bt.load_ticker(ticker)
    closes = bars.closes_array()
    seg_bars = list(bars)[s:e]
    sig = momentum_signals(closes, lookback)
    seg_signals = sig[s:e]
    res = bt.walk_forward(seg_bars, seg_signals, train_window=TRAIN, test_window=TEST,
                          warmup=WARM, overlap_window=OVERLAP, cfg=cfg)
    cand_med = _median_log([f.metrics["total_return"] for f in res.folds])
    n_folds = len(res.folds)
    noise = noise_benchmark(seg_bars, param_grid=[{"lookback": lookback}],
                            train_window=TRAIN, test_window=TEST,
                            warmup=0, overlap_window=0, cfg=cfg)
    null_med = float(noise.baseline_median_log_return)
    return cand_med, null_med, n_folds


def overall_verdict(cand_meds, null_meds):
    cand = np.array(cand_meds, dtype=np.float64)
    null = np.array(null_meds, dtype=np.float64)
    cand_disp = float(np.std(cand))
    null_disp = float(np.std(null))
    if all(abs(m) <= bt.OUTLIER_TOL for m in cand):
        return "CONSISTENT_WITH_NOISE"
    if cand_disp > 2.0 * null_disp:
        return "REGIME_DEPENDENT"
    if all(m < 0 for m in cand):
        return "REGIME_STABLE_LOSS"
    return "REGIME_STABLE"


def lookback_verdict(medians, verdict):
    if verdict == "REGIME_STABLE" and all(m > 0 for m in medians):
        return "EDGE"
    if verdict == "REGIME_STABLE_LOSS":
        return "LOSS"
    return "NO_EDGE"


def classify_cost(edge_by_cost):
    def has_edge(level):
        return any(v == "EDGE" for v in edge_by_cost[level].values())
    if not has_edge("zero"):
        return "NO_EDGE"
    if has_edge("realistic") and has_edge("conservative"):
        return "COST_ROBUST"
    if has_edge("realistic") and not has_edge("conservative"):
        return "COST_FRAGILE"
    return "COST_ELIMINATED"


def load(path):
    with open(path) as f:
        return json.load(f)


def main():
    np.random.seed(42)
    art = load(ARTIFACT)
    assert art["dataset_id"] == DATASET_ID
    assert art["lookbacks"] == list(LOOKBACKS)
    assert art["cost_labels"] == ["zero", "realistic", "conservative"]
    all_ok = True

    print("=== Gate 1: fresh walk_forward + noise_benchmark (AMZN, JPM; all lookbacks x costs) ===")
    for asset in ["AMZN", "JPM"]:
        bars, _ = bt.load_ticker(asset)
        closes = bars.closes_array()
        labels = vol_blocks(closes, N_BLOCKS, WINDOW)
        runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
        lbls = [lab for lab, _, _ in runs]
        for cost in ("zero", "realistic", "conservative"):
            cfg = CFGS[cost]
            for lb in LOOKBACKS:
                cand, null, nf = [], [], None
                for lab, s, e in runs:
                    cm, nm, nf = segment_result(asset, s, e, lb, cfg)
                    cand.append(round(cm, 3))
                    null.append(round(nm, 3))
                verd = overall_verdict(cand, null)
                pub = art["per_asset"][asset][cost]["lookback_medians"][str(lb)]
                pubn = art["per_asset"][asset][cost]["lookback_null_medians"][str(lb)]
                pubv = art["per_asset"][asset][cost]["verdicts"][str(lb)]
                status = ("MATCH" if cand == pub and null == pubn and verd == pubv
                          else "MISMATCH")
                if status != "MATCH":
                    all_ok = False
                print(f"  {asset:5s} {cost:12s} lb{lb}: {status} "
                      f"(cand {cand} vs {pub}; null {null} vs {pubn}; verd {verd} vs {pubv})")

    print("\n=== Gate 2: zero-cost cross-consistency vs prior momentum artifacts ===")
    sweep = load(SWEEP_ARTIFACT)
    mom = load(MOM_ARTIFACT)
    for ticker in art["universe"]["ticker_order"]:
        for lb in LOOKBACKS:
            z = art["per_asset"][ticker]["zero"]
            pub = sweep["per_asset"][ticker][str(lb)]
            ok = (z["lookback_medians"][str(lb)] == pub["medians"]
                  and z["lookback_null_medians"][str(lb)] == pub["null_medians"]
                  and z["verdicts"][str(lb)] == pub["verdict"])
            if not ok:
                all_ok = False
                print(f"  {ticker} lb{lb}: MISMATCH vs lookback_sweep "
                      f"({z['lookback_medians'][str(lb)]} vs {pub['medians']}; "
                      f"{z['lookback_null_medians'][str(lb)]} vs {pub['null_medians']}; "
                      f"{z['verdicts'][str(lb)]} vs {pub['verdict']})")
        # lookback-5 vs momentum_results.json
        z5 = art["per_asset"][ticker]["zero"]
        m5 = mom["universe"]["per_asset"][ticker]
        ok5 = (z5["lookback_medians"]["5"] == m5["medians"]
               and z5["lookback_null_medians"]["5"] == m5["null_medians"]
               and z5["verdicts"]["5"] == m5["verdict"])
        if not ok5:
            all_ok = False
            print(f"  {ticker} lb5: MISMATCH vs momentum_results")
    print("  (all tickers/lookbacks cross-checked; only mismatches printed above)")

    print("\n=== Gate 3: classification reproducibility (cost_class, cost_drag_class) ===")
    for ticker in art["universe"]["ticker_order"]:
        p = art["per_asset"][ticker]
        edge_by_cost = {}
        for cost in ("zero", "realistic", "conservative"):
            lb_v = {}
            for lb in LOOKBACKS:
                meds = p[cost]["lookback_medians"][str(lb)]
                verd = p[cost]["verdicts"][str(lb)]
                lb_v[str(lb)] = lookback_verdict(meds, verd)
            edge_by_cost[cost] = lb_v
        cls = classify_cost(edge_by_cost)
        # null-independent drag re-derived from artifact medians
        drag = {}
        for cost in ("realistic", "conservative"):
            mc = 0.0
            for lb in LOOKBACKS:
                z = p["zero"]["lookback_medians"][str(lb)]
                lv = p[cost]["lookback_medians"][str(lb)]
                for a, b in zip(z, lv):
                    mc = max(mc, abs(a - b))
            drag[cost] = round(mc, 3)
        dclass = "COST_INSENSITIVE" if drag["conservative"] < DRAG_TOL else "COST_SENSITIVE"
        ok = (cls == p["cost_class"] and dclass == p["cost_drag_class"]
              and drag == p["candidate_median_drag"])
        if not ok:
            all_ok = False
        print(f"  {ticker:6s} class {cls} vs {p['cost_class']} | "
              f"drag {drag} vs {p['candidate_median_drag']} -> "
              f"{'MATCH' if ok else 'MISMATCH'}")

    print("\nDeterminism: recomputing AMZN lookback=5 zero-cost medians twice.")
    bars, _ = bt.load_ticker("AMZN")
    closes = bars.closes_array()
    runs = segments_from_labels(vol_blocks(closes, N_BLOCKS, WINDOW), MIN_SEGMENT_BARS)
    m1 = [round(segment_result("AMZN", s, e, 5, CFGS["zero"])[0], 3) for lab, s, e in runs]
    m2 = [round(segment_result("AMZN", s, e, 5, CFGS["zero"])[0], 3) for lab, s, e in runs]
    det = m1 == m2
    print(f"  r1: {m1}; r2: {m2} -> {'identical' if det else 'DIFFERENT'}")
    if not det:
        all_ok = False

    print()
    if all_ok:
        print("All independent recomputations MATCH the check artifact, the "
              "zero-cost column cross-checks against the prior momentum "
              "artifacts, and both cost classifications reproduce.")
    else:
        print("MISMATCH FOUND: the check artifact does not reproduce via the "
              "independent path. Investigate before recording results.")
        sys.exit(1)
    print("NOTE: research/simulation only. No live trading or production "
          "execution. Momentum cost-sensitivity independent verification: "
          "exploratory simulation.")


if __name__ == "__main__":
    main()