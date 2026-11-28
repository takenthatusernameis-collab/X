"""Independent verification of `research/checks/momentum_cost_sensitivity.py`.

Four verification gates, none of which call `stress_segments` (the check's
engine path); the candidate medians are recomputed through a fresh
`walk_forward` and the matched null through the framework `noise_benchmark`,
both with the same cost `cfg`:

1. Fresh recomputation (AMZN, JPM, all lookbacks x all cost levels): per-asset
   segment medians, matched-null medians, and the regime verdict are recomputed
   from scratch (re-implemented volatility_blocks / segment reconstruction /
   momentum signals) and compared to the artifact. This proves the artifact is
   reproducible via an independent code path AND that the cost cfg is applied
   identically to candidate and null.

2. Cross-consistency gate: the zero-cost columns of this artifact are an
   independent rerun of the momentum lookback sweep, so they must match
   `momentum_lookback_sweep_results.json` exactly (medians, null medians,
   verdicts) for all 10 tickers at lookbacks 3/5/10. A mismatch would flag a
   change in the zero-cost computation or a defect.

3. Classification reproducibility: the per-asset `is_edge`, cost profile, and
   the universe headline are re-derived from the artifact medians/verdicts via
   the documented predeclared rules, independently of the check's own
   classification code.

4. Determinism: a subset (AMZN lookback 5, all costs) is recomputed twice.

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
REFERENCE_LOOKBACK = 5
MAJORITY = 5
COST_LEVELS = ("zero", "realistic", "conservative")
OUTLIER_TOL = 0.05

ARTIFACT = Path.cwd() / "state" / "check_artifacts" / "momentum_cost_sensitivity_results.json"
SWEEP_ARTIFACT = Path.cwd() / "state" / "check_artifacts" / "momentum_lookback_sweep_results.json"


def cost_cfg(level):
    if level == "zero":
        return bt.BacktestConfig(initial_capital=1e6)
    if level == "realistic":
        return bt.BacktestConfig(initial_capital=1e6, commission_per_trade=2.0,
                                 commission_per_share=0.003, slippage_cents=2.0,
                                 slippage_proportional=0.0005)
    return bt.BacktestConfig(initial_capital=1e6, commission_per_trade=4.0,
                             commission_per_share=0.006, slippage_cents=4.0,
                             slippage_proportional=0.001)


def vol_blocks(closes, n_blocks, window):
    """Re-implementation of research.backtest.volatility_blocks."""
    n = len(closes)
    block_size = n // n_blocks
    bar_vols = []
    for i in range(n):
        if i < window:
            bar_vols.append(0.0)
        else:
            bar_vols.append(float(np.std(np.log(closes[i - window:i]), ddof=1))
                            * np.sqrt(252.0))
    active = [v for v in bar_vols if v > 0]
    series_med = float(np.median(active))
    labels = []
    for i in range(n):
        if i < window:
            labels.append("insufficient")
        else:
            b = i // block_size
            s, e = b * block_size, (b + 1) * block_size
            bmed = float(np.median([v for v in bar_vols[s:e] if v > 0])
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


def segment_result(ticker, s, e, lookback, level):
    """Fresh per-segment candidate median + matched-null median + n_folds."""
    bars, _ = bt.load_ticker(ticker)
    closes = bars.closes_array()
    seg_bars = list(bars)[s:e]
    sig = momentum_signals(closes, lookback)
    seg_signals = sig[s:e]
    cfg = cost_cfg(level)
    res = bt.walk_forward(seg_bars, seg_signals, train_window=TRAIN,
                          test_window=TEST, warmup=WARM, overlap_window=OVERLAP,
                          cfg=cfg)
    cand_log = np.array([np.log1p(np.clip(f.metrics["total_return"], -1.0 + 1e-12, None))
                         for f in res.folds], dtype=np.float64)
    noise = noise_benchmark(bars=seg_bars, param_grid=[{"lookback": lookback}],
                            train_window=TRAIN, test_window=TEST, warmup=0,
                            overlap_window=0, cfg=cfg, periods_per_year=252)
    return float(np.median(cand_log)), noise.baseline_median_log_return, len(res.folds)


def verdict_from(medians, nulls):
    cand = np.array(medians, dtype=np.float64)
    null = np.array(nulls, dtype=np.float64)
    cand_disp = float(np.std(cand))
    null_disp = float(np.std(null))
    if all(abs(m) <= OUTLIER_TOL for m in cand):
        return "CONSISTENT_WITH_NOISE"
    if cand_disp > 2.0 * null_disp:
        return "REGIME_DEPENDENT"
    if all(m < 0 for m in cand):
        return "REGIME_STABLE_LOSS"
    return "REGIME_STABLE"


def is_edge(medians, verdict):
    return verdict == "REGIME_STABLE" and all(m > 0 for m in medians)


def cost_profile(z, r, c):
    if z and r and c:
        return "COST_ROBUST"
    if z and r and not c:
        return "COST_ERODED"
    if z and not r:
        return "COST_FRAGILE"
    return "NO_EDGE"


def headline(n_edge):
    if n_edge["conservative"] >= MAJORITY:
        return "COST_ROBUST"
    if n_edge["realistic"] >= MAJORITY:
        return "COST_ERODED"
    if n_edge["zero"] >= MAJORITY:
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
    assert art["cost_levels"] == list(COST_LEVELS)
    all_ok = True

    print("=== Gate 1: fresh walk_forward + noise_benchmark (AMZN, JPM; all "
          "lookbacks x costs) ===")
    for asset in ["AMZN", "JPM"]:
        bars, _ = bt.load_ticker(asset)
        closes = bars.closes_array()
        runs = segments_from_labels(vol_blocks(closes, N_BLOCKS, WINDOW),
                                    MIN_SEGMENT_BARS)
        lbls = [lab for lab, _, _ in runs]
        for lb in LOOKBACKS:
            for level in COST_LEVELS:
                meds, nulls = [], []
                for lab, s, e in runs:
                    m, n, _ = segment_result(asset, s, e, lb, level)
                    meds.append(m)
                    nulls.append(n)
                pub = art["per_asset"][str(lb)][level][asset]
                pub_med = [round(v, 3) for v in pub["medians"]]
                pub_null = [round(v, 3) for v in pub["null_medians"]]
                rec_med = [round(v, 3) for v in meds]
                rec_null = [round(v, 3) for v in nulls]
                rec_verdict = verdict_from(meds, nulls)
                ok = (rec_med == pub_med and rec_null == pub_null
                      and lbls == pub["segments"]
                      and rec_verdict == pub["verdict"])
                if not ok:
                    all_ok = False
                print("  {:4s} lb={:2d} {:12s} -> {} (verdict {} vs {})".format(
                    asset, lb, level, "MATCH" if ok else "MISMATCH",
                    rec_verdict, pub["verdict"]))
                if not ok:
                    print("    med rec {} pub {}".format(rec_med, pub_med))
                    print("    null rec {} pub {}".format(rec_null, pub_null))

    print("\n=== Gate 2: zero-cost columns cross-consistency vs "
          "momentum_lookback_sweep_results.json ===")
    sweep = load(SWEEP_ARTIFACT)
    cmismatch = False
    for ticker in sweep["universe"]["ticker_order"]:
        for lb in LOOKBACKS:
            pub = sweep["per_asset"][ticker][str(lb)]
            z = art["per_asset"][str(lb)]["zero"][ticker]
            ok = (z["medians"] == pub["medians"]
                  and z["null_medians"] == pub["null_medians"]
                  and z["verdict"] == pub["verdict"])
            if not ok:
                cmismatch = True
                all_ok = False
                print("  {} lb={} MISMATCH: zero {} vs sweep {}".format(
                    ticker, lb, (z["medians"], z["null_medians"], z["verdict"]),
                    (pub["medians"], pub["null_medians"], pub["verdict"])))
    if not cmismatch:
        print("  all 10 tickers x lookbacks 3/5/10 zero-cost columns -> MATCH")

    print("\n=== Gate 3: classification reproducibility (independent rules) ===")
    # Re-derive is_edge / cost profile / n_edge / headline from the artifact.
    rmismatch = False
    for lb in LOOKBACKS:
        n_edge = {cl: 0 for cl in COST_LEVELS}
        for t in art["universe"]["ticker_order"]:
            e = {}
            for cl in COST_LEVELS:
                sr = art["per_asset"][str(lb)][cl][t]
                e[cl] = is_edge(sr["medians"], sr["verdict"])
                if e[cl]:
                    n_edge[cl] += 1
            prof = cost_profile(e["zero"], e["realistic"], e["conservative"])
            pub_prof = art["universe"]["cost_profile_by_lookback"][str(lb)][t]
            pub_edge = pub_prof["edge_at"]
            ok = (prof == pub_prof["category"]
                  and {cl: e[cl] for cl in COST_LEVELS} == pub_edge)
            if not ok:
                rmismatch = True
                all_ok = False
                print("  lb={} {} MISMATCH: recomputed {} edge{} vs published "
                      "{} edge{}".format(lb, t, prof,
                                         {cl: e[cl] for cl in COST_LEVELS},
                                         pub_prof["category"], pub_edge))
        pub_n = art["universe"]["n_edge_by_lookback"][str(lb)]
        pub_h = art["universe"]["headline_by_lookback"][str(lb)]
        rec_h = headline(n_edge)
        if n_edge != pub_n or rec_h != pub_h:
            rmismatch = True
            all_ok = False
            print("  lb={} n_edge/ headline MISMATCH: rec {} {} vs pub {} {}"
                  .format(lb, n_edge, rec_h, pub_n, pub_h))
    if not rmismatch:
        print("  all per-asset cost profiles, n_edge counts, and headline "
              "labels reproduce -> MATCH")
    print("  headline (reference lookback {}): {} | by lookback: {}".format(
        REFERENCE_LOOKBACK, art["universe"]["headline"],
        art["universe"]["headline_by_lookback"]))

    print("\n=== Gate 4: determinism (AMZN lookback 5, all costs, twice) ===")
    bars, _ = bt.load_ticker("AMZN")
    closes = bars.closes_array()
    runs = segments_from_labels(vol_blocks(closes, N_BLOCKS, WINDOW),
                                MIN_SEGMENT_BARS)

    def one_pass():
        out = {}
        for level in COST_LEVELS:
            out[level] = [round(segment_result("AMZN", s, e, 5, level)[0], 3)
                          for lab, s, e in runs]
        return out
    p1 = one_pass()
    p2 = one_pass()
    det = p1 == p2
    print("  r1: {}".format(p1))
    print("  r2: {}".format(p2))
    print("  identical: {}".format(det))
    assert det, "verification path not deterministic"

    print()
    if all_ok:
        print("All independent recomputations MATCH the check artifact (with the "
              "cost cfg applied to candidate and matched null), the zero-cost "
              "columns cross-check against momentum_lookback_sweep_results.json, "
              "and the classification reproduces.")
    else:
        print("MISMATCH FOUND: the check artifact does not reproduce via the "
              "independent path. Investigate before recording results.")
        sys.exit(1)
    print("NOTE: research/simulation only. No live trading or production "
          "execution. Momentum cost-sensitivity independent verification: "
          "exploratory simulation.")


if __name__ == "__main__":
    main()