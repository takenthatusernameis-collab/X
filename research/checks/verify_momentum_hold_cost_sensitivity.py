"""Independent verification of the momentum hold-period cost artifact (R-002).

Separate implementation path (mirrors verify_reversal_cost_sensitivity.py):
- volatility blocks, segment slicing, the repaired momentum signal, and the
  hold-carry transform are re-implemented locally (no call to
  stress_segments for medians);
- segment medians and matched nulls are recomputed via fresh walk_forward /
  noise_benchmark calls under each cost config;
- Gate 1: AMZN/JPM x holds x costs recomputed and compared (medians, nulls,
  segments).
- Gate 2: zero-cost cells for all 10 tickers x holds recomputed and compared.
- Gate 3: per-cell classifications, temporal profiles, universe effect
  classification re-derived from artifact medians/nulls via the documented
  rules and compared to the artifact.
- Gate 4 (cross-check): H=1 zero-cost medians/nulls must reproduce the
  verified agent_02/agent_06 repaired lb5 cells exactly
  (momentum_cost_sensitivity_results.json) for all 10 tickers. H=1
  realistic medians/nulls must reproduce the same artifact's realistic H=1
  cells. This anchors the hold=1 column to the previously verified grid.
- Determinism: AMZN hold=3 realistic recomputation twice must be identical.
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
LOOKBACK = 5
HOLD_PERIODS = (1, 2, 3, 5)
ARTIFACT = Path.cwd() / "state" / "check_artifacts" / "momentum_hold_cost_sensitivity_results.json"
PRIOR = Path.cwd() / "state" / "check_artifacts" / "momentum_cost_sensitivity_results.json"

COST_LEVELS = {
    "zero": dict(commission_per_trade=0.0, commission_per_share=0.0,
                 slippage_cents=0.0, slippage_proportional=0.0),
    "realistic": dict(commission_per_trade=2.0, commission_per_share=0.003,
                      slippage_cents=2.0, slippage_proportional=0.0005),
}


def vol_blocks(closes, n_blocks, window):
    n = len(closes)
    block_size = n // n_blocks
    bar_vols = []
    for i in range(n):
        bar_vols.append(0.0 if i < window else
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
            bmed = float(np.median([v for v in bar_vols[s:e] if v > 0])) if e - s > window else 0.0
            labels.append("turbulent" if bmed > series_med else "calm")
    return labels


def segments_from_labels(labels, min_segment_bars):
    runs, cur, start = [], labels[0], 0
    for i in range(1, len(labels)):
        if labels[i] != cur:
            if i - start >= min_segment_bars:
                runs.append((cur, start, i))
            cur, start = labels[i], i
    if len(labels) - start >= min_segment_bars:
        runs.append((cur, start, len(labels)))
    return runs


def sig_momentum_held(closes, lookback, hold):
    n = len(closes)
    raw = [0.0] * n
    lb = int(lookback)
    for i in range(lb, n):
        ret = float(np.log(closes[i]) - np.log(closes[i - lb]))
        raw[i] = 1.0 if ret > 0 else -1.0
    out = []
    for i in range(n):
        if i < lb:
            out.append(bt.Signal(date=i + 1, weight=0.0))
        else:
            idx = i - (i - lb) % hold
            out.append(bt.Signal(date=i + 1, weight=raw[idx]))
    return out


def segment_result(ticker, s, e, hold, cfg):
    bars_unused, _ = bt.load_ticker(ticker)
    closes = bars_unused.closes_array()
    seg_bars = list(bars_unused)[s:e]
    seg_signals = sig_momentum_held(closes[s:e], LOOKBACK, hold)
    res = bt.walk_forward(seg_bars, seg_signals, train_window=TRAIN, test_window=TEST,
                          warmup=WARM, overlap_window=OVERLAP, cfg=cfg)
    cand_log = np.array([np.log1p(np.clip(f.metrics["total_return"], -1.0 + 1e-12, None))
                         for f in res.folds], dtype=np.float64)
    noise = noise_benchmark(bars=seg_bars, param_grid=[{"lookback": LOOKBACK}],
                            train_window=TRAIN, test_window=TEST, warmup=0,
                            overlap_window=0, cfg=cfg, periods_per_year=252)
    return float(np.median(cand_log)), float(noise.baseline_median_log_return)


def recompute(ticker, hold, cname):
    bars, _ = bt.load_ticker(ticker)
    closes = bars.closes_array()
    labels = vol_blocks(closes, N_BLOCKS, WINDOW)
    runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
    cfg = bt.BacktestConfig(initial_capital=1e6, warmup_periods=WARM, **COST_LEVELS[cname])
    meds, nulls = [], []
    for _lab, s, e in runs:
        m, n = segment_result(ticker, s, e, hold, cfg)
        meds.append(round(m, 3))
        nulls.append(round(n, 3))
    return meds, nulls, [r[0] for r in runs]


def robust_edge(medians, nulls):
    cand_disp = float(np.std(np.array(medians)))
    null_disp = float(np.std(np.array(nulls)))
    if all(abs(m) <= 0.05 for m in medians):
        verdict = "CONSISTENT_WITH_NOISE"
    elif cand_disp > 2.0 * null_disp:
        verdict = "REGIME_DEPENDENT"
    elif all(m < 0 for m in medians):
        verdict = "REGIME_STABLE_LOSS"
    else:
        verdict = "REGIME_STABLE"
    return (verdict == "REGIME_STABLE" and all(m > 0 for m in medians)
            and all(c > n for c, n in zip(medians, nulls)))


def classify(per_cost):
    if not robust_edge(per_cost["zero"]["medians"], per_cost["zero"]["null_medians"]):
        return "NO_EDGE"
    if not robust_edge(per_cost["realistic"]["medians"], per_cost["realistic"]["null_medians"]):
        return "COST_FRAGILE_EDGE"
    return "COST_ROBUST_EDGE"


def temporal_profile(per_hold_cls):
    classes = list(per_hold_cls.values())
    n_robust = classes.count("COST_ROBUST_EDGE")
    n_fragile = classes.count("COST_FRAGILE_EDGE")
    if n_robust == 0 and n_fragile == 0:
        return "NO_EDGE"
    if n_robust == 1 and n_fragile == 0:
        return "SINGULAR"
    if n_robust == len(classes):
        return "HOLD_STABLE_EDGE"
    return "HOLD_FRAGILE"


def main():
    np.random.seed(42)
    art = json.loads(ARTIFACT.read_text())
    prior = json.loads(PRIOR.read_text())
    assert art["dataset_id"] == DATASET_ID
    all_ok = True

    def check(cell, meds, nulls, segs, label):
        nonlocal all_ok
        ok = meds == cell["medians"] and nulls == cell["null_medians"] and segs == cell["segments"]
        if not ok:
            all_ok = False
            print(f"  MISMATCH {label}: recomputed medians {meds} vs {cell['medians']}; "
                  f"nulls {nulls} vs {cell['null_medians']}; segs {segs} vs {cell['segments']}")
        return ok

    print("=== Gate 1: AMZN/JPM x holds x costs (repaired momentum lb5) ===")
    for hold in HOLD_PERIODS:
        for cname in COST_LEVELS:
            for ticker in ("AMZN", "JPM"):
                meds, nulls, segs = recompute(ticker, hold, cname)
                cell = art["results"][str(hold)][ticker][cname]
                check(cell, meds, nulls, segs, f"hold={hold} {cname} {ticker}")
    print("  gate 1 done")

    print("=== Gate 2: zero cost, all tickers, holds ===")
    for hold in HOLD_PERIODS:
        for ticker in art["ticker_order"]:
            meds, nulls, segs = recompute(ticker, hold, "zero")
            cell = art["results"][str(hold)][ticker]["zero"]
            check(cell, meds, nulls, segs, f"hold={hold} zero {ticker}")
    print("  gate 2 done")

    print("=== Gate 3: classification + profile re-derivation ===")
    profiles = {}
    for hold in HOLD_PERIODS:
        counts = {}
        for ticker in art["ticker_order"]:
            per_cost = art["results"][str(hold)][ticker]
            cls = classify(per_cost)
            exp = art["classifications"][str(hold)][ticker]
            if cls != exp:
                all_ok = False
                print(f"  MISMATCH class hold={hold} {ticker}: {cls} vs {exp}")
            counts[cls] = counts.get(cls, 0) + 1
        if counts != art["summary"][str(hold)]:
            all_ok = False
            print(f"  MISMATCH counts hold={hold}: {counts} vs {art['summary'][str(hold)]}")
        print(f"  hold={hold}: {counts}")
    for ticker in art["ticker_order"]:
        per_hold = {str(h): art["classifications"][str(h)][ticker] for h in HOLD_PERIODS}
        profiles[ticker] = temporal_profile(per_hold)
        if profiles[ticker] != art["profiles"][ticker]:
            all_ok = False
            print(f"  MISMATCH profile {ticker}: {profiles[ticker]} vs {art['profiles'][ticker]}")
    n_robust_all = sum(1 for p in profiles.values() if p == "HOLD_STABLE_EDGE")
    sing = [t for t, p in profiles.items() if p == "SINGULAR"]
    any_edge = any(c != "NO_EDGE" for h in art["classifications"].values() for c in h.values())
    if n_robust_all >= 7 and not sing:
        effect_class = "HORIZON_STABLE"
    elif sing:
        effect_class = "HORIZON_SINGULAR"
    elif not any_edge:
        effect_class = "HORIZON_DESTROYED"
    else:
        effect_class = "HORIZON_SENSITIVE"
    if effect_class != art["effect_classification"]:
        all_ok = False
        print(f"  MISMATCH effect: {effect_class} vs {art['effect_classification']}")
    print(f"  profiles: {profiles}")
    print(f"  effect: {effect_class} (stable={n_robust_all}, singular={sing})")

    print("=== Gate 4: H=1 cross-check vs verified agent_02 lb5 grid ===")
    g4_ok = True
    for ticker in art["ticker_order"]:
        for cname in ("zero", "realistic"):
            mine = art["results"]["1"][ticker][cname]
            theirs = prior["results"]["repaired"]["5"][ticker][cname]
            same = (mine["medians"] == theirs["medians"]
                    and mine["null_medians"] == theirs["null_medians"]
                    and mine["segments"] == theirs["segments"])
            if not same:
                g4_ok = False
                all_ok = False
                print(f"  MISMATCH gate4 {ticker} {cname}: medians {mine['medians']} vs {theirs['medians']}; "
                      f"nulls {mine['null_medians']} vs {theirs['null_medians']}; "
                      f"segs {mine['segments']} vs {theirs['segments']}")
    print(f"  gate 4 (H=1 == agent_02 lb5, all 10 tickers, zero+realistic): "
          f"{'MATCH' if g4_ok else 'MISMATCH'}")

    print("=== Determinism: AMZN hold=3 realistic twice ===")
    m1 = recompute("AMZN", 3, "realistic")[0]
    m2 = recompute("AMZN", 3, "realistic")[0]
    print(f"  r1={m1} r2={m2} -> {'identical' if m1 == m2 else 'DIFFERENT'}")
    assert m1 == m2

    print()
    if all_ok:
        print("All Gates 1-4 MATCH the momentum hold-period cost artifact.")
    else:
        print("MISMATCH FOUND. Investigate before recording results.")
        sys.exit(1)
    print("NOTE: research/simulation only. Independent verification of R-002.")


if __name__ == "__main__":
    main()
