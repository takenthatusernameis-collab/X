"""Independent verification of the reversal cost-sensitivity artifact.

Separate implementation path (mirrors verify_momentum_cost_sensitivity.py):
- volatility blocks, segment slicing, and the repaired reversal signal are
  re-implemented locally (no call to stress_segments for medians);
- segment medians and matched nulls are recomputed via fresh walk_forward /
  noise_benchmark calls under each cost config;
- Gate 1: AMZN/JPM x lookbacks x costs recomputed and compared (medians, nulls, segments).
- Gate 2: zero-cost cells for all 10 tickers x lookbacks recomputed and compared.
- Gate 3: classification counts re-derived from artifact medians/nulls via the
  documented rule and compared to the artifact classifications/summary.
- Gate 4 (provenance): as-published (always-short) zero-cost medians for
  AMZN/JPM lb=5 recomputed and cross-checked against the prior published
  artifact (mean_reversion_results.json universe.per_asset). Also reports
  that repaired medians do NOT match the published (always-short) medians.
- Determinism: AMZN lb=5 realistic recomputation twice must be identical.

NOTE: the prior artifact's universe run used the default BacktestConfig
(zero cost, default warmup handling) while this path uses warmup=60 explicitly;
gate 4 compares segment medians/nulL medians only if they match the published
values as recorded. Any mismatch is reported as an explicit discrepancy.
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
ARTIFACT = Path.cwd() / "state" / "check_artifacts" / "reversal_cost_sensitivity_results.json"
PRIOR = Path.cwd() / "state" / "check_artifacts" / "mean_reversion_results.json"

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


def sig_repaired(closes, lookback):
    n = len(closes)
    out = [bt.Signal(date=i + 1, weight=0.0) for i in range(n)]
    for i in range(int(lookback), n):
        ret = float(np.log(closes[i]) - np.log(closes[i - int(lookback)]))
        out[i] = bt.Signal(date=i + 1, weight=-1.0 if ret > 0 else 1.0)
    return out


def sig_aspublished(closes, lookback):
    n = len(closes)
    out = [bt.Signal(date=i + 1, weight=0.0) for i in range(n)]
    for i in range(int(lookback), n):
        ret = float(np.mean(np.log(closes[i - int(lookback) + 1:i + 1])))
        out[i] = bt.Signal(date=i + 1, weight=-1.0 if ret > 0 else 1.0)
    return out


def segment_result(ticker, s, e, lb, sig_fn, cfg):
    bars_unused, _ = bt.load_ticker(ticker)
    closes = bars_unused.closes_array()
    seg_bars = list(bars_unused)[s:e]
    seg_signals = sig_fn(closes, lb)[s:e]
    res = bt.walk_forward(seg_bars, seg_signals, train_window=TRAIN, test_window=TEST,
                          warmup=WARM, overlap_window=OVERLAP, cfg=cfg)
    cand_log = np.array([np.log1p(np.clip(f.metrics["total_return"], -1.0 + 1e-12, None))
                         for f in res.folds], dtype=np.float64)
    noise = noise_benchmark(bars=seg_bars, param_grid=[{"lookback": lb}],
                            train_window=TRAIN, test_window=TEST, warmup=0,
                            overlap_window=0, cfg=cfg, periods_per_year=252)
    return float(np.median(cand_log)), float(noise.baseline_median_log_return)


def recompute(ticker, lb, sig_fn, cname):
    bars, _ = bt.load_ticker(ticker)
    closes = bars.closes_array()
    labels = vol_blocks(closes, N_BLOCKS, WINDOW)
    runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
    cfg = bt.BacktestConfig(initial_capital=1e6, warmup_periods=WARM, **COST_LEVELS[cname])
    meds, nulls = [], []
    for _lab, s, e in runs:
        m, n = segment_result(ticker, s, e, lb, sig_fn, cfg)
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

    print("=== Gate 1: AMZN/JPM x lookbacks x costs (repaired reversal) ===")
    for lb in LOOKBACKS:
        for cname in COST_LEVELS:
            for ticker in ("AMZN", "JPM"):
                meds, nulls, segs = recompute(ticker, lb, sig_repaired, cname)
                cell = art["results"][str(lb)][ticker][cname]
                check(cell, meds, nulls, segs, f"reversal lb={lb} {cname} {ticker}")
    print("  gate 1 done")

    print("=== Gate 2: zero cost, all tickers, lookbacks (repaired reversal) ===")
    for lb in LOOKBACKS:
        for ticker in art["ticker_order"]:
            meds, nulls, segs = recompute(ticker, lb, sig_repaired, "zero")
            cell = art["results"][str(lb)][ticker]["zero"]
            check(cell, meds, nulls, segs, f"reversal lb={lb} zero {ticker}")
    print("  gate 2 done")

    print("=== Gate 3: classification re-derivation ===")
    for lb in LOOKBACKS:
        counts = {}
        for ticker in art["ticker_order"]:
            per_cost = art["results"][str(lb)][ticker]
            cls = classify(per_cost)
            exp = art["classifications"][str(lb)][ticker]
            if cls != exp:
                all_ok = False
                print(f"  MISMATCH class lb={lb} {ticker}: {cls} vs {exp}")
            counts[cls] = counts.get(cls, 0) + 1
        if counts != art["summary"][str(lb)]:
            all_ok = False
            print(f"  MISMATCH counts lb={lb}: {counts} vs {art['summary'][str(lb)]}")
        print(f"  lb={lb}: {counts}")

    print("=== Gate 4: provenance vs prior published (always-short) artifact ===")
    # As-published lb=5 zero-cost medians should reproduce prior universe medians
    # if config equivalence holds; report exact discrepancy either way.
    for ticker in ("AMZN", "JPM"):
        meds, nulls, segs = recompute(ticker, 5, sig_aspublished, "zero")
        pub = prior["universe"]["per_asset"][ticker]
        same_med = meds == pub["medians"]
        same_null = nulls == pub["null_medians"]
        same_seg = segs == pub["segments"]
        print(f"  {ticker} aspublished lb=5 recomputed medians {meds} vs prior {pub['medians']} "
              f"-> {'MATCH' if same_med else 'DIFFER'}; nulls {nulls} vs {pub['null_medians']} "
              f"-> {'MATCH' if same_null else 'DIFFER'}; segs {segs} vs {pub['segments']} "
              f"-> {'MATCH' if same_seg else 'DIFFER'}")
        # Repaired must differ from the always-short published values on at least one ticker.
        rep_med = art["results"]["5"][ticker]["zero"]["medians"]
        print(f"  {ticker} repaired lb=5 zero medians {rep_med} vs prior always-short {pub['medians']} "
              f"-> {'DIFFER (expected, repaired signal)' if rep_med != pub['medians'] else 'IDENTICAL (unexpected)'}")

    print("=== Determinism: AMZN lb=5 realistic twice ===")
    m1 = recompute("AMZN", 5, sig_repaired, "realistic")[0]
    m2 = recompute("AMZN", 5, sig_repaired, "realistic")[0]
    print(f"  r1={m1} r2={m2} -> {'identical' if m1 == m2 else 'DIFFERENT'}")
    assert m1 == m2

    print()
    if all_ok:
        print("All Gates 1-3 MATCH the reversal cost-sensitivity artifact; Gate 4 provenance reported above.")
    else:
        print("MISMATCH FOUND in Gates 1-3. Investigate before recording results.")
        sys.exit(1)
    print("NOTE: research/simulation only. Independent verification of repaired reversal.")


if __name__ == "__main__":
    main()
