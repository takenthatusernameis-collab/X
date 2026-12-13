"""Independent verification of the momentum cost-sensitivity artifact.

Separate implementation path:
- volatility blocks, segment slicing, and both signal variants are
  re-implemented locally (no call to stress_segments for medians);
- segment medians and matched nulls are recomputed via fresh walk_forward /
  noise_benchmark calls under each cost config;
- Gate 1: AMZN/JPM x lookbacks x costs x variants recomputed and compared.
- Gate 2: zero-cost cells for all 10 tickers x lookbacks x variants
  recomputed (candidate and null) and compared.
- Gate 3: classification counts re-derived from the artifact medians/nulls
  via the documented rule and compared to the artifact summary.
- Gate 4: as-published zero-cost medians cross-checked against the prior
  published sweep artifact (momentum_lookback_sweep_results.json).
- Determinism: AMZN recomputation twice must be identical.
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
PRIOR = Path.cwd() / "state" / "check_artifacts" / "momentum_lookback_sweep_results.json"

COST_LEVELS = {
    "zero": dict(commission_per_trade=0.0, commission_per_share=0.0,
                 slippage_cents=0.0, slippage_proportional=0.0),
    "realistic": dict(commission_per_trade=2.0, commission_per_share=0.003,
                      slippage_cents=2.0, slippage_proportional=0.0005),
    "stress2x": dict(commission_per_trade=4.0, commission_per_share=0.006,
                     slippage_cents=4.0, slippage_proportional=0.001),
    "stress5x": dict(commission_per_trade=10.0, commission_per_share=0.015,
                     slippage_cents=10.0, slippage_proportional=0.0025),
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
        out[i] = bt.Signal(date=i + 1, weight=1.0 if ret > 0 else -1.0)
    return out


def sig_aspublished(closes, lookback):
    n = len(closes)
    out = [bt.Signal(date=i + 1, weight=0.0) for i in range(n)]
    for i in range(int(lookback), n):
        ret = float(np.mean(np.log(closes[i - int(lookback) + 1:i + 1])))
        out[i] = bt.Signal(date=i + 1, weight=1.0 if ret > 0 else -1.0)
    return out


SIGS = {"repaired": sig_repaired, "aspublished": sig_aspublished}


def segment_result(ticker, s, e, lb, sig_fn, cfg):
    bars, _ = bt.load_ticker(ticker)
    closes = bars.closes_array()
    seg_bars = list(bars)[s:e]
    seg_signals = sig_fn(closes, lb)[s:e]
    res = bt.walk_forward(seg_bars, seg_signals, train_window=TRAIN, test_window=TEST,
                          warmup=WARM, overlap_window=OVERLAP, cfg=cfg)
    cand_log = np.array([np.log1p(np.clip(f.metrics["total_return"], -1.0 + 1e-12, None))
                         for f in res.folds], dtype=np.float64)
    noise = noise_benchmark(bars=seg_bars, param_grid=[{"lookback": lb}],
                            train_window=TRAIN, test_window=TEST, warmup=0,
                            overlap_window=0, cfg=cfg, periods_per_year=252)
    return float(np.median(cand_log)), float(noise.baseline_median_log_return)


def recompute(ticker, lb, vname, cname):
    bars, _ = bt.load_ticker(ticker)
    closes = bars.closes_array()
    labels = vol_blocks(closes, N_BLOCKS, WINDOW)
    runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
    cfg = bt.BacktestConfig(initial_capital=1e6, warmup_periods=WARM, **COST_LEVELS[cname])
    meds, nulls = [], []
    for _lab, s, e in runs:
        m, n = segment_result(ticker, s, e, lb, SIGS[vname], cfg)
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
    if robust_edge(per_cost["stress2x"]["medians"], per_cost["stress2x"]["null_medians"]):
        return "COST_STRESS2X_EDGE"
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

    print("=== Gate 1: AMZN/JPM x lookbacks x costs x variants ===")
    for vname in ("repaired", "aspublished"):
        for lb in LOOKBACKS:
            for cname in COST_LEVELS:
                for ticker in ("AMZN", "JPM"):
                    meds, nulls, segs = recompute(ticker, lb, vname, cname)
                    cell = art["results"][vname][str(lb)][ticker][cname]
                    check(cell, meds, nulls, segs, f"{vname} lb={lb} {cname} {ticker}")
    print("  gate 1 done")

    print("=== Gate 2: zero cost, all tickers, lookbacks, both variants ===")
    for vname in ("repaired", "aspublished"):
        for lb in LOOKBACKS:
            for ticker in art["ticker_order"]:
                meds, nulls, segs = recompute(ticker, lb, vname, "zero")
                cell = art["results"][vname][str(lb)][ticker]["zero"]
                check(cell, meds, nulls, segs, f"{vname} lb={lb} zero {ticker}")
    print("  gate 2 done")

    print("=== Gate 3: classification re-derivation ===")
    for vname in ("repaired", "aspublished"):
        for lb in LOOKBACKS:
            counts = {}
            for ticker in art["ticker_order"]:
                per_cost = art["results"][vname][str(lb)][ticker]
                cls = classify(per_cost)
                exp = art["classifications"][vname][str(lb)][ticker]
                if cls != exp:
                    all_ok = False
                    print(f"  MISMATCH class {vname} lb={lb} {ticker}: {cls} vs {exp}")
                counts[cls] = counts.get(cls, 0) + 1
            if counts != art["summary"][vname][str(lb)]:
                all_ok = False
                print(f"  MISMATCH counts {vname} lb={lb}: {counts} vs {art['summary'][vname][str(lb)]}")
            print(f"  {vname} lb={lb}: {counts}")
            print(f"    repaired candidate medians (realistic):",
                  {t: art['results']['repaired'][str(lb)][t]['realistic']['medians']
                   for t in art['ticker_order'][:3]}, "...")
            print(f"    aspublished candidate medians (realistic) lb={lb}:",
                  {t: art['results']['aspublished'][str(lb)][t]['realistic']['medians']
                   for t in art['ticker_order'][:3]}, "...")

    print("=== Gate 4: aspublished zero-cost vs prior published artifact ===")
    mism = 0
    for ticker in art["ticker_order"]:
        for lb in LOOKBACKS:
            cell = art["results"]["aspublished"][str(lb)][ticker]["zero"]
            pub = prior["per_asset"][ticker][str(lb)]
            if cell["medians"] != pub["medians"] or cell["null_medians"] != pub["null_medians"]:
                mism += 1
                print(f"  MISMATCH {ticker} lb={lb}: cost-artifact {cell['medians']} vs prior {pub['medians']}")
    if mism == 0:
        print("  all 10 tickers x 3 lookbacks MATCH the prior published sweep medians/nulls")
    else:
        all_ok = False

    print("=== Determinism: AMZN repaired lb=5 realistic twice ===")
    m1 = recompute("AMZN", 5, "repaired", "realistic")[0]
    m2 = recompute("AMZN", 5, "repaired", "realistic")[0]
    print(f"  r1={m1} r2={m2} -> {'identical' if m1 == m2 else 'DIFFERENT'}")
    assert m1 == m2

    print()
    if all_ok:
        print("All independent recomputations MATCH the cost-sensitivity artifact.")
    else:
        print("MISMATCH FOUND. Investigate before recording results.")
        sys.exit(1)
    print("NOTE: research/simulation only. Independent verification of momentum cost-sensitivity.")


if __name__ == "__main__":
    main()
