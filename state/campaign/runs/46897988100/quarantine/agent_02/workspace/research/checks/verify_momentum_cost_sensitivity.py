"""Independent verification of `research/checks/momentum_cost_sensitivity.py`.

This is a separate implementation path. It recomputes, from scratch, the
realistic-cost per-segment medians and the matched coin-flip null for a subset
of assets (AMZN, JPM) and all lookbacks (3 / 5 / 10) using:
  - a re-implemented `volatility_blocks`,
  - segment reconstruction from labels,
  - a re-implemented momentum signal (same definition as the framework, so the
    check's COMPUTATION is verified -- the signal's economic validity is a
    separate audit, see scratch/diag_momentum_signal.py),
  - `walk_forward` directly (no call to `stress_segments`) with
    `cfg=REALISTIC_COST` for the candidate, and
  - the framework `noise_benchmark` with the SAME `cfg=REALISTIC_COST` for the
    matched null (a separate code path from `stress_segments`).

Gates:
  1. Fresh recomputation of AMZN/JPM realistic medians + matched nulls for all
     lookbacks vs the artifact -> MATCH.
  2. Cost-robustness class reproducibility: the per-cell class (SURVIVES /
     DEGRADED / FAILS) and the universe headline are re-derived from the
     artifact's own medians/verdicts via the predeclared rule, independently of
     the check's class computation -> MATCH.
  3. Determinism: AMZN lookback-5 medians recomputed twice are identical.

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
ARTIFACT_PATH = Path.cwd() / "state" / "check_artifacts" / "momentum_cost_sensitivity_results.json"

REALISTIC_COST = bt.BacktestConfig(
    initial_capital=1e6,
    commission_per_trade=2.0,
    commission_per_share=0.003,
    slippage_cents=2.0,
    slippage_proportional=0.0005,
)

ZERO_COST_POSITIVE = ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA"]


def vol_blocks(closes, n_blocks, window):
    n = len(closes)
    block_size = n // n_blocks
    bar_vols = []
    for i in range(n):
        if i < window:
            bar_vols.append(0.0)
        else:
            bar_vols.append(float(np.std(np.log(closes[i - window:i]), ddof=1)) * np.sqrt(252.0))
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
    """Fresh implementation of the framework momentum signal (independent code)."""
    n = len(closes)
    out = [bt.Signal(date=i + 1, weight=0.0) for i in range(n)]
    lookback = int(lookback)
    for i in range(lookback, n):
        ret = float(np.mean(np.log(closes[i - lookback + 1:i + 1])))
        out[i] = bt.Signal(date=i + 1, weight=1.0 if ret > 0 else -1.0)
    return out


def segment_result(ticker, s, e, lookback):
    bars, _ = bt.load_ticker(ticker)
    closes = bars.closes_array()
    seg_bars = list(bars)[s:e]
    sig = momentum_signals(closes, lookback)
    seg_signals = sig[s:e]
    res = bt.walk_forward(seg_bars, seg_signals, train_window=TRAIN, test_window=TEST,
                          warmup=WARM, overlap_window=OVERLAP, cfg=REALISTIC_COST)
    cand_log = np.array([np.log1p(np.clip(f.metrics["total_return"], -1.0 + 1e-12, None))
                         for f in res.folds], dtype=np.float64)
    noise = noise_benchmark(bars=seg_bars, param_grid=[{"lookback": lookback}],
                            train_window=TRAIN, test_window=TEST, warmup=0,
                            overlap_window=0, cfg=REALISTIC_COST, periods_per_year=252)
    return float(np.median(cand_log)), noise.baseline_median_log_return


def derive_verdict(medians, null_medians, tol=0.05):
    cand = np.array(medians, dtype=np.float64)
    null = np.array(null_medians, dtype=np.float64)
    if all(abs(m) <= tol for m in medians):
        return "CONSISTENT_WITH_NOISE"
    if float(np.std(cand)) > 2.0 * float(np.std(null)):
        return "REGIME_DEPENDENT"
    if all(m < 0 for m in medians):
        return "REGIME_STABLE_LOSS"
    return "REGIME_STABLE"


def classify_cell(zero_medians, real_medians, real_verdict, zero_verdict):
    real_all_pos = all(m > 0 for m in real_medians)
    zero_all_pos = all(m > 0 for m in zero_medians)
    zero_had_edge = zero_verdict == "REGIME_STABLE"
    if real_verdict == "REGIME_STABLE" and real_all_pos:
        return "SURVIVES"
    if real_verdict in ("REGIME_STABLE_LOSS", "CONSISTENT_WITH_NOISE"):
        return "FAILS"
    if not real_all_pos and not zero_all_pos and real_verdict == "REGIME_DEPENDENT":
        return "FAILS"
    if real_all_pos:
        return "DEGRADED"
    if zero_had_edge:
        return "DEGRADED"
    return "FAILS"


def headline(survives_count):
    if survives_count >= 6:
        return "COST_ROBUST"
    if survives_count >= 3:
        return "COST_DEGRADED"
    return "COST_FRAGILE"


def main():
    np.random.seed(42)
    with open(ARTIFACT_PATH) as f:
        art = json.load(f)
    assert art["dataset_id"] == DATASET_ID
    assert art["lookbacks"] == list(LOOKBACKS)
    assert art["cost_model"]["slippage_proportional"] == 0.0005

    all_ok = True

    print("=== Gate 1: fresh walk_forward + noise_benchmark, realistic costs (AMZN, JPM) ===")
    for asset in ["AMZN", "JPM"]:
        bars, _ = bt.load_ticker(asset)
        closes = bars.closes_array()
        labels = vol_blocks(closes, N_BLOCKS, WINDOW)
        runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
        lbls = [lab for lab, _, _ in runs]
        for lb in LOOKBACKS:
            meds, nulls = [], []
            for lab, s, e in runs:
                m, n = segment_result(asset, s, e, lb)
                meds.append(round(m, 3))
                nulls.append(round(n, 3))
            pub = art["per_asset"][asset][str(lb)]
            pub_med = [round(v, 3) for v in pub["real_medians"]]
            pub_null = [round(v, 3) for v in pub["real_null_medians"]]
            status = ("MATCH" if meds == pub_med and nulls == pub_null
                      and lbls == pub["segments"] else "MISMATCH")
            if status != "MATCH":
                all_ok = False
            print("  {}: lookback {} segments={} -> {}".format(asset, lb, lbls, status))
            if status != "MATCH":
                print("    medians recomputed {} vs published {}".format(meds, pub_med))
                print("    nulls   recomputed {} vs published {}".format(nulls, pub_null))

    print("\n=== Gate 2: cost-robustness class + headline reproducibility ===")
    # Re-derive each cell's realistic verdict from the artifact's realistic
    # medians/nulls, then the cell class, then the reference-lookback headline.
    cell_counts = {"SURVIVES": 0, "DEGRADED": 0, "FAILS": 0}
    ref_class = {}
    for ticker in art["universe"]["ticker_order"]:
        pa = art["per_asset"][ticker]
        for lb in LOOKBACKS:
            cell = pa[str(lb)]
            real_verdict = derive_verdict(cell["real_medians"], cell["real_null_medians"])
            vstatus = "MATCH" if real_verdict == cell["real_verdict"] else "MISMATCH"
            if vstatus != "MATCH":
                all_ok = False
            zero_verdict = cell["zero_verdict"]
            cls = classify_cell(cell["zero_medians"], cell["real_medians"],
                                real_verdict, zero_verdict)
            cstatus = "MATCH" if cls == cell["cell_class"] else "MISMATCH"
            if cstatus != "MATCH":
                all_ok = False
            cell_counts[cls] += 1
            if lb == REFERENCE_LOOKBACK:
                ref_class[ticker] = cls
            print("  {}: lookback {} verdict {} ({}) class {} ({})".format(
                ticker, lb, real_verdict, vstatus, cls, cstatus))
    # Headline anchored to the 7 zero-cost-positive assets (predeclared rule).
    survives_ref = sum(1 for t in ZERO_COST_POSITIVE if ref_class.get(t) == "SURVIVES")
    survives_all = sum(1 for t in art["universe"]["ticker_order"]
                       if ref_class.get(t) == "SURVIVES")
    hl = headline(survives_ref)
    hstatus = "MATCH" if hl == art["universe"]["headline"] else "MISMATCH"
    if hstatus != "MATCH":
        all_ok = False
    ccstatus = "MATCH" if cell_counts == art["universe"]["cell_class_counts"] else "MISMATCH"
    if ccstatus != "MATCH":
        all_ok = False
    sstatus = "MATCH" if survives_ref == art["universe"]["survives_at_reference"] else "MISMATCH"
    if sstatus != "MATCH":
        all_ok = False
    print("  recomputed cell_class_counts {} vs published {} -> {}".format(
        cell_counts, art["universe"]["cell_class_counts"], ccstatus))
    print("  recomputed headline {} vs published {} -> {}".format(
        hl, art["universe"]["headline"], hstatus))
    print("  SURVIVES at lookback {} among 7 zero-cost-positive: {}/7 ({}) | all 10: {}/10".format(
        REFERENCE_LOOKBACK, survives_ref, sstatus, survives_all))

    print("\nDeterminism: recomputing AMZN lookback=5 medians twice.")
    bars, _ = bt.load_ticker("AMZN")
    closes = bars.closes_array()
    labels = vol_blocks(closes, N_BLOCKS, WINDOW)
    runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
    m1 = [round(segment_result("AMZN", s, e, 5)[0], 3) for lab, s, e in runs]
    m2 = [round(segment_result("AMZN", s, e, 5)[0], 3) for lab, s, e in runs]
    det = "identical" if m1 == m2 else "DIFFERENT"
    print("  AMZN lookback 5 r1: {}; r2: {} -> {}".format(m1, m2, det))
    assert m1 == m2, "verification path not deterministic"

    print()
    if all_ok:
        print("All independent recomputations MATCH the cost-sensitivity artifact; "
              "cost-robustness classes and headline reproduce.")
    else:
        print("MISMATCH FOUND: the artifact does not reproduce via the independent "
              "path. Investigate before recording results.")
        sys.exit(1)
    print("NOTE: research/simulation only. No live trading or production execution. "
          "Momentum cost-sensitivity independent verification: exploratory simulation.")


if __name__ == "__main__":
    main()