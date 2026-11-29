"""Independent verification of `research/checks/momentum_cost_sensitivity.py`.

Four verification gates, all independent of the check's own code path:

1. Signal-integrity gate: recomputes, per ticker, the momentum signal's flip
   count, non-neutral fraction, whether the threshold quantity (mean log
   PRICE) is always positive, and how many flips a correct lookback-RETURN
   signal would produce. Confirms the constant-long defect and compares the
   per-ticker figures to the artifact's recorded integrity detail.

2. Cost-grid recomputation gate: fresh reimplementation of volatility_blocks,
   segment reconstruction, the (production) momentum formula, walk_forward and
   the framework noise_benchmark -- with the SAME cost configs -- for AMZN and
   JPM at every lookback and cost level. Every candidate and null median is
   compared to the artifact.

3. Classification gate: re-derives the literal EDGE-cell counts and the
   UNVERIFIED-due-to-defect classification from the artifact medians/verdicts
   and the integrity flag, independently of the check's classification code.

4. Determinism gate: recomputes the AMZN lookback-5 realistic medians twice
   and asserts identical output.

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
ARTIFACT = Path.cwd() / "state" / "check_artifacts" / "momentum_cost_sensitivity_results.json"

# Independent copy of the predeclared cost grid (not imported from the check).
COST_MODELS = {
    "zero": dict(commission_per_trade=0.0, commission_per_share=0.0,
                 slippage_cents=0.0, slippage_proportional=0.0),
    "realistic": dict(commission_per_trade=2.0, commission_per_share=0.003,
                      slippage_cents=2.0, slippage_proportional=0.0005),
    "stress_2x": dict(commission_per_trade=4.0, commission_per_share=0.006,
                      slippage_cents=4.0, slippage_proportional=0.001),
}


def cfg_for(level):
    m = COST_MODELS[level]
    return bt.BacktestConfig(
        initial_capital=1e6, target_exposure=1.0,
        commission_per_trade=m["commission_per_trade"],
        commission_per_share=m["commission_per_share"],
        slippage_cents=m["slippage_cents"],
        slippage_proportional=m["slippage_proportional"],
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
                float(np.std(np.log(closes[i - window: i]), ddof=1)) * np.sqrt(252.0))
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
    """Fresh implementation of the PRODUCTION momentum formula (same code path
    semantics as research.backtest.momentum_signals) so the artifact is
    reproduced; the defect is demonstrated separately in Gate 1."""
    n = len(closes)
    out = [bt.Signal(date=i + 1, weight=0.0) for i in range(n)]
    lookback = int(lookback)
    for i in range(lookback, n):
        ret = float(np.mean(np.log(closes[i - lookback + 1: i + 1])))
        out[i] = bt.Signal(date=i + 1, weight=1.0 if ret > 0 else -1.0)
    return out


def segment_result(ticker, s, e, lookback, cfg):
    """Fresh walk_forward + noise_benchmark for one asset segment/lookback/cost
    level. No call to stress_segments."""
    bars, dates = bt.load_ticker(ticker)
    closes = bars.closes_array()
    seg_bars = list(bars)[s:e]
    sig = momentum_signals(closes, lookback)
    res = bt.walk_forward(
        seg_bars, sig[s:e], train_window=TRAIN, test_window=TEST,
        warmup=WARM, overlap_window=OVERLAP, cfg=cfg)
    cand_log = np.array([np.log1p(np.clip(f.metrics["total_return"], -1.0 + 1e-12, None))
                         for f in res.folds], dtype=np.float64)
    noise = noise_benchmark(
        bars=seg_bars, param_grid=[{"lookback": lookback}],
        train_window=TRAIN, test_window=TEST, warmup=0, overlap_window=0,
        cfg=cfg, periods_per_year=252)
    return float(np.median(cand_log)), noise.baseline_median_log_return, len(res.folds)


def load_artifact():
    with open(ARTIFACT) as f:
        return json.load(f)


def main():
    np.random.seed(42)
    art = load_artifact()
    assert art["dataset_id"] == DATASET_ID
    assert art["lookbacks"] == list(LOOKBACKS)
    all_ok = True

    ticker_order = art["ticker_order"]

    print("=== Gate 1: signal-integrity (constant-long defect) ===")
    detail = art["classification"]["signal_integrity_detail"]["per_ticker"]
    for t in ticker_order:
        bars, _ = bt.load_ticker(t)
        closes = bars.closes_array()
        n = len(closes)
        sig = momentum_signals(closes, 5)
        flips = sum(1 for i in range(1, n) if sig[i].weight != sig[i - 1].weight)
        nonneutral = sum(1 for s in sig if s.weight != 0.0)
        always_pos = all(float(np.mean(np.log(closes[i - 4:i + 1]))) > 0.0
                         for i in range(5, n))
        correct_flips = 0
        prev = None
        for i in range(5, n):
            r = float(np.log(closes[i]) - np.log(closes[i - 5]))
            w = 1.0 if r > 0 else -1.0
            if prev is not None and w != prev:
                correct_flips += 1
            prev = w
        pub = detail[t]
        match = (flips == pub["n_flips"]
                 and nonneutral == pub["nonneutral"]
                 and always_pos == pub["mean_log_price_always_positive"]
                 and correct_flips == pub["correct_return_flips_diagnostic"])
        if not match:
            all_ok = False
        print(f"  {t:6s} flips={flips} nonneutral={nonneutral}/{n} "
              f"always_pos={always_pos} correct_flips={correct_flips} -> "
              f"{'MATCH' if match else 'MISMATCH'}")
    n_constant = sum(1 for t in ticker_order
                     if detail[t]["n_flips"] <= 2
                     and detail[t]["nonneutral"] >= 0.9 * detail[t]["n_bars"])
    flag = "CONSTANT_LONG_DEFECT" if n_constant >= 0.5 * len(ticker_order) else "OK"
    print(f"  recomputed flag={flag} ({n_constant}/{len(ticker_order)} constant-long); "
          f"artifact flag={art['classification']['signal_integrity']} -> "
          f"{'MATCH' if flag == art['classification']['signal_integrity'] else 'MISMATCH'}")
    if flag != art["classification"]["signal_integrity"]:
        all_ok = False

    print("\n=== Gate 2: cost-grid recomputation (AMZN, JPM, all lookbacks/levels) ===")
    for asset in ["AMZN", "JPM"]:
        bars, _ = bt.load_ticker(asset)
        closes = bars.closes_array()
        runs = segments_from_labels(vol_blocks(closes, N_BLOCKS, WINDOW), MIN_SEGMENT_BARS)
        lbls = [lab for lab, _, _ in runs]
        for level in ("zero", "realistic", "stress_2x"):
            cfg = cfg_for(level)
            for lb in LOOKBACKS:
                medians, nulls, nfolds = [], [], None
                for lab, s, e in runs:
                    m, nn, nf = segment_result(asset, s, e, lb, cfg)
                    medians.append(round(m, 3))
                    nulls.append(round(nn, 3))
                    nfolds = nf
                pub = art["per_cost"][level]["per_asset"][asset][str(lb)]
                status = ("MATCH"
                          if medians == [round(v, 3) for v in pub["medians"]]
                          and nulls == [round(v, 3) for v in pub["null_medians"]]
                          and lbls == pub["segments"]
                          else "MISMATCH")
                if status != "MATCH":
                    all_ok = False
                    print(f"  {asset} {level} lb{lb}: {status}")
                    print(f"    recomputed medians {medians} vs {pub['medians']}")
                    print(f"    recomputed nulls   {nulls} vs {pub['null_medians']}")
        print(f"  {asset}: all lookbacks/levels checked")

    print("\n=== Gate 3: classification reproducibility ===")
    def is_edge(cell):
        return cell["verdict"] == "REGIME_STABLE" and all(m > 0 for m in cell["medians"])

    def count_edges(level):
        return sum(1 for t in ticker_order for lb in LOOKBACKS
                   if is_edge(art["per_cost"][level]["per_asset"][t][str(lb)]))

    z, r, s = count_edges("zero"), count_edges("realistic"), count_edges("stress_2x")
    integrity = art["classification"]["signal_integrity"]
    if integrity != "OK":
        cls = "UNVERIFIED"
    elif z == 0:
        cls = "NO_ZERO_COST_EDGE"
    elif r < 0.5 * z:
        cls = "COST_ELIMINATED"
    elif s < 0.5 * z:
        cls = "COST_FRAGILE"
    else:
        cls = "COST_ROBUST"
    pub_cls = art["classification"]["cost_robustness"]
    counts_match = (z == art["classification"]["zero_cost_edge_cells"]
                    and r == art["classification"]["realistic_edge_cells"]
                    and s == art["classification"]["stress_edge_cells"])
    status = "MATCH" if (cls == pub_cls and counts_match) else "MISMATCH"
    if status != "MATCH":
        all_ok = False
    print(f"  recomputed Z/R/S={z}/{r}/{s} -> {cls}; artifact "
          f"{art['classification']['zero_cost_edge_cells']}/"
          f"{art['classification']['realistic_edge_cells']}/"
          f"{art['classification']['stress_edge_cells']} -> {pub_cls} : {status}")

    print("\n=== Gate 4: determinism (AMZN lookback-5 realistic medians x2) ===")
    bars, _ = bt.load_ticker("AMZN")
    closes = bars.closes_array()
    runs = segments_from_labels(vol_blocks(closes, N_BLOCKS, WINDOW), MIN_SEGMENT_BARS)
    m1 = [round(segment_result("AMZN", s, e, 5, cfg_for("realistic"))[0], 3)
          for lab, s, e in runs]
    m2 = [round(segment_result("AMZN", s, e, 5, cfg_for("realistic"))[0], 3)
          for lab, s, e in runs]
    det = "identical" if m1 == m2 else "DIFFERENT"
    if m1 != m2:
        all_ok = False
    print(f"  r1={m1}; r2={m2} -> {det}")

    print()
    if all_ok:
        print("All independent gates MATCH: the constant-long signal defect is "
              "reproduced, the cost-grid medians recompute exactly, and the "
              "UNVERIFIED classification is confirmed.")
    else:
        print("MISMATCH FOUND: the artifact does not reproduce via the "
              "independent path. Investigate before recording results.")
        sys.exit(1)
    print("NOTE: research/simulation only. No live trading or production "
          "execution. Momentum cost-sensitivity independent verification: "
          "exploratory simulation.")


if __name__ == "__main__":
    main()