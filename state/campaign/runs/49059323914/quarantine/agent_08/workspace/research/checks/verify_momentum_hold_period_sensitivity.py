"""Independent verification of
`research/checks/momentum_hold_period_sensitivity.py` (campaign R-002).

Verification gates:

1. Fresh recomputation (AMZN/JPM, holds 1/2/3/5): re-implemented
   `volatility_blocks` and segment reconstruction; fresh momentum signal and
   hold-carry transform re-implemented here (past-only reindexing);
   per-segment candidate medians via a fresh `walk_forward` call (no
   `stress_segments`); null medians via the framework's `noise_benchmark`
   (segment slices, warmup=0/overlap=0) -- the same composition the check's
   `stress_segments` path uses, recomputed independently. Signals are
   computed on the full series and sliced at the segment, matching
   `stress_segments`' own full-series-then-slice construction.

2. Universe fresh recomputation (all 10 assets, all holds): fresh medians
   and nulls for every (asset, hold) cell, plus regime verdicts regenerated
   from the FRESH UNROUNDED values (matching how the check itself computes
   verdicts); any discrepancy between the rounded-median derivation and the
   published verdict is reported explicitly as a rounding-boundary note
   rather than failing silently.

3. H=1 identity gate: the hold transform at H=1 must reduce to the plain
   momentum signal (effective signal == fresh momentum signal on every
   bar), proving the transform is the identity at H=1. NOTE: an earlier
   draft anchored H=1 to `momentum_lookback_sweep_results.json`; that
   anchor is INVALID because the prior artifacts were generated under a
   defective signal definition (`mean(log(price))`, a constant-long
   construction; repaired in regime_stability.py, campaign R-002
   agent 04). Anchoring to them would assert the defect.

4. Classification reproducibility: per-asset hold profiles and the
   universe effect classification are re-derived from the artifact's
   published verdicts/medians via the predeclared rule, and compared to
   the published values.

5. Determinism: fresh recomputation of AMZN hold=3 twice must be identical.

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
LOOKBACK = 5
HOLD_PERIODS = (1, 2, 3, 5)
OUTLIER_TOL = 0.05
ARTIFACT_PATH = Path.cwd() / "state" / "check_artifacts" / "momentum_hold_period_sensitivity_results.json"
SWEEP_ARTIFACT = Path.cwd() / "state" / "check_artifacts" / "momentum_lookback_sweep_results.json"


def vol_blocks(closes, n_blocks, window):
    """Re-implementation of research.backtest.volatility_blocks."""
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
    """Fresh implementation of the momentum signal (independent code path):
    sign of the lookback log-return log(closes[i]/closes[i-lookback])."""
    n = len(closes)
    out = [bt.Signal(date=i + 1, weight=0.0) for i in range(n)]
    lookback = int(lookback)
    for i in range(lookback, n):
        ret = float(np.log(closes[i] / closes[i - lookback]))
        out[i] = bt.Signal(date=i + 1, weight=1.0 if ret > 0 else -1.0)
    return out


def hold_effective(signals, hold, lookback):
    """Re-implementation of the holding-period carry (independent code path).

    effective[b] = signals[b - (b - lookback) % hold] for b >= lookback,
    else neutral. Past-only: each output bar depends on signals at or
    before that bar. At hold=1 this is the identity for b >= lookback.
    """
    n = len(signals)
    out = []
    for i in range(n):
        if i < lookback:
            out.append(bt.Signal(date=i + 1, weight=0.0))
        else:
            idx = i - (i - lookback) % hold
            out.append(bt.Signal(date=i + 1, weight=signals[idx].weight))
    return out


def regime_verdict(medians, nulls):
    cand_disp = float(np.std(np.array(medians)))
    null_disp = float(np.std(np.array(nulls)))
    if all(abs(m) <= OUTLIER_TOL for m in medians):
        return "CONSISTENT_WITH_NOISE"
    if cand_disp > 2.0 * null_disp:
        return "REGIME_DEPENDENT"
    if all(m < 0 for m in medians):
        return "REGIME_STABLE_LOSS"
    return "REGIME_STABLE"


def segment_medians(ticker, s, e, hold):
    """Fresh per-segment candidate median (direct walk_forward on the
    full-series hold-transformed signal slice) and null median (framework
    noise_benchmark, warmup=0/overlap=0) for one segment."""
    bars, _ = bt.load_ticker(ticker)
    closes = bars.closes_array()
    seg_bars = list(bars)[s:e]
    eff = hold_effective(momentum_signals(closes, LOOKBACK), hold, LOOKBACK)
    sig = eff[s:e]
    res = bt.walk_forward(seg_bars, sig, train_window=TRAIN, test_window=TEST,
                          warmup=WARM, overlap_window=OVERLAP,
                          cfg=bt.BacktestConfig())
    cand_log = np.array([np.log1p(np.clip(f.metrics["total_return"], -1.0 + 1e-12, None))
                         for f in res.folds], dtype=np.float64)
    noise = noise_benchmark(bars=seg_bars, param_grid=[{"hold": hold}],
                            train_window=TRAIN, test_window=TEST,
                            warmup=0, overlap_window=0, periods_per_year=252,
                            seed=42)
    return float(np.median(cand_log)), float(noise.baseline_median_log_return)


def is_edge(verdict, medians):
    return verdict == "REGIME_STABLE" and all(m > 0 for m in medians)


def classify(univ):
    """Re-derive profiles + effect classification from published artifact
    values via the predeclared rule."""
    ticker_order = univ["ticker_order"]
    edge_counts = {str(h): 0 for h in HOLD_PERIODS}
    profiles = {}
    for t in ticker_order:
        flags = []
        for h in HOLD_PERIODS:
            pa = univ["hold_sums"][str(h)]["per_asset"][t]
            e = is_edge(pa["verdict"], pa["medians"])
            flags.append(e)
            if e:
                edge_counts[str(h)] += 1
        n = sum(flags)
        profiles[t] = ("STABLE_EDGE" if n == len(flags)
                       else "SINGULAR" if n == 1
                       else "WEAKENS" if n > 1 else "NO_EDGE")
    h1 = [t for t in ticker_order
          if is_edge(univ["hold_sums"]["1"]["per_asset"][t]["verdict"],
                     univ["hold_sums"]["1"]["per_asset"][t]["medians"])]
    holds_with = [h for h in HOLD_PERIODS if edge_counts[str(h)] > 0]
    h1_singular = [t for t in h1 if profiles[t] == "SINGULAR"]
    if edge_counts["1"] == 0 and not holds_with:
        eff = "HORIZON_DESTROYED"
    elif len(holds_with) == 1:
        eff = "HORIZON_SINGULAR"
    elif edge_counts["1"] > 0 and all(profiles[t] == "STABLE_EDGE" for t in h1) and not h1_singular:
        eff = "HORIZON_STABLE"
    else:
        eff = "HORIZON_SENSITIVE"
    return profiles, eff, edge_counts, h1


def load_artifact(path):
    with open(path) as f:
        return json.load(f)


def main():
    np.random.seed(42)
    art = load_artifact(ARTIFACT_PATH)
    assert art["dataset_id"] == DATASET_ID
    assert art["hold_periods"] == list(HOLD_PERIODS)
    assert art["lookback"] == LOOKBACK
    all_ok = True

    print("=== Gate 1: fresh walk_forward (+null) medians, AMZN/JPM x holds 1/2/3/5 ===")
    for asset in ["AMZN", "JPM"]:
        bars, _ = bt.load_ticker(asset)
        closes = bars.closes_array()
        labels = vol_blocks(closes, N_BLOCKS, WINDOW)
        runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
        lbls = [lab for lab, _, _ in runs]
        for hold in HOLD_PERIODS:
            medians, nulls, fresh_m, fresh_n = [], [], [], []
            for lab, s, e in runs:
                m, n = segment_medians(asset, s, e, hold)
                medians.append(round(m, 3))
                nulls.append(round(n, 3))
                fresh_m.append(m)
                fresh_n.append(n)
            pub = art["per_asset"][asset][str(hold)]
            regen = regime_verdict(fresh_m, fresh_n)
            status = ("MATCH" if medians == pub["medians"]
                      and nulls == pub["null_medians"]
                      and lbls == pub["segments"] else "MISMATCH")
            vstatus = "MATCH" if regen == pub["verdict"] else \
                f"RE_DERIVED={regen} (published {pub['verdict']}; rounding-boundary check)"
            if status != "MATCH" or regen != pub["verdict"]:
                all_ok = False
            print(f"  {asset} hold={hold} segments={lbls} medians={status} verdict={vstatus}")
            if status != "MATCH":
                print(f"    candidates recomputed {medians} vs published {pub['medians']}")
                print(f"    nulls      recomputed {nulls} vs published {pub['null_medians']}")

    print("\n=== Gate 2: fresh medians/nulls + verdict regeneration, all 10 assets x holds ===")
    for ticker in art["universe"]["ticker_order"]:
        bars, _ = bt.load_ticker(ticker)
        closes = bars.closes_array()
        labels = vol_blocks(closes, N_BLOCKS, WINDOW)
        runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
        lbls = [lab for lab, _, _ in runs]
        medians_ok = True
        verdict_ok = True
        for hold in HOLD_PERIODS:
            medians, nulls, fresh_m, fresh_n = [], [], [], []
            for lab, s, e in runs:
                m, n = segment_medians(ticker, s, e, hold)
                medians.append(round(m, 3))
                nulls.append(round(n, 3))
                fresh_m.append(m)
                fresh_n.append(n)
            pub = art["universe"]["hold_sums"][str(hold)]["per_asset"][ticker]
            if medians != pub["medians"] or nulls != pub["null_medians"] or lbls != pub["segments"]:
                medians_ok = False
                all_ok = False
                print(f"  [DEBUG] {ticker} hold={hold}: fresh medians={medians} nulls={nulls} "
                      f"vs published medians={pub['medians']} nulls={pub['null_medians']}")
            regen = regime_verdict(fresh_m, fresh_n)
            if regen != pub["verdict"]:
                verdict_ok = False
                all_ok = False
                print(f"  [DEBUG] {ticker} hold={hold}: fresh -> regenerated {regen} "
                      f"vs published {pub['verdict']}")
        status = "MATCH" if (medians_ok and verdict_ok) else "MISMATCH"
        print(f"  {ticker:6s} fresh medians/nulls -> {'MATCH' if medians_ok else 'MISMATCH'} | "
              f"verdicts -> {'MATCH' if verdict_ok else 'MISMATCH'} | overall {status}")

    print("\n=== Gate 3: H=1 identity (hold transform reduces to plain momentum) ===")
    ident_ok = True
    for ticker in art["universe"]["ticker_order"]:
        bars, _ = bt.load_ticker(ticker)
        closes = bars.closes_array()
        plain = momentum_signals(closes, LOOKBACK)
        eff1 = hold_effective(plain, 1, LOOKBACK)
        if [s.weight for s in eff1] != [s.weight for s in plain]:
            ident_ok = False
            print(f"  MISMATCH {ticker}: H=1 effective signal != plain momentum signal")
    print(f"  H=1 identity across 10 assets: {'MATCH' if ident_ok else 'MISMATCH'}")
    if not ident_ok:
        all_ok = False

    print("\n=== Gate 4: classification reproducibility from artifact values ===")
    univ = art["universe"]
    profiles, eff, edge_counts, h1 = classify(univ)
    pub_profiles = univ["hold_profiles"]
    prof_ok = profiles == pub_profiles
    eff_ok = eff == univ["effect_classification"]
    counts_ok = edge_counts == univ["edge_counts"]
    h1_ok = h1 == univ["h1_edge_assets"]
    stable_ok = [t for t in univ["ticker_order"] if profiles[t] == "STABLE_EDGE"] == univ["stable_edge_assets"]
    singular_ok = [t for t in univ["ticker_order"] if profiles[t] == "SINGULAR"] == univ["singular_assets"]
    for t in univ["ticker_order"]:
        st = "MATCH" if profiles[t] == pub_profiles[t] else "MISMATCH"
        if st != "MATCH":
            all_ok = False
        print(f"  {t:6s} profile {profiles[t]} vs published {pub_profiles[t]} -> {st}")
    print(f"  edge_counts recomputed {edge_counts} vs published {univ['edge_counts']} -> "
          f"{'MATCH' if counts_ok else 'MISMATCH'}")
    print(f"  H=1 edge assets recomputed {h1} vs published {univ['h1_edge_assets']} -> "
          f"{'MATCH' if h1_ok else 'MISMATCH'}")
    print(f"  stable/singular asset lists -> {'MATCH' if (stable_ok and singular_ok) else 'MISMATCH'}")
    print(f"  effect classification recomputed {eff} vs published {univ['effect_classification']} -> "
          f"{'MATCH' if eff_ok else 'MISMATCH'}")
    if not (counts_ok and h1_ok and stable_ok and singular_ok and eff_ok):
        all_ok = False

    print("\nDeterminism: recomputing AMZN hold=3 segment medians twice.")
    bars, _ = bt.load_ticker("AMZN")
    closes = bars.closes_array()
    labels = vol_blocks(closes, N_BLOCKS, WINDOW)
    runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
    m1 = [round(segment_medians("AMZN", s, e, 3)[0], 3) for lab, s, e in runs]
    m2 = [round(segment_medians("AMZN", s, e, 3)[0], 3) for lab, s, e in runs]
    print(f"  r1: {m1}; r2: {m2} -> {'identical' if m1 == m2 else 'DIFFERENT'}")
    assert m1 == m2, "verification path not deterministic"

    print()
    if all_ok:
        print("All independent recomputations MATCH the check artifact "
              "(fresh medians/nulls/verdicts, H=1 identity holds, classification "
              "reproducible, determinism confirmed).")
    else:
        print("MISMATCH FOUND: the check artifact does not reproduce via the "
              "independent path. Investigate before recording results.")
        sys.exit(1)
    print("NOTE: research/simulation only. No live trading or production "
          "execution. Momentum holding-period sensitivity independent "
          "verification (campaign R-002): exploratory simulation.")


if __name__ == "__main__":
    main()
