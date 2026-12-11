"""Independent verification of `research/checks/momentum_hold_period_sensitivity.py`.

Gates:
 1. Fresh recomputation (AMZN/JPM, all holds): re-implemented
    `volatility_blocks`, segment reconstruction, corrected momentum signs,
    hold transform, and fold-log aggregation via `walk_forward`; coin-flip
    null via the framework `noise_benchmark` on the same segments. No call
    to `stress_segments` or the check's helpers (independent code path).
 2. Universe fresh recomputation (all 10 assets, all holds): segment
    medians via the same fresh path; verdict regenerated from recomputed
    medians + artifact null medians; all compared to the artifact.
 3. Classification reproducibility: positive-edge indicators, per-asset
    profiles, and the universe effect classification re-derived from the
    artifact medians/verdicts via the documented predeclared rule,
    independently of the check's computation.
 4. Divergence reporting vs `momentum_results.json` (framework-defect
    artifact): the corrected H=1 column is compared and the divergence is
    printed explicitly. (A MATCH is NOT expected -- the admitted artifact
    used the always-long defective signal; see check docstring. This gate
    documents the divergence; it does not fail on it.)
 5. Determinism of the verification path (AMZN H=1 recomputed twice).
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
SEED = 42
LOOKBACK = 5
TRAIN, TEST, WARM, OVERLAP = 252, 84, 60, 60
WINDOW = 60
N_BLOCKS = 4
MIN_SEGMENT_BARS = 400
HOLD_PERIODS = (1, 2, 3, 5)
ARTIFACT_PATH = Path.cwd() / "state" / "check_artifacts" / "momentum_hold_period_sensitivity_results.json"
MOM_ARTIFACT = Path.cwd() / "state" / "check_artifacts" / "momentum_results.json"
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
        if i != 0 and labels[i] != cur:
            if i - run_start >= min_segment_bars:
                runs.append((cur, run_start, i))
            cur = labels[i]
            run_start = i
    if len(labels) - run_start >= min_segment_bars:
        runs.append((cur, run_start, len(labels)))
    return runs


def corrected_signals(closes, lookback):
    """Fresh implementation of the corrected momentum sign (net return)."""
    n = len(closes)
    out = [bt.Signal(date=i + 1, weight=0.0) for i in range(n)]
    lb = int(lookback)
    for i in range(lb, n):
        ret = float(np.log(closes[i]) - np.log(closes[i - lb]))
        out[i] = bt.Signal(date=i + 1, weight=1.0 if ret > 0 else -1.0)
    return out


def hold_signals(signals, hold):
    """Fresh implementation of the hold transform (segment-local phase)."""
    n = len(signals)
    out = list(signals)
    for i in range(n):
        if i < LOOKBACK:
            out[i] = bt.Signal(date=i + 1, weight=0.0)
        else:
            idx = i - (i - LOOKBACK) % int(hold)
            out[i] = bt.Signal(date=i + 1, weight=signals[idx].weight)
    return out


def segment_median(ticker, s, e, hold):
    """Fresh walk_forward median + framework null for one segment/hold."""
    bars, dates = bt.load_ticker(ticker)
    closes = bars.closes_array()
    seg_bars = list(bars)[s:e]
    seg_closes = closes[s:e]
    seg_signals = hold_signals(corrected_signals(seg_closes, LOOKBACK), hold)
    res = bt.walk_forward(
        seg_bars, seg_signals, train_window=TRAIN, test_window=TEST,
        warmup=WARM, overlap_window=OVERLAP, cfg=bt.BacktestConfig())
    cand_log = np.array([np.log1p(np.clip(f.metrics["total_return"], -1.0 + 1e-12, None))
                         for f in res.folds], dtype=np.float64)
    noise = noise_benchmark(
        bars=seg_bars,
        param_grid=[{"hold": hold}],
        train_window=TRAIN, test_window=TEST,
        warmup=0, overlap_window=0, periods_per_year=252)
    return float(np.median(cand_log)), float(noise.baseline_median_log_return), len(res.folds)


def load_artifact(path):
    with open(path) as f:
        return json.load(f)


def verdict_from(medians, null_medians):
    cand_disp = float(np.std(np.array(medians)))
    null_disp = float(np.std(np.array(null_medians)))
    if all(abs(m) <= VERDICT_TOL for m in medians):
        return "CONSISTENT_WITH_NOISE"
    if cand_disp > 2.0 * null_disp:
        return "REGIME_DEPENDENT"
    if all(m < 0 for m in medians):
        return "REGIME_STABLE_LOSS"
    return "REGIME_STABLE"


def main():
    np.random.seed(42)
    art = load_artifact(ARTIFACT_PATH)
    assert art["dataset_id"] == DATASET_ID, "manifest id mismatch"
    assert art["lookback"] == LOOKBACK
    assert art["hold_periods"] == list(HOLD_PERIODS)
    all_ok = True

    # --- Gate 1: fresh AMZN/JPM recomputation, all holds -------------------
    print("=== Gate 1: fresh walk_forward + noise_benchmark (AMZN, JPM, all holds) ===")
    for asset in ["AMZN", "JPM"]:
        bars, dates = bt.load_ticker(asset)
        closes = bars.closes_array()
        labels = vol_blocks(closes, N_BLOCKS, WINDOW)
        runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
        lbls = [lab for lab, _, _ in runs]
        for hold in HOLD_PERIODS:
            medians, nulls = [], []
            for lab, s, e in runs:
                m, nn, nf = segment_median(asset, s, e, hold)
                medians.append(round(m, 3))
                nulls.append(round(nn, 3))
            pub = art["per_asset"][asset][str(hold)]
            pub_medians = [round(v, 3) for v in pub["medians"]]
            pub_nulls = [round(v, 3) for v in pub["null_medians"]]
            status = ("MATCH" if medians == pub_medians and nulls == pub_nulls
                      and lbls == pub["segments"] else "MISMATCH")
            if status != "MATCH":
                all_ok = False
            print("  {} hold={}: segments={} -> {}".format(asset, hold, lbls, status))
            if status != "MATCH":
                print("    medians recomputed {} vs published {}".format(medians, pub_medians))
                print("    nulls   recomputed {} vs published {}".format(nulls, pub_nulls))
                print("    pub segs {}".format(pub["segments"]))

    # --- Gate 2: fresh universe recomputation, all holds -------------------
    print("\n=== Gate 2: fresh universe medians + regenerated verdicts (all holds) ===")
    ticker_order = art["universe"]["ticker_order"]
    regen = {}
    for hold in HOLD_PERIODS:
        hs = art["universe"]["hold_sums"][str(hold)]["per_asset"]
        regen[str(hold)] = {}
        for ticker in ticker_order:
            bars, dates = bt.load_ticker(ticker)
            closes = bars.closes_array()
            labels = vol_blocks(closes, N_BLOCKS, WINDOW)
            runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
            lbls = [lab for lab, _, _ in runs]
            medians = [round(segment_median(ticker, s, e, hold)[0], 3)
                       for lab, s, e in runs]
            pub = hs[ticker]
            pub_medians = [round(v, 3) for v in pub["medians"]]
            regen[str(hold)][ticker] = (medians, lbls)
            status = "MATCH" if medians == pub_medians and lbls == pub["segments"] else "MISMATCH"
            if status != "MATCH":
                all_ok = False
                print("  [DEBUG] {} hold={}: recomputed {} lbls={} vs published {} segs={}".format(
                    ticker, hold, medians, lbls, pub_medians, pub["segments"]))
        counts = {}
        for ticker in ticker_order:
            medians, _ = regen[str(hold)][ticker]
            nulls = hs[ticker]["null_medians"]
            v = verdict_from(medians, nulls)
            counts[v] = counts.get(v, 0) + 1
            if v != hs[ticker]["verdict"]:
                all_ok = False
                print("  VERDICT MISMATCH {} hold={}: regenerated {} vs published {}".format(
                    ticker, hold, v, hs[ticker]["verdict"]))
        pub_counts = art["universe"]["hold_sums"][str(hold)]["verdict_counts"]
        cstatus = "MATCH" if all(pub_counts.get(k, 0) == counts.get(k, 0)
                                 for k in set(pub_counts) | set(counts)) else "MISMATCH"
        if cstatus != "MATCH":
            all_ok = False
        print("  hold={}: verdict counts regenerated {} vs published {} -> {}".format(
            hold, counts, pub_counts, cstatus))

    # --- Gate 3: classification reproducibility -----------------------------
    print("\n=== Gate 3: classification reproducibility from artifact ===")
    def has_edge(medians, verdict):
        return verdict == "REGIME_STABLE" and all(m > 0 for m in medians)

    def profile(flags):
        n = sum(bool(x) for x in flags)
        if n == len(flags):
            return "STABLE_EDGE"
        if n == 1:
            return "SINGULAR"
        if n > 1:
            return "WEAKENS"
        return "NO_EDGE"

    uni = art["universe"]
    edge_ind = {}
    profs = {}
    for t in uni["ticker_order"]:
        flags = [has_edge(uni["hold_sums"][str(h)]["per_asset"][t]["medians"],
                          uni["hold_sums"][str(h)]["per_asset"][t]["verdict"])
                 for h in HOLD_PERIODS]
        edge_ind[t] = flags
        profs[t] = profile(flags)

    ref = [t for t in uni["ticker_order"] if edge_ind[t][0]]
    stable_ref = all(all(edge_ind[t]) for t in ref) and bool(ref)
    singular = [t for t in uni["ticker_order"] if profs[t] == "SINGULAR"]
    multi = [t for t in uni["ticker_order"] if profs[t] in ("STABLE_EDGE", "WEAKENS")]
    any_edge = any(p != "NO_EDGE" for p in profs.values())
    sole_singular = len(singular) == 1 and not multi and any_edge
    ref_survives = any(edge_ind[t][i] for t in ref for i in range(1, len(HOLD_PERIODS)))
    mixed = bool(singular and multi)
    if stable_ref and not singular:
        effect = "HORIZON_STABLE"
    elif not multi:
        if singular and sole_singular:
            effect = "HORIZON_SINGULAR"
        elif singular and not ref_survives:
            effect = "HORIZON_DESTROYED"
        elif singular:
            effect = "HORIZON_SINGULAR"
        else:
            effect = "HORIZON_DESTROYED"
    elif stable_ref:
        effect = "HORIZON_STABLE"
    else:
        effect = "HORIZON_SENSITIVE"

    pstatus = "MATCH" if profs == uni["hold_profiles"] else "MISMATCH"
    estatus = "MATCH" if effect == uni["effect_classification"] else "MISMATCH"
    rstatus = "MATCH" if ref == uni["reference_assets"] else "MISMATCH"
    mstatus = "MATCH" if mixed == uni["mixed_modifier"] else "MISMATCH"
    for t in uni["ticker_order"]:
        print("  {:6s}: profile {} (artifact {})".format(
            t, profs[t], uni["hold_profiles"].get(t)))
    print("  profiles -> {} | effect {} ({}) -> {} | reference {} -> {} | mixed {} -> {}".format(
        pstatus, effect, uni["effect_classification"], estatus,
        ref, rstatus, mixed, mstatus))
    if "MISMATCH" in (pstatus, estatus, rstatus, mstatus):
        all_ok = False

    # --- Gate 4: divergence reporting vs momentum_results.json -------------
    print("\n=== Gate 4: corrected H=1 vs momentum_results.json (framework-defect) ===")
    mom = load_artifact(MOM_ARTIFACT)
    h1 = art["universe"]["hold_sums"]["1"]["per_asset"]
    mom_pa = mom["universe"]["per_asset"]
    n_match = 0
    for t in mom_pa:
        same_med = h1[t]["medians"] == mom_pa[t]["medians"]
        same_ver = h1[t]["verdict"] == mom_pa[t]["verdict"]
        if same_med and same_ver:
            n_match += 1
        print("  {}: corrected medians {} verdict {} | defect-artifact medians {} verdict {} -> {}".format(
            t, h1[t]["medians"], h1[t]["verdict"], mom_pa[t]["medians"],
            mom_pa[t]["verdict"], "MATCH" if (same_med and same_ver) else "DIVERGE"))
    print("  {} / {} tickers match the framework-defect artifact (MATCH NOT expected; "
          "divergence documented, not a failure)".format(n_match, len(mom_pa)))

    # --- Gate 5: determinism -----------------------------------------------
    print("\nDeterminism: recomputing AMZN hold=1 medians twice (fresh path).")
    bars, dates = bt.load_ticker("AMZN")
    closes = bars.closes_array()
    labels = vol_blocks(closes, N_BLOCKS, WINDOW)
    runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
    m1 = [round(segment_median("AMZN", s, e, 1)[0], 3) for lab, s, e in runs]
    m2 = [round(segment_median("AMZN", s, e, 1)[0], 3) for lab, s, e in runs]
    print("  AMZN hold=1 r1: {}; r2: {} -> {}".format(
        m1, m2, "identical" if m1 == m2 else "DIFFERENT"))
    assert m1 == m2, "verification path not deterministic"

    print()
    if all_ok:
        print("All independent recomputations MATCH the check artifact (Gates 1-3, 5). "
              "Gate 4 divergence from the framework-defect momentum_results.json is "
              "documented above and is expected.")
    else:
        print("MISMATCH FOUND: Gates 1-3/5 failed. Investigate before recording results.")
        sys.exit(1)
    print("NOTE: research/simulation only. No live trading or production execution. "
          "Momentum hold-period sensitivity independent verification: exploratory simulation.")


if __name__ == "__main__":
    main()
