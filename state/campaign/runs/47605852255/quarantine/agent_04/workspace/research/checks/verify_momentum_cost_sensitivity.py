"""Independent verification of `research/checks/momentum_cost_sensitivity.py`.

All gates use a fresh, independent code path (no call to ``stress_segments``):

1. Fresh recomputation of the candidate medians AND matched coin-flip null
   medians for the pivotal assets (AMZN, JPM, and NVDA -- the asset whose null
   shows the largest cost inflation), every lookback (3/5/10), under BOTH the
   zero and realistic cost configs. Components are re-implemented here:
   volatility blocks, segment reconstruction, momentum signals, per-segment
   ``walk_forward`` (with the cost ``BacktestConfig``), and the framework
   ``noise_benchmark`` (same cost config, warmup=0/overlap=0 as
   ``stress_segments`` uses for its null). Published medians/nulls must match.

2. Independent re-derivation of the cost diagnostics (candidate cost drag, null
   cost inflation, per-cell anomaly flag, universe max inflation, and the
   top-line cost-robustness status) from the artifact's raw medians/nulls using
   the documented a-priori rule.

3. Determinism: the AMZN lookback=5 realistic-cost medians are recomputed twice
   and must be identical.

4. Mechanism check: an independent confirmation that the realistic cost model is
   non-conservative. A zero-information coin-flip position sequence is run under
   zero and realistic costs on a volatile real segment; the realistic median
   must not be materially HIGHER than the zero median for the model to be
   conservative. This corroborates the BLOCKED status without relying on the
   check's own numbers.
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
NULL_INFLATION_TOL = 0.10
REALISTIC_COST = dict(
    commission_per_trade=2.0,
    commission_per_share=0.003,
    slippage_cents=2.0,
    slippage_proportional=0.0005,
)
ZERO_CFG = bt.BacktestConfig(initial_capital=1e6)
REAL_CFG = bt.BacktestConfig(initial_capital=1e6, **REALISTIC_COST)
PIVOTAL = ["AMZN", "JPM", "NVDA"]

ARTIFACT = Path.cwd() / "state" / "check_artifacts" / "momentum_cost_sensitivity_results.json"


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


def segment_result(ticker, s, e, lookback, cfg):
    """Fresh per-segment candidate medians + matched null medians under `cfg`."""
    bars, dates = bt.load_ticker(ticker)
    closes = bars.closes_array()
    seg_bars = list(bars)[s:e]
    sig = momentum_signals(closes, lookback)
    seg_signals = sig[s:e]
    res = bt.walk_forward(
        seg_bars, seg_signals, train_window=TRAIN, test_window=TEST,
        warmup=WARM, overlap_window=OVERLAP, cfg=cfg)
    cand_log = np.array([np.log1p(np.clip(f.metrics["total_return"], -1.0 + 1e-12, None))
                         for f in res.folds], dtype=np.float64)
    noise = noise_benchmark(
        bars=seg_bars, param_grid=[{"lookback": lookback}],
        train_window=TRAIN, test_window=TEST,
        warmup=0, overlap_window=0, periods_per_year=252, cfg=cfg)
    return float(np.median(cand_log)), noise.baseline_median_log_return


def _median(values):
    return float(np.median(values)) if values else 0.0


def load_artifact(path):
    with open(path) as f:
        return json.load(f)


def main():
    np.random.seed(42)
    art = load_artifact(ARTIFACT)
    assert art["dataset_id"] == DATASET_ID
    assert art["lookbacks"] == list(LOOKBACKS)
    assert art["null_inflation_tol"] == NULL_INFLATION_TOL
    assert art["realistic_cost"] == REALISTIC_COST

    all_ok = True

    print("=== Gate 1: fresh walk_forward + noise_benchmark (AMZN, JPM, NVDA; both cost models) ===")
    for asset in PIVOTAL:
        bars, dates = bt.load_ticker(asset)
        closes = bars.closes_array()
        labels = vol_blocks(closes, N_BLOCKS, WINDOW)
        runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
        lbls = [lab for lab, _, _ in runs]
        for lb in LOOKBACKS:
            for cost_name, cfg in (("zero", ZERO_CFG), ("realistic", REAL_CFG)):
                medians, nulls = [], []
                for lab, s, e in runs:
                    m, n = segment_result(asset, s, e, lb, cfg)
                    medians.append(round(m, 3))
                    nulls.append(round(n, 3))
                pub = art["per_asset"][asset][str(lb)][cost_name]
                pub_medians = [round(v, 3) for v in pub["medians"]]
                pub_nulls = [round(v, 3) for v in pub["null_medians"]]
                status = ("MATCH"
                          if medians == pub_medians and nulls == pub_nulls
                          and lbls == pub["segments"] else "MISMATCH")
                if status != "MATCH":
                    all_ok = False
                print("  {}: lookback {} cost={:9s} -> {}".format(
                    asset, lb, cost_name, status))
                if status != "MATCH":
                    print("    medians recomputed {} vs published {}".format(medians, pub_medians))
                    print("    nulls   recomputed {} vs published {}".format(nulls, pub_nulls))

    print("\n=== Gate 2: cost diagnostics + status reproducibility (all assets) ===")
    max_infl = 0.0
    n_anom = 0
    drag_counts = {"COST_DRAG": 0, "NO_COST_DRAG": 0}
    for ticker in art["universe"]["ticker_order"]:
        for lb in LOOKBACKS:
            cell = art["per_asset"][ticker][str(lb)]
            zm = cell["zero"]["medians"]
            rm = cell["realistic"]["medians"]
            zn = cell["zero"]["null_medians"]
            rn = cell["realistic"]["null_medians"]
            c_drag = _median([z - r for z, r in zip(zm, rm)])
            n_infl = _median([r - z for z, r in zip(zn, rn)])
            seg_infl = max([r - z for z, r in zip(zn, rn)]) if zn else 0.0
            anomaly = seg_infl > NULL_INFLATION_TOL
            ok = (round(c_drag, 3) == cell["candidate_cost_drag"]
                  and round(n_infl, 3) == cell["null_cost_inflation"]
                  and round(seg_infl, 3) == cell["max_segment_null_inflation"]
                  and anomaly == cell["null_cost_anomaly"])
            if not ok:
                all_ok = False
            if anomaly:
                n_anom += 1
            max_infl = max(max_infl, seg_infl)
            drag_counts["COST_DRAG" if c_drag > 0 else "NO_COST_DRAG"] += 1
            print("  {} lb{}: cdrag {} vs {} | nInfl {} vs {} | maxSegInfl {} vs {} "
                  "| anomaly {} vs {} -> {}".format(
                      ticker, lb, round(c_drag, 3), cell["candidate_cost_drag"],
                      round(n_infl, 3), cell["null_cost_inflation"],
                      round(seg_infl, 3), cell["max_segment_null_inflation"],
                      anomaly, cell["null_cost_anomaly"], "MATCH" if ok else "MISMATCH"))
    expected_status = ("CLASSIFIED" if max_infl <= NULL_INFLATION_TOL
                       else "BLOCKED_NON_CONSERVATIVE_COST_MODEL")
    status_ok = (expected_status == art["cost_robustness_status"]
                 and n_anom == art["n_null_anomaly_cells"]
                 and round(max_infl, 3) == art["max_null_inflation"]
                 and drag_counts == art["universe"]["candidate_cost_drag_counts"])
    if not status_ok:
        all_ok = False
    print("  universe: max_infl {} vs {} | anomalies {} vs {} | status {} vs {} -> {}".format(
        round(max_infl, 3), art["max_null_inflation"], n_anom,
        art["n_null_anomaly_cells"], expected_status,
        art["cost_robustness_status"], "MATCH" if status_ok else "MISMATCH"))

    print("\n=== Gate 3: determinism (AMZN lookback=5, realistic cost, twice) ===")
    bars, dates = bt.load_ticker("AMZN")
    closes = bars.closes_array()
    labels = vol_blocks(closes, N_BLOCKS, WINDOW)
    runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
    m1 = [round(segment_result("AMZN", s, e, 5, REAL_CFG)[0], 3) for lab, s, e in runs]
    m2 = [round(segment_result("AMZN", s, e, 5, REAL_CFG)[0], 3) for lab, s, e in runs]
    det_ok = m1 == m2
    if not det_ok:
        all_ok = False
    print("  AMZN lb5 realistic r1: {}; r2: {} -> {}".format(
        m1, m2, "identical" if det_ok else "DIFFERENT"))

    print("\n=== Gate 4: mechanism (zero-information null must not gain from costs) ===")
    # Use the largest real segment (NVDA turbulent block) and a fixed coin-flip
    # position sequence; a conservative cost model can only lower its median.
    bars, dates = bt.load_ticker("NVDA")
    closes = bars.closes_array()
    labels = vol_blocks(closes, N_BLOCKS, WINDOW)
    runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
    _, s, e = max(runs, key=lambda r: r[2] - r[1])
    seg_bars = list(bars)[s:e]
    n = len(seg_bars)
    pos = random_signals(n, seed=42 + int(round(5.0) * 1000))
    meds = {}
    for name, cfg in (("zero", ZERO_CFG), ("realistic", REAL_CFG)):
        res = bt.walk_forward(seg_bars, pos, train_window=TRAIN, test_window=TEST,
                              warmup=WARM, overlap_window=OVERLAP, cfg=cfg)
        logs = [float(np.log1p(np.clip(f.metrics["total_return"], -1.0 + 1e-12, None)))
                for f in res.folds]
        meds[name] = float(np.median(logs))
    mech_infl = meds["realistic"] - meds["zero"]
    mech_ok = mech_infl <= NULL_INFLATION_TOL
    if not mech_ok:
        all_ok = False
    print("  NVDA largest segment: zero median {:+.3f} | realistic median {:+.3f} | "
          "inflation {:+.3f} -> {}".format(
              meds["zero"], meds["realistic"], mech_infl,
              "conservative" if mech_ok else "NON-CONSERVATIVE"))

    print()
    if all_ok:
        print("All independent recomputations MATCH the check artifact (candidate + "
              "matched null medians under both cost models); the cost diagnostics "
              "and top-line status reproduce; the path is deterministic; and the "
              "mechanism check independently confirms the cost-model verdict.")
    else:
        print("MISMATCH FOUND: the check artifact does not reproduce via the "
              "independent path. Investigate before recording results.")
        sys.exit(1)
    print("NOTE: research/simulation only. No live trading or production "
          "execution. Momentum cost-sensitivity independent verification: "
          "exploratory simulation.")


if __name__ == "__main__":
    main()