"""Independent verification of the momentum cost-sensitivity artifact.

This verifier deliberately does NOT import `momentum_cost_sensitivity.py`. It
re-derives every compared quantity from `research.backtest` through a separate
code path so that an implementation defect in the check cannot be confirmed by
the check's own helpers.

Gates:
  1. Fresh recomputation of AMZN/JPM at lookbacks 3/5/10 and cost multipliers
     0.0/1.0/4.0: per-segment medians, null medians and verdicts must MATCH the
     artifact at the artifact's 3-decimal precision.
  2. Fresh recomputation for all 10 assets at lookback 5 across the full cost
     grid: verdicts must MATCH, and the cost-robustness class regenerated from
     unrounded medians must MATCH the artifact's class.
  3. Zero-cost cross-consistency against the already-verified
     `momentum_lookback_sweep_results.json` (activation 37361000967): the
     zero-cost medians for lookbacks 3/5/10 must MATCH that artifact.
  4. Determinism: an independent rerun of the target subset must be identical.

Research / simulation only. No live trading or production execution.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import research.backtest as bt
from research.data.preflight import load_manifest

DATASET_ID = "yf-ohlcv-universe-2009-to-2026-10-03"
TRAIN, TEST, WARM, OVERLAP = 252, 84, 60, 60
WINDOW, N_BLOCKS, MIN_SEGMENT_BARS = 60, 4, 400
LOOKBACKS = (3, 5, 10)
NULL_STABLE_MAX_DISPERSION = 1.0
CANONICAL_COST = dict(
    commission_per_trade=2.0,
    commission_per_share=0.003,
    slippage_cents=2.0,
    slippage_proportional=0.0005,
)
ARTIFACT_DIR = Path.cwd() / "state" / "check_artifacts"
ARTIFACT_PATH = ARTIFACT_DIR / "momentum_cost_sensitivity_results.json"
PRIOR_PATH = ARTIFACT_DIR / "momentum_lookback_sweep_results.json"


def cfg_for(multiplier):
    return bt.BacktestConfig(
        initial_capital=1e6,
        target_exposure=1.0,
        commission_per_trade=CANONICAL_COST["commission_per_trade"] * multiplier,
        commission_per_share=CANONICAL_COST["commission_per_share"] * multiplier,
        slippage_cents=CANONICAL_COST["slippage_cents"] * multiplier,
        slippage_proportional=CANONICAL_COST["slippage_proportional"] * multiplier,
    )


def fresh_cell(bars, lookback, multiplier):
    closes = np.asarray(bars.closes_array(), dtype=np.float64)
    labels = bt.volatility_blocks(closes, n_blocks=N_BLOCKS, window=WINDOW)
    seg_fn = bt.segment_fn_from_labels(labels)
    signals = bt.momentum_signals(closes, lookback=lookback)
    res = bt.stress_segments(
        signals_fn=bt.momentum_signals,
        bars=bars,
        signals=signals,
        param_grid=[{"lookback": lookback}],
        baseline=(("lookback", lookback),),
        segment_fn=seg_fn,
        train_window=TRAIN,
        test_window=TEST,
        warmup=WARM,
        overlap_window=OVERLAP,
        cfg=cfg_for(multiplier),
        periods_per_year=252,
        min_segment_bars=MIN_SEGMENT_BARS,
    )
    return dict(
        medians=[float(s.baseline_median_log_return) for s in res.scenarios],
        null_medians=[float(s.noise_median_log_return) for s in res.scenarios],
        null_dispersion=float(res.null_dispersion),
        verdict=res.overall_verdict,
    )


def is_edge(cell):
    return cell["verdict"] == "REGIME_STABLE" and all(m > 0 for m in cell["medians"])


def class_from(cells_by_multiplier, lookbacks):
    def edges(mult):
        key = f"{mult:.1f}"
        return sum(
            1 for lb in lookbacks if is_edge(cells_by_multiplier[str(lb)][key])
        )

    if edges(2.0) >= 2:
        return "ROBUST_TO_2X"
    if edges(1.0) >= 2:
        return "SURVIVES_CANONICAL"
    if edges(0.0) >= 2:
        return "ELIMINATED_BY_COST"
    return "NO_EDGE"


def close_enough(a, b, tol=5e-4):
    return abs(a - b) <= tol


def main() -> int:
    manifest = load_manifest()
    assert manifest["dataset_id"] == DATASET_ID, manifest["dataset_id"]
    with open(ARTIFACT_PATH) as f:
        art = json.load(f)
    with open(PRIOR_PATH) as f:
        prior = json.load(f)

    failures = []
    checks = 0

    tickers = {}
    for entry in manifest["entries"]:
        tickers[entry["ticker"]] = bt.load_ticker(entry["ticker"])[0]

    print("=== Gate 1: fresh recomputation, AMZN/JPM x lookbacks 3/5/10 x cost 0/1/4 ===")
    for ticker in ("AMZN", "JPM"):
        for lb in LOOKBACKS:
            for mult in (0.0, 1.0, 4.0):
                fresh = fresh_cell(tickers[ticker], lb, mult)
                stored = art["per_asset"][ticker]["cells"][str(lb)][f"{mult:.1f}"]
                checks += 1
                ok_med = all(
                    close_enough(a, b)
                    for a, b in zip(fresh["medians"], stored["medians"])
                )
                ok_null = all(
                    close_enough(a, b)
                    for a, b in zip(fresh["null_medians"], stored["null_medians"])
                )
                ok_verdict = fresh["verdict"] == stored["verdict"]
                ok_null_stable = (
                    fresh["null_dispersion"] <= NULL_STABLE_MAX_DISPERSION
                ) == stored["null_stable"]
                if not (ok_med and ok_null and ok_verdict and ok_null_stable):
                    failures.append(
                        f"gate1 {ticker} lb{lb} x{mult}: "
                        f"medians {fresh['medians']} vs {stored['medians']}, "
                        f"nulls {fresh['null_medians']} vs {stored['null_medians']}, "
                        f"verdict {fresh['verdict']} vs {stored['verdict']}"
                    )
    print(f"  compared {checks} cells; mismatches so far: {len(failures)}")

    print("\n=== Gate 2: all assets, all lookbacks, full cost grid, class regeneration ===")
    grid = [float(m) for m in art["cost_multipliers"]]
    class_mismatch = 0
    for ticker in art["universe"]["ticker_order"]:
        cells = {}
        for lb in LOOKBACKS:
            cells[str(lb)] = {}
            for mult in grid:
                fresh = fresh_cell(tickers[ticker], lb, mult)
                stored = art["per_asset"][ticker]["cells"][str(lb)][f"{mult:.1f}"]
                cells[str(lb)][f"{mult:.1f}"] = fresh
                checks += 1
                ok = (
                    all(close_enough(a, b) for a, b in zip(fresh["medians"], stored["medians"]))
                    and all(
                        close_enough(a, b)
                        for a, b in zip(fresh["null_medians"], stored["null_medians"])
                    )
                    and fresh["verdict"] == stored["verdict"]
                )
                ok_null_stable = (
                    fresh["null_dispersion"] <= NULL_STABLE_MAX_DISPERSION
                ) == stored["null_stable"]
                if not (ok and ok_null_stable):
                    failures.append(
                        f"gate2 {ticker} lb{lb} x{mult}: "
                        f"medians {fresh['medians']} vs {stored['medians']}, "
                        f"verdict {fresh['verdict']} vs {stored['verdict']}, "
                        f"null_stable mismatch"
                    )
        regenerated = class_from(cells, LOOKBACKS)
        stored_class = art["per_asset"][ticker]["cost_class"]
        if regenerated != stored_class:
            class_mismatch += 1
            failures.append(
                f"gate2 class {ticker}: regenerated {regenerated} vs stored {stored_class}"
            )
    print(f"  class mismatches: {class_mismatch}")

    print("\n=== Gate 3: zero-cost column vs prior verified lookback-sweep artifact ===")
    prior_mismatch = 0
    for ticker in art["universe"]["ticker_order"]:
        for lb in LOOKBACKS:
            stored = art["per_asset"][ticker]["cells"][str(lb)]["0.0"]["medians"]
            base = prior["universe"]["per_asset"][ticker]["lookback_medians"][str(lb)]
            checks += 1
            if not all(close_enough(a, b) for a, b in zip(stored, base)):
                prior_mismatch += 1
                failures.append(
                    f"gate3 {ticker} lb{lb}: cost-grid zero {stored} vs prior {base}"
                )
    print(f"  zero-cost cells compared: {len(art['universe']['ticker_order']) * len(LOOKBACKS)}; "
          f"mismatches: {prior_mismatch}")

    print("\n=== Gate 4: determinism (independent rerun of the target subset) ===")
    rerun = {}
    for t in ("AMZN", "JPM"):
        rerun[t] = {}
        for lb in LOOKBACKS:
            rerun[t][str(lb)] = {}
            for m in (0.0, 1.0, 4.0):
                fresh = fresh_cell(tickers[t], lb, m)
                rerun[t][str(lb)][f"{m:.1f}"] = {
                    "medians": [round(x, 3) for x in fresh["medians"]],
                    "null_medians": [round(x, 3) for x in fresh["null_medians"]],
                    "verdict": fresh["verdict"],
                }
    first = {
        t: {lb: art["per_asset"][t]["cells"][lb] for lb in rerun[t]}
        for t in rerun
    }
    projected = {
        t: {
            lb: {
                k: {
                    "medians": first[t][lb][k]["medians"],
                    "null_medians": first[t][lb][k]["null_medians"],
                    "verdict": first[t][lb][k]["verdict"],
                }
                for k in ("0.0", "1.0", "4.0")
            }
            for lb in first[t]
        }
        for t in first
    }
    det_ok = json.dumps(rerun, sort_keys=True) == json.dumps(projected, sort_keys=True)
    print(f"  determinism: r1 == r2: {det_ok}")
    if not det_ok:
        failures.append("gate4 determinism mismatch")

    print("\n=== Gate 5: null-stability flags and the null-stable aggregate ===")
    unstable = []
    for ticker in art["universe"]["ticker_order"]:
        bad = [
            f"lb{lb}@{m:.1f}"
            for lb in LOOKBACKS
            for m in grid
            if art["per_asset"][ticker]["cells"][str(lb)][f"{m:.1f}"]["null_dispersion"]
            > NULL_STABLE_MAX_DISPERSION
        ]
        stored_bad = art["per_asset"][ticker]["null_unstable_cells"]
        checks += 1
        if bad != stored_bad:
            failures.append(f"gate5 {ticker}: recomputed {bad} vs stored {stored_bad}")
        if bad:
            unstable.append(ticker)
    if unstable != art["universe"]["null_unstable_assets"]:
        failures.append(
            f"gate5 null_unstable_assets: recomputed {unstable} vs stored "
            f"{art['universe']['null_unstable_assets']}"
        )
    stable = [t for t in art["universe"]["ticker_order"] if t not in unstable]
    recomputed_counts = {
        k: sum(1 for t in stable if art["per_asset"][t]["cost_class"] == k)
        for k in ("ROBUST_TO_2X", "SURVIVES_CANONICAL",
                  "ELIMINATED_BY_COST", "NO_EDGE")
    }
    checks += 1
    if recomputed_counts != art["universe"]["cost_class_counts_excluding_null_unstable"]:
        failures.append(
            f"gate5 excluding counts: recomputed {recomputed_counts} vs stored "
            f"{art['universe']['cost_class_counts_excluding_null_unstable']}"
        )
    print(f"  null-unstable assets: {unstable}")
    print(f"  excluding counts recomputed: {recomputed_counts}")

    print("\n=== Verification summary ===")
    print(f"  cells compared: {checks}")
    print(f"  failures: {len(failures)}")
    for f in failures:
        print(f"  FAIL {f}")
    print(f"  artifact h1_falsified: {art['h1_falsified']}")
    print(f"  artifact classification: {art['cost_robustness_classification']}")
    print("  VERIFICATION " + ("PASSED" if not failures else "FAILED"))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())