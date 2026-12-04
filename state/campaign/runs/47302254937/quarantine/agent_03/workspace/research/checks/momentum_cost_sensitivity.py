"""Real-data transaction-cost sensitivity of the short-horizon momentum signal.

This is the R-001 focused task. The momentum class (long the previous
lookback-day return, hold 1 day, daily rebalance) has been admitted as
candidate positive evidence: a REGIME_STABLE positive edge in 7/10 of the
collected universe, shown to be lookback-robust (lookbacks 3/5/10) and
horizon-stable in magnitude. The remaining decision-relevant qualification is
execution cost: a mechanical, daily-rebalanced 1-day bet has high turnover, so
the question this test settles is:

  Does the short-horizon momentum edge survive conservative transaction-cost
  stress on the collected real-data universe?

Method (fixed a-priori, not tuned to OOS): for each collected ticker and each
lookback in LOOKBACKS = (3, 5, 10), momentum is walk-forward validated
(train=252d/test=84d/warmup=60d/overlap=60d) inside each of the 4 contiguous
volatility blocks of the real-data regime family, under a predeclared cost grid
COST_GRID. Each (lookback, cost) per-segment candidate median log return is
compared against the framework's coin-flip null run on the same segments under
the SAME cost configuration (the matched null): ``stress_segments`` threads the
``BacktestConfig`` to both the candidate ``parameter_sweep`` and the
``noise_benchmark``, so the null is subject to identical costs.

Predeclared cost grid (declared before execution; the middle level is the
repository's existing realistic cost model, used verbatim in
``examples/ma_crossover_real_data.py`` and ``examples/volatility_regime_filter.py``):
  - zero      : no commission, no slippage (reference; reproduces the
                zero-cost momentum evidence exactly at lookback 5).
  - realistic : commission_per_trade=2.0, commission_per_share=0.003,
                slippage_cents=2.0, slippage_proportional=0.0005.
  - stress2x  : 2x the realistic model (commission_per_trade=4.0,
                commission_per_share=0.006, slippage_cents=4.0,
                slippage_proportional=0.0010).

Classification scheme (predeclared; applied after the grid runs, never used to
select parameters). For one (asset, lookback) cell, let ``edge(cost)`` mean the
segment verdict is REGIME_STABLE with uniformly positive medians:
  - NO_EDGE_ZERO : not an edge even at zero cost (cost robustness is moot).
  - COST_ROBUST  : an edge at zero, realistic, AND stress2x.
  - COST_FRAGILE : an edge at zero cost that is lost at realistic or stress2x.

A-priori falsification prediction (declared before execution, not tuned to
results): the zero-cost per-fold edge (~0.05-0.10 log return) is an order of
magnitude larger than the per-fold cost drag expected from the realistic model
(~10-15 bps round trip on a $100 name times the number of rebalances in an
84-day test window), so the edge is expected to ATTENUATE but SURVIVE the
realistic cost model for the lookback-robust assets, and to attenuate further
under stress2x. Falsification: if the realistic cost model collapses the edge
to CONSISTENT_WITH_NOISE / negative for the majority of the previously-robust
assets, the momentum admission must be qualified as cost-fragile.

Research / simulation only. No live trading or production execution.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import research.backtest as bt
from research.data.preflight import load_manifest, sha256_file

DATASET_ID = "yf-ohlcv-universe-2009-to-2026-10-03"
SEED = 42
TRAIN, TEST, WARM, OVERLAP = 252, 84, 60, 60
WINDOW = 60
N_BLOCKS = 4
MIN_SEGMENT_BARS = 400
LOOKBACKS = (3, 5, 10)
ARTIFACT_DIR = Path.cwd() / "state" / "check_artifacts"
ARTIFACT_PATH = ARTIFACT_DIR / "momentum_cost_sensitivity_results.json"

# Predeclared cost grid. The middle level is the repository's existing
# realistic cost model (see examples/ma_crossover_real_data.py).
COST_GRID = {
    "zero": {},
    "realistic": {
        "commission_per_trade": 2.0,
        "commission_per_share": 0.003,
        "slippage_cents": 2.0,
        "slippage_proportional": 0.0005,
    },
    "stress2x": {
        "commission_per_trade": 4.0,
        "commission_per_share": 0.006,
        "slippage_cents": 4.0,
        "slippage_proportional": 0.0010,
    },
}
COST_ORDER = ("zero", "realistic", "stress2x")


def make_cfg(cost_name):
    """BacktestConfig for one predeclared cost level (initial capital/exposure fixed)."""
    return bt.BacktestConfig(initial_capital=1e6, target_exposure=1.0, **COST_GRID[cost_name])


def segment_result(ticker, bars, lookback, cost_name):
    """Walk-forward regime-stability result for one ticker/lookback/cost level.

    Uses the framework ``stress_segments`` with the cost ``cfg`` threaded to
    both the candidate sweep and the matched coin-flip null.
    """
    closes = bars.closes_array() if isinstance(bars, bt.BarSequence) else np.array(
        [float(b.close) for b in bars], dtype=np.float64)
    labels = bt.volatility_blocks(closes, n_blocks=N_BLOCKS, window=WINDOW)
    seg_fn = bt.segment_fn_from_labels(labels)
    sig = bt.momentum_signals(closes, lookback=lookback)
    if len(sig) != len(closes):
        raise ValueError(f"{ticker}: signals {len(sig)} != bars {len(closes)}")
    res = bt.stress_segments(
        signals_fn=bt.momentum_signals,
        bars=bars,
        signals=sig,
        param_grid=[{"lookback": lookback}],
        baseline=(("lookback", lookback),),
        segment_fn=seg_fn,
        train_window=TRAIN,
        test_window=TEST,
        warmup=WARM,
        overlap_window=OVERLAP,
        cfg=make_cfg(cost_name),
        periods_per_year=252,
        min_segment_bars=MIN_SEGMENT_BARS,
    )
    return dict(
        segments=[s.name for s in res.scenarios],
        medians=[round(float(s.baseline_median_log_return), 3) for s in res.scenarios],
        null_medians=[round(float(s.noise_median_log_return), 3) for s in res.scenarios],
        candidate_dispersion=round(float(res.candidate_dispersion), 3),
        null_dispersion=round(float(res.null_dispersion), 3),
        n_folds=res.n_folds,
        verdict=res.overall_verdict,
    )


def is_edge(sr):
    """A positive, regime-stable edge: REGIME_STABLE with uniformly positive medians."""
    return sr["verdict"] == "REGIME_STABLE" and all(m > 0 for m in sr["medians"])


def cost_class(zero_sr, real_sr, stress_sr):
    """Predeclared per-cell cost-robustness classification."""
    if not is_edge(zero_sr):
        return "NO_EDGE_ZERO"
    if is_edge(real_sr) and is_edge(stress_sr):
        return "COST_ROBUST"
    return "COST_FRAGILE"


def asset_median(sr):
    """Scalar per-asset summary: median of the segment medians."""
    return float(np.median(np.array(sr["medians"], dtype=np.float64)))


def main() -> int:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest()
    assert manifest["dataset_id"] == DATASET_ID, manifest["dataset_id"]

    print("=== 1. Manifest integrity ===")
    for entry in manifest["entries"]:
        actual = sha256_file(Path(entry["location"]))
        print(f"  {entry['ticker']}: {'OK' if actual == entry['checksum_sha256'] else 'MISMATCH'}")
    print(f"  dataset: {manifest['dataset_id']}")
    print(f"  universe: {len(manifest['universe'])}")

    print("\n=== 2. Data preflight (research/data/preflight.py) ===")
    sys.path.insert(0, str(Path.cwd() / "research" / "data"))
    from importlib import import_module
    pf = import_module("preflight")
    rc = pf.main()
    if rc != 0:
        print("PREFLIGHT FAILED; aborting real-data run.")
        sys.exit(1)

    print("\n=== 3. Leakage review per asset (lookback=5, zero cost reference) ===")
    target = ["AMZN", "JPM"]
    tickers = {}
    for ticker in target:
        bars, dates = bt.load_ticker(ticker)
        tickers[ticker] = bars
        closes = bars.closes_array()
        signals = bt.momentum_signals(closes, lookback=5)
        bt.check_signal_integrity(signals, [b.date for b in bars], warmup=0)
        res = bt.run_bars(list(bars), signals, bt.BacktestConfig(initial_capital=1e6))
        bt.check_equity_matches_fills(res.equity_curve, res.trades, closes, 1e6)
        total_return = (res.equity_curve[-1] - 1e6) / 1e6
        print(f"  {ticker}: {bars.n_bars} bars, momentum signals {len(signals)}, "
              f"leakage [PASS], total_return {total_return:+.3f}")
    print("  no-look-ahead: momentum sign at bar t uses closes[:t] only; "
          "neutral bars before the lookback window carry the equity forward.")

    print("\n=== 4. Cost grid (predeclared) ===")
    for name in COST_ORDER:
        print(f"  {name:10s}: {COST_GRID[name]}")
    print("  lookbacks: {} | walk-forward train={}d/test={}d/warmup={}d/overlap={}d | "
          "4 volatility blocks | min {} bars/segment".format(
              list(LOOKBACKS), TRAIN, TEST, WARM, OVERLAP, MIN_SEGMENT_BARS))
    print("  matched null: the coin-flip null is run under the SAME cost cfg as the "
          "candidate (stress_segments threads cfg to noise_benchmark).")

    # Full universe.
    all_tickers = {}
    for entry in manifest["entries"]:
        ticker = entry["ticker"]
        all_tickers[ticker] = bt.load_ticker(ticker)[0]
    ticker_order = list(all_tickers.keys())

    # per_cell[lookback][cost][ticker] = segment_result.
    per_cell = {}
    for lb in LOOKBACKS:
        per_cell[str(lb)] = {}
        for cost_name in COST_ORDER:
            per_cell[str(lb)][cost_name] = {
                t: segment_result(t, all_tickers[t], lb, cost_name) for t in ticker_order
            }
            print(f"  ran lookback={lb} cost={cost_name}")

    # Classification per (lookback, ticker) and per-asset roll-up.
    classification = {}
    class_counts = {"COST_ROBUST": 0, "COST_FRAGILE": 0, "NO_EDGE_ZERO": 0}
    asset_robust_lookbacks = {}
    for t in ticker_order:
        asset_robust_lookbacks[t] = []
        for lb in LOOKBACKS:
            cls = cost_class(
                per_cell[str(lb)]["zero"][t],
                per_cell[str(lb)]["realistic"][t],
                per_cell[str(lb)]["stress2x"][t],
            )
            classification[f"{lb}:{t}"] = cls
            class_counts[cls] += 1
            if cls == "COST_ROBUST":
                asset_robust_lookbacks[t].append(lb)

    # Summary: per (lookback, cost) edge counts / verdict counts / cross-asset median.
    summary_cells = {}
    for lb in LOOKBACKS:
        summary_cells[str(lb)] = {}
        for cost_name in COST_ORDER:
            cell = per_cell[str(lb)][cost_name]
            verdict_counts = {}
            for t in ticker_order:
                v = cell[t]["verdict"]
                verdict_counts[v] = verdict_counts.get(v, 0) + 1
            n_edge = sum(1 for t in ticker_order if is_edge(cell[t]))
            ameds = [asset_median(cell[t]) for t in ticker_order]
            summary_cells[str(lb)][cost_name] = dict(
                n_edge=n_edge,
                verdict_counts=verdict_counts,
                cross_asset_median_asset_median=round(float(np.median(ameds)), 4),
                mean_asset_median=round(float(np.mean(ameds)), 4),
            )

    # Cost drag: mean over assets of (asset_median(cost) - asset_median(zero)).
    cost_drag = {}
    for lb in LOOKBACKS:
        z = {t: asset_median(per_cell[str(lb)]["zero"][t]) for t in ticker_order}
        drag = {}
        for cost_name in ("realistic", "stress2x"):
            diffs = [asset_median(per_cell[str(lb)][cost_name][t]) - z[t] for t in ticker_order]
            drag[cost_name] = round(float(np.mean(diffs)), 4)
        cost_drag[str(lb)] = drag

    # Assets whose edge is cost-robust at all three lookbacks (strongest evidence).
    assets_cost_robust_all3 = [t for t in ticker_order if len(asset_robust_lookbacks[t]) == 3]

    print("\n=== 5. Cost-robustness classification (per asset x lookback) ===")
    print("  class counts over {} cells: {}".format(
        len(ticker_order) * len(LOOKBACKS), class_counts))
    print("  assets COST_ROBUST at all 3 lookbacks: {}".format(assets_cost_robust_all3))
    for t in ticker_order:
        per_lb = []
        for lb in LOOKBACKS:
            per_lb.append("{}:{}".format(lb, classification[f"{lb}:{t}"]))
        print("    {:6s} {}".format(t, "  ".join(per_lb)))
    print("")

    print("=== 6. Per (lookback, cost) summary ===")
    for lb in LOOKBACKS:
        print("  lookback {}:".format(lb))
        for cost_name in COST_ORDER:
            s = summary_cells[str(lb)][cost_name]
            print("    {:10s} n_edge={:2d} verdicts={} cross_asset_median={:+.4f} "
                  "mean={:+.4f}".format(
                      cost_name, s["n_edge"], s["verdict_counts"],
                      s["cross_asset_median_asset_median"], s["mean_asset_median"]))
        print("    cost drag vs zero (mean asset-median): {}".format(cost_drag[str(lb)]))
    print("")

    # Determinism: rerun the AMZN subset for lookback 5 / realistic and compare.
    res2 = {t: segment_result(t, tickers[t], 5, "realistic") for t in target}
    out1 = json.dumps({t: per_cell["5"]["realistic"][t] for t in target}, sort_keys=True)
    out2 = json.dumps(res2, sort_keys=True)
    print("determinism: r1 == r2 (AMZN/JPM lookback5 realistic): {}".format(out1 == out2))
    assert out1 == out2, "non-deterministic output"

    artifact = dict(
        dataset_id=DATASET_ID,
        seed=SEED,
        lookbacks=list(LOOKBACKS),
        cost_grid=COST_GRID,
        cost_order=list(COST_ORDER),
        train=TRAIN, test=TEST, warmup=WARM, overlap=OVERLAP,
        window=WINDOW, n_blocks=N_BLOCKS, min_segment_bars=MIN_SEGMENT_BARS,
        a_priori_prediction=(
            "Momentum edge expected to attenuate but survive the realistic cost model "
            "for lookback-robust assets, and attenuate further under stress2x; "
            "falsified if the realistic model collapses the edge to noise/negative for "
            "the majority of previously-robust assets."
        ),
        per_cell=per_cell,
        classification=classification,
        class_counts=class_counts,
        assets_cost_robust_all3=assets_cost_robust_all3,
        asset_robust_lookbacks=asset_robust_lookbacks,
        summary_cells=summary_cells,
        cost_drag=cost_drag,
        ticker_order=ticker_order,
    )
    with open(ARTIFACT_PATH, "w") as f:
        json.dump(artifact, f, indent=2, sort_keys=True)
    print("artifact written to: {}".format(ARTIFACT_PATH))
    print("NOTE: research/simulation only. No live trading or production "
          "execution. Momentum cost-sensitivity across the collected universe: "
          "exploratory simulation.")
    return 0


if __name__ == "__main__":
    sys.exit(main())