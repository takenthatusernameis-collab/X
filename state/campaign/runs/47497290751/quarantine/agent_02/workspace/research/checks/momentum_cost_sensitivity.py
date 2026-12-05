"""Bounded transaction-cost sensitivity of short-horizon momentum.

Objective (focused task R-001, campaign slot 02): the momentum cell
(lookback 5, activation 37318950814) and its lookback sweep (3/5/10,
activation 37361000967) were ADMITTED AS CANDIDATE POSITIVE EVIDENCE, but
execution-cost robustness was left as the decision-relevant qualification.
This check runs a *predeclared* cost grid for lookback 3/5/10 across the
collected 10-asset universe through the existing walk-forward regime gate
with a matched coin-flip null, and records an a-priori cost-robustness
prediction that is confirmed or refuted by the result.

Design is fixed a-priori and NOT tuned to the cost outcome:
- Signal: long the previous `lookback`-day return, hold 1 day, daily
  rebalance (`research.backtest.momentum_signals`) — unchanged.
- Lookbacks: 3, 5, 10 (the same grid as the lookback sweep).
- Cost grid (per-trade commission, per-share commission, fixed slippage
  cents, proportional slippage): the repository's canonical realistic
  cost model from `examples/ma_crossover_real_data.py`, plus zero cost as
  the reference, plus two progressively harsher stress levels. The grid
  is declared here before any result is seen.
- Walk-forward per segment: train=252d / test=84d / warmup=60d /
  overlap=60d, min 400 bars/segment, 4 contiguous volatility blocks
  (past-only `volatility_blocks`) — identical to the momentum checks.
- Each (asset, lookback, cost) cell's per-segment median log return is
  compared against a coin-flip sign null run on the SAME segments with
  the SAME cost config (a matched null: the null pays the same costs, so
  a cost-robust edge must clear the null that also pays costs).
- Determinism asserted via an internal independent recomputation of the
  AMZN/JPM subset.

A-priori falsification prediction (recorded before execution): a genuine
short-horizon autocorrelation edge should survive the canonical realistic
cost level (COST_REALISTIC) with a REGIME_STABLE positive edge in a
majority of the momentum assets, and should degrade monotonically as
costs rise. The cell is COST_ROBUST only if a positive REGIME_STABLE edge
persists at COST_REALISTIC for >= 2 lookbacks in the same assets that were
positive at zero cost; it is COST_FRAGILE if the positive edge collapses
to CONSISTENT_WITH_NOISE / REGIME_STABLE_LOSS at COST_REALISTIC; and
COST_SENSITIVE (mixed) otherwise. Either outcome closes the cell.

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

# Predeclared cost grid. Each entry: name -> BacktestConfig kwargs (cost
# fields only; initial_capital/warmup are supplied by the runner). The grid
# is fixed here, before any cost result is observed.
COST_GRID = [
    ("ZERO", dict(commission_per_trade=0.0, commission_per_share=0.0,
                  slippage_cents=0.0, slippage_proportional=0.0)),
    ("REALISTIC", dict(commission_per_trade=2.0, commission_per_share=0.003,
                       slippage_cents=2.0, slippage_proportional=0.0005)),
    ("STRESS_2X", dict(commission_per_trade=5.0, commission_per_share=0.010,
                       slippage_cents=5.0, slippage_proportional=0.0010)),
    ("STRESS_4X", dict(commission_per_trade=10.0, commission_per_share=0.020,
                       slippage_cents=10.0, slippage_proportional=0.0020)),
]
COST_NAMES = [name for name, _ in COST_GRID]
REFERENCE_COST = "ZERO"
REALISTIC_COST = "REALISTIC"

ARTIFACT_DIR = Path.cwd() / "state" / "check_artifacts"
ARTIFACT_PATH = ARTIFACT_DIR / "momentum_cost_sensitivity_results.json"


def cost_config(cost_kwargs, warmup):
    """Build the per-segment BacktestConfig for one cost level."""
    return bt.BacktestConfig(initial_capital=1e6, warmup_periods=warmup,
                             **cost_kwargs)


def segment_result(ticker, bars, lookback, cost_kwargs):
    """Walk-forward regime-stability result for one ticker/lookback/cost.

    Uses `stress_segments` with the given cost config for BOTH the candidate
    and the matched coin-flip null (the null is run inside `stress_segments`
    with the same cfg), so the comparison is cost-matched.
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
        cfg=cost_config(cost_kwargs, WARM),
        periods_per_year=252,
        min_segment_bars=MIN_SEGMENT_BARS,
    )
    return dict(
        segments=[s.name for s in res.scenarios],
        medians=[round(s.baseline_median_log_return, 3) for s in res.scenarios],
        null_medians=[round(s.noise_median_log_return, 3) for s in res.scenarios],
        candidate_dispersion=round(res.candidate_dispersion, 3),
        null_dispersion=round(res.null_dispersion, 3),
        n_folds=res.n_folds,
        verdict=res.overall_verdict,
    )


def cell_edge(sr):
    """EDGE / LOSS / NO_EDGE for one (asset, lookback, cost) cell.

    REGIME_STABLE with uniformly positive medians is a positive edge;
    REGIME_STABLE_LOSS is a stable loss; everything else is NO_EDGE.
    """
    if sr["verdict"] == "REGIME_STABLE" and all(m > 0 for m in sr["medians"]):
        return "EDGE"
    if sr["verdict"] == "REGIME_STABLE_LOSS":
        return "LOSS"
    return "NO_EDGE"


def cost_robustness(cost_results, lookback):
    """Per-asset cost-robustness verdict at one lookback, across the cost grid.

    Compares the EDGE status at REALISTIC to the reference (ZERO) cost:
    - COST_ROBUST  : positive REGIME_STABLE edge at REALISTIC.
    - COST_FRAGILE : edge at ZERO but no positive edge at REALISTIC.
    - NO_EDGE      : no positive edge even at ZERO cost.
    """
    ref = cell_edge(cost_results[REFERENCE_COST][str(lookback)])
    real = cell_edge(cost_results[REALISTIC_COST][str(lookback)])
    if real == "EDGE":
        return "COST_ROBUST"
    if ref == "EDGE" and real != "EDGE":
        return "COST_FRAGILE"
    return "NO_EDGE"


def main() -> int:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest()
    assert manifest["dataset_id"] == DATASET_ID, manifest["dataset_id"]

    print("=== 1. Manifest integrity ===")
    for entry in manifest["entries"]:
        actual = sha256_file(Path(entry["location"]))
        print(f"  {entry['ticker']}: {'OK' if actual == entry['checksum_sha256'] else 'MISMATCH'}")
    print(f"  dataset: {manifest['dataset_id']} | collection: {manifest['collection_date']} "
          f"| universe: {len(manifest['universe'])}")

    print("\n=== 2. Data preflight (research/data/preflight.py) ===")
    sys.path.insert(0, str(Path.cwd() / "research" / "data"))
    from importlib import import_module
    pf = import_module("preflight")
    rc = pf.main()
    if rc != 0:
        print("PREFLIGHT FAILED; aborting real-data run.")
        sys.exit(1)

    print("\n=== 3. Leakage review per asset (lookback=5, zero cost) ===")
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

    print("\n=== 4. Predeclared cost grid ===")
    for name, kw in COST_GRID:
        print(f"  {name}: {kw}")
    print(f"  reference={REFERENCE_COST} realistic={REALISTIC_COST} "
          f"lookbacks={list(LOOKBACKS)}")

    all_tickers = {}
    for entry in manifest["entries"]:
        ticker = entry["ticker"]
        all_tickers[ticker] = bt.load_ticker(ticker)[0]
    ticker_order = list(all_tickers.keys())

    # Results indexed [cost_name][lookback][ticker].
    cost_results = {
        name: {lb: {t: segment_result(t, all_tickers[t], lb, kw) for t in ticker_order}
               for lb in LOOKBACKS}
        for name, kw in COST_GRID
    }

    print("\n=== 5. Cost sensitivity across collected universe ===")
    print("  Per (cost, lookback): universe EDGE counts (assets with a positive "
          "REGIME_STABLE edge)\n")

    # Per (cost, lookback) universe edge counts + per-asset medians.
    summary_counts = {}
    for name in COST_NAMES:
        summary_counts[name] = {}
        for lb in LOOKBACKS:
            edges = [t for t in ticker_order
                     if cell_edge(cost_results[name][lb][t]) == "EDGE"]
            losses = [t for t in ticker_order
                      if cell_edge(cost_results[name][lb][t]) == "LOSS"]
            summary_counts[name][str(lb)] = dict(
                n_edge=len(edges), edge_tickers=edges, n_loss=len(losses))
            print(f"  {name:10s} lookback {lb:2d}: EDGE={len(edges)}/10 "
                  f"{edges} | LOSS={len(losses)}")

    # Per-asset cost-robustness verdicts (at each lookback) + the overall
    # per-asset classification across lookbacks.
    per_asset = {}
    overall_counts = {"COST_ROBUST": 0, "COST_FRAGILE": 0, "NO_EDGE": 0}
    for ticker in ticker_order:
        prof = {}
        # Compute per-lookback cost-robustness for this ticker.
        lookback_cost = {}
        for lb in LOOKBACKS:
            ref = cell_edge(cost_results[REFERENCE_COST][lb][ticker])
            real = cell_edge(cost_results[REALISTIC_COST][lb][ticker])
            if real == "EDGE":
                v = "COST_ROBUST"
            elif ref == "EDGE" and real != "EDGE":
                v = "COST_FRAGILE"
            else:
                v = "NO_EDGE"
            lookback_cost[str(lb)] = v
        # Overall per-asset: COST_ROBUST if robust at >= 2 lookbacks;
        # COST_FRAGILE if fragile at >= 1 lookback (and not robust);
        # NO_EDGE otherwise.
        n_robust = sum(1 for lb in LOOKBACKS if lookback_cost[str(lb)] == "COST_ROBUST")
        n_fragile = sum(1 for lb in LOOKBACKS if lookback_cost[str(lb)] == "COST_FRAGILE")
        if n_robust >= 2:
            overall = "COST_ROBUST"
        elif n_fragile >= 1:
            overall = "COST_FRAGILE"
        else:
            overall = "NO_EDGE"
        overall_counts[overall] += 1
        prof["lookback_cost_verdicts"] = lookback_cost
        prof["overall_cost_verdict"] = overall
        # Store per-cost medians/nulls/verdicts for the artifact.
        prof["cost_medians"] = {
            name: {str(lb): cost_results[name][lb][ticker]["medians"] for lb in LOOKBACKS}
            for name in COST_NAMES}
        prof["cost_null_medians"] = {
            name: {str(lb): cost_results[name][lb][ticker]["null_medians"] for lb in LOOKBACKS}
            for name in COST_NAMES}
        prof["cost_verdicts"] = {
            name: {str(lb): cost_results[name][lb][ticker]["verdict"] for lb in LOOKBACKS}
            for name in COST_NAMES}
        prof["cost_segments"] = {
            name: {str(lb): cost_results[name][lb][ticker]["segments"] for lb in LOOKBACKS}
            for name in COST_NAMES}
        prof["n_folds"] = {name: {str(lb): cost_results[name][lb][ticker]["n_folds"]
                                  for lb in LOOKBACKS} for name in COST_NAMES}
        per_asset[ticker] = prof

    print("\n  Per-asset cost-robustness (REALISTIC vs ZERO reference):")
    for ticker in ticker_order:
        p = per_asset[ticker]
        med_real = ", ".join(
            "{}:{}".format(lb, p["cost_medians"][REALISTIC_COST][str(lb)])
            for lb in LOOKBACKS)
        print("    {:6s} overall={:<12s} per_lookback={} | REALISTIC medians3510={}".format(
            ticker, p["overall_cost_verdict"], p["lookback_cost_verdicts"], med_real))
    print(f"\n  Overall cost-robustness counts: {overall_counts}")

    # Determinism: rerun the target subset at the REALISTIC cost and assert
    # identical output.
    res2 = {lb: {t: segment_result(t, tickers[t], lb,
                                   dict(commission_per_trade=2.0, commission_per_share=0.003,
                                        slippage_cents=2.0, slippage_proportional=0.0005))
                 for t in target}
            for lb in LOOKBACKS}
    out1 = json.dumps({lb: {t: cost_results[REALISTIC_COST][lb][t] for t in target}
                       for lb in LOOKBACKS}, sort_keys=True)
    out2 = json.dumps(res2, sort_keys=True)
    print("\ndeterminism (REALISTIC, AMZN/JPM): r1 == r2: {}".format(out1 == out2))
    assert out1 == out2, "non-deterministic output"

    artifact = dict(
        dataset_id=DATASET_ID,
        seed=SEED,
        lookbacks=list(LOOKBACKS),
        cost_grid=[[name, kw] for name, kw in COST_GRID],
        cost_names=COST_NAMES,
        reference_cost=REFERENCE_COST,
        realistic_cost=REALISTIC_COST,
        train=TRAIN, test=TEST, warmup=WARM, overlap=OVERLAP,
        window=WINDOW, n_blocks=N_BLOCKS, min_segment_bars=MIN_SEGMENT_BARS,
        a_priori_prediction=(
            "A genuine short-horizon autocorrelation edge survives the "
            "canonical REALISTIC cost with a REGIME_STABLE positive edge in a "
            "majority of momentum assets and degrades monotonically as costs "
            "rise; COST_ROBUST requires a positive REGIME_STABLE edge at "
            "REALISTIC for >= 2 lookbacks in assets positive at ZERO cost."),
        summary_counts=summary_counts,
        overall_counts=overall_counts,
        ticker_order=ticker_order,
        per_asset=per_asset,
    )
    with open(ARTIFACT_PATH, "w") as f:
        json.dump(artifact, f, indent=2, sort_keys=True)
    print("\nartifact written to: {}".format(ARTIFACT_PATH))
    print("NOTE: research/simulation only. No live trading or production "
          "execution. Momentum cost-sensitivity across the collected universe: "
          "exploratory simulation.")
    return 0


if __name__ == "__main__":
    sys.exit(main())