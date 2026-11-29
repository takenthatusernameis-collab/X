"""Bounded transaction-cost sensitivity check for short-horizon momentum.

Objective (focused task R-001): the momentum class was admitted as candidate
positive evidence (lookback 5, activation 37318950814) and shown lookback-robust
across 3/5/10 (activation 37361000967) and horizon-stable in magnitude
(activation 37394344201). The remaining decision-relevant qualification is
execution-cost robustness: the momentum bet is a mechanical, daily-rebalanced,
high-turnover rule, so a positive gross edge can be erased by realistic
commissions and slippage. This check asks whether the short-horizon momentum
edge survives conservative transaction-cost stress on the collected real-data
universe, judged against a matched (cost-matched) coin-flip null.

Design (fixed a-priori, NOT tuned to any cost result):
- Universe: the existing 10-asset collected adjusted-close universe
  (dataset yf-ohlcv-universe-2009-to-2026-10-03); no universe expansion.
- Signal: the existing ``momentum_signals`` (long the previous N-day return,
  hold 1 day, daily rebalance); lookbacks {3, 5, 10}; no rule tuning.
- Costs: the repository's existing realistic cost model in ``BacktestConfig``
  (commission_per_trade + commission_per_share + fixed slippage_cents +
  proportional slippage), scaled by a predeclared multiplier grid
  {0x, 1x, 2x, 4x} around the canonical realistic cost vector used by
  ``examples/ma_crossover_real_data.py``. No leverage is introduced.
- Gate: the same regime-stability gate as the momentum checks
  (``stress_segments`` over the 4 contiguous volatility blocks, walk-forward
  train=252d/test=84d/warmup=60d/overlap=60d, min 400 bars/segment), run once
  per (lookback, cost) cell.
- Matched null: a coin-flip position signal run through the SAME cost config on
  the SAME segments (``noise_benchmark`` with ``cfg=cost_cfg``), so the null
  bears the same transaction costs as the candidate. This is the "matched null"
  the contract requires: a cost-matched null, not a zero-cost null.
- Determinism: an internal independent recomputation of the AMZN/JPM subset.

A-priori falsification prediction (recorded before execution): if the momentum
edge is a genuine gross anomaly but cost-fragile, the positive REGIME_STABLE
medians will shrink monotonically with the cost multiplier and cross zero
(becoming REGIME_STABLE_LOSS or CONSISTENT_WITH_NOISE) at 2x-4x; if the edge is
cost-robust, the positive REGIME_STABLE pattern persists (in fewer assets) at
2x and the candidate stays above the matched null. Either outcome closes the
cost-robustness cell with a decisive, independently verified verdict.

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
# Canonical realistic cost vector (matches examples/ma_crossover_real_data.py).
BASE_COST = dict(
    commission_per_trade=2.0,
    commission_per_share=0.003,
    slippage_cents=2.0,
    slippage_proportional=0.0005,
)
COST_MULTIPLIERS = (0.0, 1.0, 2.0, 4.0)
ARTIFACT_DIR = Path.cwd() / "state" / "check_artifacts"
ARTIFACT_PATH = ARTIFACT_DIR / "momentum_cost_sensitivity_results.json"


def cost_config(multiplier):
    """BacktestConfig with the realistic cost vector scaled by `multiplier`.

    multiplier 0.0 reproduces the zero-cost config used by the prior momentum
    checks (all cost fields zero). The warmup is set per walk-forward call, not
    here, so this returns the cost fields only.
    """
    m = float(multiplier)
    return bt.BacktestConfig(
        commission_per_trade=BASE_COST["commission_per_trade"] * m,
        commission_per_share=BASE_COST["commission_per_share"] * m,
        slippage_cents=BASE_COST["slippage_cents"] * m,
        slippage_proportional=BASE_COST["slippage_proportional"] * m,
    )


def segment_result(ticker, bars, lookback, multiplier):
    """Walk-forward regime-stability result for one ticker/lookback/cost cell.

    Uses ``stress_segments`` (the same gate as the momentum checks) with the
    cost-scaled ``BacktestConfig`` applied to BOTH the candidate sweep and the
    coin-flip null, so the null is cost-matched to the candidate.
    """
    closes = bars.closes_array() if isinstance(bars, bt.BarSequence) else np.array(
        [float(b.close) for b in bars], dtype=np.float64)
    labels = bt.volatility_blocks(closes, n_blocks=N_BLOCKS, window=WINDOW)
    seg_fn = bt.segment_fn_from_labels(labels)
    sig = bt.momentum_signals(closes, lookback=lookback)
    if len(sig) != len(closes):
        raise ValueError(f"{ticker}: signals {len(sig)} != bars {len(closes)}")
    cfg = cost_config(multiplier)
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
        cfg=cfg,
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


def cost_robustness_verdict(cost_results):
    """Per-asset cost-robustness verdict across the predeclared cost grid.

    COST_ROBUST : a positive REGIME_STABLE edge (all segment medians > 0) at
                  >= 2 cost multipliers including the 1x realistic level.
    COST_FRAGILE: a positive REGIME_STABLE edge at 0x-1x that does NOT persist
                  to >= 2 multipliers (edge erased by conservative costs).
    NO_EDGE     : no positive REGIME_STABLE edge at any cost level.
    """
    positive_levels = []
    for mult in COST_MULTIPLIERS:
        sr = cost_results[str(mult)]
        if sr["verdict"] == "REGIME_STABLE" and all(m > 0 for m in sr["medians"]):
            positive_levels.append(mult)
    if len(positive_levels) >= 2 and 1.0 in positive_levels:
        return "COST_ROBUST", positive_levels
    if positive_levels:
        return "COST_FRAGILE", positive_levels
    return "NO_EDGE", positive_levels


def main() -> int:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest()
    assert manifest["dataset_id"] == DATASET_ID, manifest["dataset_id"]

    print("=== 1. Manifest integrity ===")
    for entry in manifest["entries"]:
        actual = sha256_file(Path(entry["location"]))
        print(f"  {entry['ticker']}: {'OK' if actual == entry['checksum_sha256'] else 'MISMATCH'}")
    print(f"  dataset: {manifest['dataset_id']} | collection: "
          f"{manifest['collection_date']} | universe: {len(manifest['universe'])}")

    print("\n=== 2. Data preflight (research/data/preflight.py) ===")
    sys.path.insert(0, str(Path.cwd() / "research" / "data"))
    from importlib import import_module
    pf = import_module("preflight")
    rc = pf.main()
    if rc != 0:
        print("PREFLIGHT FAILED; aborting real-data run.")
        sys.exit(1)

    print("\n=== 3. Leakage review per asset (lookback=5 reference) ===")
    target = ["AMZN", "JPM"]
    tickers = {}
    for ticker in target:
        bars, dates = bt.load_ticker(ticker)
        tickers[ticker] = bars
        closes = bars.closes_array()
        for lb in LOOKBACKS:
            signals = bt.momentum_signals(closes, lookback=lb)
            bt.check_signal_integrity(signals, [b.date for b in bars], warmup=0)
        res = bt.run_bars(list(bars), bt.momentum_signals(closes, lookback=5),
                          bt.BacktestConfig(initial_capital=1e6))
        bt.check_equity_matches_fills(res.equity_curve, res.trades, closes, 1e6)
        total_return = (res.equity_curve[-1] - 1e6) / 1e6
        print(f"  {ticker}: {bars.n_bars} bars, momentum signals (3/5/10) "
              f"{len(signals)}, leakage [PASS], total_return {total_return:+.3f}")
    print("  no-look-ahead: momentum sign at bar t uses closes[:t] only; "
          "neutral bars before the lookback window carry the equity forward.")

    print("\n=== 4. Cost grid (predeclared) ===")
    print("  Base realistic cost vector: {}".format(BASE_COST))
    print("  Cost multipliers: {}".format(list(COST_MULTIPLIERS)))
    print("  Lookbacks: {}".format(list(LOOKBACKS)))
    print("  Walk-forward per segment: train={}d / test={}d / warmup={}d / "
          "overlap={}d, min {} bars/segment, {} contiguous volatility blocks; "
          "coin-flip null run under the SAME cost config (matched null)\n".format(
              TRAIN, TEST, WARM, OVERLAP, MIN_SEGMENT_BARS, N_BLOCKS))

    all_tickers = {}
    for entry in manifest["entries"]:
        ticker = entry["ticker"]
        all_tickers[ticker] = bt.load_ticker(ticker)[0]
    ticker_order = list(all_tickers.keys())

    # Results indexed [lookback][multiplier][ticker].
    grid = {lb: {mult: {t: segment_result(t, all_tickers[t], lb, mult)
                        for t in ticker_order}
               for mult in COST_MULTIPLIERS}
            for lb in LOOKBACKS}

    # Per-asset cost-robustness profile across the grid.
    per_asset = {}
    robustness_counts = {"COST_ROBUST": 0, "COST_FRAGILE": 0, "NO_EDGE": 0}
    for ticker in ticker_order:
        cost_results = {str(mult): grid[5][mult][ticker] for mult in COST_MULTIPLIERS}
        verdict, positive_levels = cost_robustness_verdict(cost_results)
        robustness_counts[verdict] += 1
        per_asset[ticker] = dict(
            cost_results=cost_results,
            cost_robustness_verdict=verdict,
            positive_cost_levels=positive_levels,
            lookback_medians={str(lb): {str(mult): grid[lb][mult][ticker]["medians"]
                                        for mult in COST_MULTIPLIERS}
                              for lb in LOOKBACKS},
        )

    print("  Per-asset cost-robustness (lookback=5 across the cost grid):")
    for ticker in ticker_order:
        p = per_asset[ticker]
        cells = "  ".join(
            "{:>4.1f}x:{:6.3f} {:<22s}".format(
                mult, p["cost_results"][str(mult)]["medians"][0],
                p["cost_results"][str(mult)]["verdict"])
            for mult in COST_MULTIPLIERS)
        print("    {:6s} {} -> {} (positive levels {})".format(
            ticker, cells, p["cost_robustness_verdict"],
            p["positive_cost_levels"]))
    print("")
    print("  Cost-robustness verdict counts (lookback=5): {}".format(robustness_counts))

    # Per-lookback summary at the realistic 1x level (the decision-relevant cell).
    lookback_1x_counts = {
        lb: {"REGIME_STABLE": 0, "CONSISTENT_WITH_NOISE": 0,
             "REGIME_DEPENDENT": 0, "REGIME_STABLE_LOSS": 0}
        for lb in LOOKBACKS}
    for lb in LOOKBACKS:
        for t in ticker_order:
            lookback_1x_counts[lb][grid[lb][1.0][t]["verdict"]] += 1
    print("\n  Regime-gate verdict counts at the realistic 1x cost level:")
    for lb in LOOKBACKS:
        print("    lookback {}: {}".format(lb, lookback_1x_counts[lb]))

    # Determinism: rerun the target subset (all lookbacks, 0x and 2x) and
    # assert identical output.
    res2 = {lb: {mult: {t: segment_result(t, tickers[t], lb, mult)
                        for t in target}
               for mult in (0.0, 2.0)}
            for lb in LOOKBACKS}
    out1 = json.dumps({lb: {mult: {t: grid[lb][mult][t] for t in target}
                            for mult in (0.0, 2.0)}
                       for lb in LOOKBACKS}, sort_keys=True)
    out2 = json.dumps(res2, sort_keys=True)
    print("\ndeterminism: r1 == r2: {}".format(out1 == out2))
    assert out1 == out2, "non-deterministic output"

    artifact = dict(
        dataset_id=DATASET_ID,
        seed=SEED,
        lookbacks=list(LOOKBACKS),
        cost_multipliers=list(COST_MULTIPLIERS),
        base_cost=BASE_COST,
        train=TRAIN, test=TEST, warmup=WARM, overlap=OVERLAP,
        window=WINDOW, n_blocks=N_BLOCKS, min_segment_bars=MIN_SEGMENT_BARS,
        per_asset=per_asset,
        universe=dict(
            ticker_order=ticker_order,
            robustness_counts=robustness_counts,
            lookback_1x_counts=lookback_1x_counts,
            per_asset=dict(
                (t, dict(
                    cost_robustness_verdict=per_asset[t]["cost_robustness_verdict"],
                    positive_cost_levels=per_asset[t]["positive_cost_levels"],
                    lookback_medians=per_asset[t]["lookback_medians"],
                ))
                for t in ticker_order
            ),
        ),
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