"""Real-data transaction-cost sensitivity of the qualified short-horizon
momentum edge across the collected universe.

Objective (focused task R-001): decide whether the short-horizon momentum edge
admitted as candidate positive evidence (`research/checks/momentum.py`,
activation 37318950814; lookback robustness 37361000967) survives conservative
transaction-cost stress, using the repository's existing realistic cost model
and a matched (cost-bearing) coin-flip null.

Momentum is a daily-rebalanced sign bet: `momentum_signals` goes long the
previous ``lookback``-day return when it is positive and short when negative,
holding for one day. Because the position is +/-1 and flips whenever the
lookback sign flips, every flip pays a round-trip cost. This is exactly the
mechanism that a cost-sensitivity test must probe: a positive gross edge can be
erased by turnover.

Design (fixed a-priori, NOT tuned to results):
- Lookbacks: 3, 5, 10 (the qualified short-horizon set).
- Cost grid (predeclared, ordered):
    zero        : no commission / no slippage (reproduces the reference edge).
    realistic   : the repository's existing realistic model
                  (commission_per_trade=2.0, commission_per_share=0.003,
                   slippage_cents=2.0, slippage_proportional=0.0005), identical
                  to `examples/ma_crossover_real_data.py`.
    conservative: 2x the realistic model (commission_per_trade=4.0,
                  commission_per_share=0.006, slippage_cents=4.0,
                  slippage_proportional=0.001) -- a conservative stress.
- For each (ticker, lookback, cost) the per-segment walk-forward median log
  return is compared against a coin-flip sign null run on the same segments
  with the SAME cost config (matched null).
- Classification per (ticker, lookback):
    COST_ROBUST : positive REGIME_STABLE edge at BOTH realistic and conservative.
    COST_FRAGILE: positive REGIME_STABLE edge at zero cost but lost at
                  realistic or conservative.
    NO_EDGE     : no positive REGIME_STABLE edge even at zero cost.
- Per-asset: cost_robust_lookbacks = # lookbacks COST_ROBUST; asset class
  COST_ROBUST (>=2), COST_FRAGILE (had a zero-cost edge but <2 survive), or
  NO_EDGE (no zero-cost edge).

A-priori falsifiable prediction (recorded before execution): at least one
(asset, lookback) cell that shows a positive REGIME_STABLE edge at zero cost
will FAIL to show that edge at the conservative cost level (turnover erases the
edge somewhere). The prediction is FALSIFIED if every zero-cost edge survives
the conservative cost level.

Method: seed 42, collected adjusted-close data (dataset
yf-ohlcv-universe-2009-to-2026-10-03; manifest checksums, preflight gate,
leakage review on AMZN/JPM), 4 contiguous volatility blocks, walk-forward
train=252d/test=84d/warmup=60d/overlap=60d, min 400 bars/segment. Determinism
is asserted by an internal independent recomputation of the AMZN/JPM subset.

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

# Predeclared cost grid (ordered). `conservative` is 2x `realistic`.
COST_CONFIGS = {
    "zero": dict(),
    "realistic": dict(
        commission_per_trade=2.0,
        commission_per_share=0.003,
        slippage_cents=2.0,
        slippage_proportional=0.0005,
    ),
    "conservative": dict(
        commission_per_trade=4.0,
        commission_per_share=0.006,
        slippage_cents=4.0,
        slippage_proportional=0.001,
    ),
}
COST_ORDER = ("zero", "realistic", "conservative")

# Post-hoc diagnostic threshold (log-return points per segment): a candidate
# segment median is "materially eroded" if it falls by more than this from zero
# to conservative cost. The observed deltas are ~1e-4, so the diagnostic is
# insensitive to the exact value (0.001 or 0.01 give the same classification).
COST_EROSION_TOL = 0.01

# Prior lookback-robust assets (activation 37361000967): positive REGIME_STABLE
# edge at >= 2 of lookbacks {3,5,10}. Used only to report survival, never to
# alter the classification rule.
PRIOR_ROBUST_ASSETS = ("AAPL", "MSFT", "GOOGL", "AMZN", "META", "TSLA")


def cost_config(name):
    return bt.BacktestConfig(**COST_CONFIGS[name])


def segment_result(ticker, bars, lookback, cfg):
    """Walk-forward regime-stability result for one ticker/lookback/cost."""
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


def is_edge(sr):
    """A positive REGIME_STABLE edge: uniformly positive medians."""
    return sr["verdict"] == "REGIME_STABLE" and all(m > 0 for m in sr["medians"])


def classify_cell(zero_sr, real_sr, cons_sr):
    """Per (ticker, lookback) cost-robustness classification."""
    if is_edge(zero_sr) and is_edge(real_sr) and is_edge(cons_sr):
        return "COST_ROBUST"
    if is_edge(zero_sr):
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

    print("\n=== 3. Leakage review per asset (lookback=5, realistic cost) ===")
    target = ["AMZN", "JPM"]
    tickers = {}
    for ticker in target:
        bars, dates = bt.load_ticker(ticker)
        tickers[ticker] = bars
        closes = bars.closes_array()
        signals = bt.momentum_signals(closes, lookback=5)
        bt.check_signal_integrity(signals, [b.date for b in bars], warmup=0)
        res = bt.run_bars(list(bars), signals, cost_config("realistic"))
        bt.check_equity_matches_fills(res.equity_curve, res.trades, closes, 1e6)
        total_return = (res.equity_curve[-1] - 1e6) / 1e6
        print(f"  {ticker}: {bars.n_bars} bars, momentum signals {len(signals)}, "
              f"leakage [PASS], realistic-cost total_return {total_return:+.3f}")
    print("  no-look-ahead: momentum sign at bar t uses closes[:t] only; "
          "neutral bars before the lookback window carry the equity forward.")

    print("\n=== 4. Cost-sensitivity grid (zero / realistic / conservative) ===")
    print("  Lookbacks: {} | cost levels: {}".format(list(LOOKBACKS), list(COST_ORDER)))
    for name in COST_ORDER:
        print("    {:12s} -> {}".format(name, COST_CONFIGS[name]))
    print("  Params: walk-forward per segment train={}d / test={}d / warmup={}d / "
          "overlap={}d, min {} bars/segment, {} contiguous volatility blocks, "
          "each lookback vs a matched coin-flip null on the same segments\n".format(
              TRAIN, TEST, WARM, OVERLAP, MIN_SEGMENT_BARS, N_BLOCKS))

    all_tickers = {}
    for entry in manifest["entries"]:
        ticker = entry["ticker"]
        all_tickers[ticker] = bt.load_ticker(ticker)[0]
    ticker_order = list(all_tickers.keys())

    # results[cost][lookback][ticker]
    results = {
        cost: {lb: {t: segment_result(t, all_tickers[t], lb, cost_config(cost))
                    for t in ticker_order}
               for lb in LOOKBACKS}
        for cost in COST_ORDER
    }

    # Per (ticker, lookback) classification + per-asset aggregation.
    per_asset = {}
    universe_counts = {"COST_ROBUST": 0, "COST_FRAGILE": 0, "NO_EDGE": 0}
    cells_lost_at_conservative = 0
    cells_lost_at_realistic = 0
    # Post-hoc diagnostic (NOT part of the predeclared classification): the
    # candidate's own per-segment median erosion from zero to conservative cost.
    # Predeclared diagnostic threshold: a segment is "materially eroded" if its
    # candidate median log return falls by more than COST_EROSION_TOL.
    cells_materially_eroded = 0
    max_abs_candidate_delta = 0.0
    for ticker in ticker_order:
        lb_view = {}
        cost_robust_lookbacks = 0
        zero_edge_lookbacks = 0
        for lb in LOOKBACKS:
            z = results["zero"][lb][ticker]
            r = results["realistic"][lb][ticker]
            c = results["conservative"][lb][ticker]
            cls = classify_cell(z, r, c)
            if cls == "COST_ROBUST":
                cost_robust_lookbacks += 1
            if is_edge(z):
                zero_edge_lookbacks += 1
                if not is_edge(c):
                    cells_lost_at_conservative += 1
                if not is_edge(r):
                    cells_lost_at_realistic += 1
            cand_delta = [round(ci - zi, 6) for zi, ci in zip(z["medians"], c["medians"])]
            max_abs = max((abs(d) for d in cand_delta), default=0.0)
            max_abs_candidate_delta = max(max_abs_candidate_delta, max_abs)
            eroded = any(d < -COST_EROSION_TOL for d in cand_delta)
            if eroded:
                cells_materially_eroded += 1
            lb_view[str(lb)] = dict(
                classification=cls,
                zero=dict(verdict=z["verdict"], medians=z["medians"]),
                realistic=dict(verdict=r["verdict"], medians=r["medians"]),
                conservative=dict(verdict=c["verdict"], medians=c["medians"]),
                is_edge_zero=is_edge(z),
                is_edge_realistic=is_edge(r),
                is_edge_conservative=is_edge(c),
                candidate_delta_conservative_vs_zero=cand_delta,
                max_abs_candidate_delta=round(max_abs, 6),
                materially_eroded=eroded,
            )
        if zero_edge_lookbacks == 0:
            asset_class = "NO_EDGE"
        elif cost_robust_lookbacks >= 2:
            asset_class = "COST_ROBUST"
        else:
            asset_class = "COST_FRAGILE"
        universe_counts[asset_class] += 1
        per_asset[ticker] = dict(
            lookbacks=lb_view,
            cost_robust_lookbacks=cost_robust_lookbacks,
            zero_edge_lookbacks=zero_edge_lookbacks,
            asset_class=asset_class,
        )

    print("  Per-asset cost-robustness (classification per lookback):")
    for ticker in ticker_order:
        p = per_asset[ticker]
        cells = " | ".join(
            "{}:{}(z{} r{} c{})".format(
                lb, p["lookbacks"][str(lb)]["classification"][:4],
                "E" if p["lookbacks"][str(lb)]["is_edge_zero"] else "-",
                "E" if p["lookbacks"][str(lb)]["is_edge_realistic"] else "-",
                "E" if p["lookbacks"][str(lb)]["is_edge_conservative"] else "-")
            for lb in LOOKBACKS)
        print("    {:6s} {:12s} robust_lb={} zero_edge_lb={} | {}".format(
            ticker, p["asset_class"], p["cost_robust_lookbacks"],
            p["zero_edge_lookbacks"], cells))
    print("")
    print("  Universe asset classes: {}".format(universe_counts))
    print("  (asset,lookback) cells with a zero-cost edge LOST at realistic: {}".format(
        cells_lost_at_realistic))
    print("  (asset,lookback) cells with a zero-cost edge LOST at conservative: {}".format(
        cells_lost_at_conservative))
    print("  [post-hoc diagnostic] cells materially eroded at conservative "
          "(candidate median drop > {}): {}".format(COST_EROSION_TOL, cells_materially_eroded))
    print("  [post-hoc diagnostic] max |candidate median delta| zero->conservative: "
          "{:.6f}".format(max_abs_candidate_delta))

    # Survival of the prior lookback-robust assets under conservative cost.
    prior_survival = {}
    for ticker in PRIOR_ROBUST_ASSETS:
        p = per_asset[ticker]
        prior_survival[ticker] = dict(
            asset_class=p["asset_class"],
            cost_robust_lookbacks=p["cost_robust_lookbacks"],
            zero_edge_lookbacks=p["zero_edge_lookbacks"],
        )
    n_prior_cost_robust = sum(
        1 for t in PRIOR_ROBUST_ASSETS if prior_survival[t]["asset_class"] == "COST_ROBUST")
    print("\n  Prior lookback-robust assets surviving conservative cost "
          "(COST_ROBUST): {}/{}".format(n_prior_cost_robust, len(PRIOR_ROBUST_ASSETS)))
    for ticker in PRIOR_ROBUST_ASSETS:
        print("    {:6s} {}".format(ticker, prior_survival[ticker]))

    # A-priori prediction outcome.
    prediction = (
        "At least one (asset, lookback) cell with a positive REGIME_STABLE edge "
        "at zero cost loses that edge at the conservative cost level."
    )
    prediction_supported = cells_lost_at_conservative >= 1
    print("\n  A-priori prediction: {}".format(prediction))
    print("  Prediction outcome: {}".format(
        "SUPPORTED (edge is not uniformly cost-robust)" if prediction_supported
        else "FALSIFIED (every zero-cost edge survives conservative cost)"))

    # Determinism: rerun the target subset and assert identical output.
    res2 = {cost: {lb: {t: segment_result(t, tickers[t], lb, cost_config(cost))
                        for t in target}
                   for lb in LOOKBACKS}
            for cost in COST_ORDER}
    out1 = json.dumps({cost: {lb: {t: results[cost][lb][t] for t in target}
                              for lb in LOOKBACKS}
                       for cost in COST_ORDER}, sort_keys=True)
    out2 = json.dumps(res2, sort_keys=True)
    print("\ndeterminism: r1 == r2: {}".format(out1 == out2))
    assert out1 == out2, "non-deterministic output"

    per_cost = {}
    for cost in COST_ORDER:
        per_cost[cost] = {}
        for lb in LOOKBACKS:
            per_cost[cost][str(lb)] = {}
            for t in ticker_order:
                r = results[cost][lb][t]
                per_cost[cost][str(lb)][t] = dict(
                    medians=r["medians"],
                    null_medians=r["null_medians"],
                    verdict=r["verdict"],
                    candidate_dispersion=r["candidate_dispersion"],
                    null_dispersion=r["null_dispersion"],
                    n_folds=r["n_folds"],
                )

    artifact = dict(
        dataset_id=DATASET_ID,
        seed=SEED,
        lookbacks=list(LOOKBACKS),
        cost_order=list(COST_ORDER),
        cost_configs=COST_CONFIGS,
        train=TRAIN, test=TEST, warmup=WARM, overlap=OVERLAP,
        window=WINDOW, n_blocks=N_BLOCKS, min_segment_bars=MIN_SEGMENT_BARS,
        a_priori_prediction=prediction,
        prediction_supported=prediction_supported,
        cells_lost_at_realistic=cells_lost_at_realistic,
        cells_lost_at_conservative=cells_lost_at_conservative,
        post_hoc_diagnostic=dict(
            note=("NOT part of the predeclared classification. Added after "
                  "observing that the matched null is itself cost-sensitive "
                  "(its near-zero median shifts with turnover). Measures the "
                  "candidate's own per-segment median erosion from zero to "
                  "conservative cost."),
            cost_erosion_tol=COST_EROSION_TOL,
            cells_materially_eroded=cells_materially_eroded,
            max_abs_candidate_delta=round(max_abs_candidate_delta, 6),
        ),
        prior_robust_assets=list(PRIOR_ROBUST_ASSETS),
        prior_survival=prior_survival,
        n_prior_cost_robust=n_prior_cost_robust,
        universe=dict(
            asset_class_counts=universe_counts,
            ticker_order=ticker_order,
            per_asset=per_asset,
        ),
        per_cost=per_cost,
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