"""Bounded transaction-cost sensitivity of the short-horizon momentum edge.

Objective (focused task R-001): decide whether the short-horizon momentum edge
admitted as candidate positive evidence (`momentum_results.json`,
`momentum_lookback_sweep_results.json`) survives conservative transaction-cost
stress on the collected real-data universe.

Design (fixed a-priori, NOT tuned to results):

* Universe: the existing 10 collected tickers (dataset
  ``yf-ohlcv-universe-2009-to-2026-10-03``); no universe expansion.
* Signal: the existing ``momentum_signals`` (long the previous ``lookback``-day
  return, hold 1 day, daily rebalance); lookbacks {3, 5, 10}; no signal tuning.
* Cost grid (predeclared, bounded, 3 levels):
    - ``zero``        : BacktestConfig defaults (zero cost) -- reproduces the
                        admitted zero-cost evidence.
    - ``realistic``   : the repository's canonical realistic cost model
                        (commission_per_trade=2.0, commission_per_share=0.003,
                        slippage_cents=2.0, slippage_proportional=0.0005).
    - ``conservative``: 2x the realistic model (a genuine stress), no leverage.
* Each (cost, lookback, ticker) cell is evaluated with ``stress_segments`` over
  the same 4 contiguous volatility blocks used by the prior momentum tests, and
  the coin-flip null is drawn with the SAME cost config (matched null): both the
  candidate sweep and ``noise_benchmark`` receive the identical ``cfg``.
* Classification (predeclared):
    - ``framework_edge`` (primary, matches the prior lookback-robustness EDGE
      definition): verdict == REGIME_STABLE and all segment medians > 0.
    - ``gap_edge`` (secondary, cost-adjusted): candidate beats the matched null
      in EVERY segment and candidate dispersion <= 2x null dispersion.
    - Per asset, ``n_edge(cost)`` = number of lookbacks with a framework edge.
    - Cost-robustness verdict:
        COST_ROBUST  : n_edge(conservative) >= 2
        COST_FRAGILE : n_edge(conservative) <  2 and n_edge(realistic) >= 2
        NO_EDGE      : n_edge(realistic) <  2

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

# Predeclared bounded cost grid (ordered zero -> realistic -> conservative).
COST_LEVELS = [
    ("zero", dict()),
    ("realistic", dict(
        commission_per_trade=2.0,
        commission_per_share=0.003,
        slippage_cents=2.0,
        slippage_proportional=0.0005,
    )),
    ("conservative", dict(
        commission_per_trade=4.0,
        commission_per_share=0.006,
        slippage_cents=4.0,
        slippage_proportional=0.0010,
    )),
]
COST_NAMES = [name for name, _ in COST_LEVELS]

ARTIFACT_DIR = Path.cwd() / "state" / "check_artifacts"
ARTIFACT_PATH = ARTIFACT_DIR / "momentum_cost_sensitivity_results.json"


def make_cfg(cost_kwargs):
    """BacktestConfig for a cost level (initial_capital + warmup set per call)."""
    return bt.BacktestConfig(initial_capital=1e6, **cost_kwargs)


def segment_result(bars, lookback, cost_kwargs):
    """Walk-forward regime-stability result for one ticker/lookback/cost.

    Uses ``stress_segments`` with the given cost config; the matched coin-flip
    null is produced inside ``stress_segments`` via ``noise_benchmark`` with the
    SAME ``cfg`` (so the null trades under identical costs).
    """
    closes = bars.closes_array()
    labels = bt.volatility_blocks(closes, n_blocks=N_BLOCKS, window=WINDOW)
    seg_fn = bt.segment_fn_from_labels(labels)
    sig = bt.momentum_signals(closes, lookback=lookback)
    if len(sig) != len(closes):
        raise ValueError(
            f"signals {len(sig)} != bars {len(closes)} (lookback={lookback})")
    cfg = make_cfg(cost_kwargs)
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


def framework_edge(entry):
    """Primary edge definition (matches the prior lookback-robustness EDGE)."""
    if entry["verdict"] == "REGIME_STABLE" and all(m > 0 for m in entry["medians"]):
        return "EDGE"
    if entry["verdict"] == "REGIME_STABLE_LOSS":
        return "LOSS"
    return "NO_EDGE"


def gap_edge(entry):
    """Secondary cost-adjusted edge: candidate beats matched null in every
    segment and the candidate's cross-segment swing stays within 2x the null."""
    cand = entry["medians"]
    null = entry["null_medians"]
    if all(c > n for c, n in zip(cand, null)) and entry["candidate_dispersion"] <= 2.0 * entry["null_dispersion"]:
        return "GAP_EDGE"
    return "NO_GAP_EDGE"


def classify_cost_robustness(per_cost):
    """Per-asset cost-robustness verdict from the per-cost lookback entries."""
    n_edge = {}
    n_gap = {}
    for cost in COST_NAMES:
        n_edge[cost] = sum(1 for lb in LOOKBACKS
                           if framework_edge(per_cost[cost][str(lb)]) == "EDGE")
        n_gap[cost] = sum(1 for lb in LOOKBACKS
                          if gap_edge(per_cost[cost][str(lb)]) == "GAP_EDGE")
    if n_edge["conservative"] >= 2:
        verdict = "COST_ROBUST"
    elif n_edge["realistic"] >= 2:
        verdict = "COST_FRAGILE"
    else:
        verdict = "NO_EDGE"
    return verdict, n_edge, n_gap


def main() -> int:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest()
    assert manifest["dataset_id"] == DATASET_ID, manifest["dataset_id"]

    print("=== 1. Manifest integrity ===")
    for entry in manifest["entries"]:
        actual = sha256_file(Path(entry["location"]))
        print(f"  {entry['ticker']}: {'OK' if actual == entry['checksum_sha256'] else 'MISMATCH'}")
    print(f"  dataset: {manifest['dataset_id']} | collection: {manifest['collection_date']} | "
          f"universe: {len(manifest['universe'])}")

    print("\n=== 2. Data preflight (research/data/preflight.py) ===")
    sys.path.insert(0, str(Path.cwd() / "research" / "data"))
    from importlib import import_module
    pf = import_module("preflight")
    rc = pf.main()
    if rc != 0:
        print("PREFLIGHT FAILED; aborting real-data run.")
        sys.exit(1)

    print("\n=== 3. Leakage review (lookback=5, zero cost) ===")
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

    print("\n=== 4. Cost-sensitivity grid (cost x lookback x universe) ===")
    print("  cost levels: {}".format(
        ", ".join("{}={}".format(n, kw or "BacktestConfig()") for n, kw in COST_LEVELS)))
    print("  Params: walk-forward per segment train={}d / test={}d / warmup={}d / "
          "overlap={}d, min {} bars/segment, {} contiguous volatility blocks, "
          "matched coin-flip null under the SAME cost config\n".format(
              TRAIN, TEST, WARM, OVERLAP, MIN_SEGMENT_BARS, N_BLOCKS))

    all_tickers = {}
    for entry in manifest["entries"]:
        ticker = entry["ticker"]
        all_tickers[ticker] = bt.load_ticker(ticker)[0]
    ticker_order = list(all_tickers.keys())

    # Results indexed [cost][ticker][lookback].
    results = {cost: {t: {str(lb): segment_result(all_tickers[t], lb, kw)
                          for lb in LOOKBACKS}
                      for t in ticker_order}
               for cost, kw in COST_LEVELS}

    # Per-asset classification + aggregate counts.
    per_asset = {}
    verdict_counts = {"COST_ROBUST": 0, "COST_FRAGILE": 0, "NO_EDGE": 0}
    for ticker in ticker_order:
        per_cost = {cost: results[cost][ticker] for cost in COST_NAMES}
        verdict, n_edge, n_gap = classify_cost_robustness(per_cost)
        verdict_counts[verdict] += 1
        per_asset[ticker] = dict(
            cost_robustness_verdict=verdict,
            n_edge=n_edge,
            n_gap_edge=n_gap,
            per_cost=per_cost,
        )

    print("  Cost-robustness verdict counts across universe: {}".format(verdict_counts))
    print("  Per-asset detail (framework_edge count per cost; gap_edge count per cost):")
    for ticker in ticker_order:
        pa = per_asset[ticker]
        detail = "  ".join(
            "{}:E{}/G{}".format(cost, pa["n_edge"][cost], pa["n_gap_edge"][cost])
            for cost in COST_NAMES)
        print("    {:6s} {:<14s} {}".format(
            ticker, pa["cost_robustness_verdict"], detail))
    print("")

    # Determinism: rerun the AMZN/JPM subset across all costs/lookbacks.
    res2 = {cost: {t: {str(lb): segment_result(tickers[t], lb, kw)
                       for lb in LOOKBACKS}
                   for t in target}
            for cost, kw in COST_LEVELS}
    out1 = json.dumps({cost: {t: results[cost][t] for t in target}
                       for cost in COST_NAMES}, sort_keys=True)
    out2 = json.dumps(res2, sort_keys=True)
    det_ok = out1 == out2
    print("determinism: r1 == r2: {}".format(det_ok))
    assert det_ok, "non-deterministic output"

    artifact = dict(
        dataset_id=DATASET_ID,
        seed=SEED,
        lookbacks=list(LOOKBACKS),
        cost_levels=[name for name, _ in COST_LEVELS],
        cost_configs={name: kw for name, kw in COST_LEVELS},
        train=TRAIN, test=TEST, warmup=WARM, overlap=OVERLAP,
        window=WINDOW, n_blocks=N_BLOCKS, min_segment_bars=MIN_SEGMENT_BARS,
        universe=dict(
            ticker_order=ticker_order,
            verdict_counts=verdict_counts,
            per_asset=per_asset,
        ),
        per_cost=results,
    )
    with open(ARTIFACT_PATH, "w") as f:
        json.dump(artifact, f, indent=2, sort_keys=True)
    print("artifact written to: {}".format(ARTIFACT_PATH))
    print("NOTE: research/simulation only. No live trading or production "
          "execution. Momentum cost-sensitivity on the collected universe: "
          "exploratory simulation.")
    return 0


if __name__ == "__main__":
    sys.exit(main())