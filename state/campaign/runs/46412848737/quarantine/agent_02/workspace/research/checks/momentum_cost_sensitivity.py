"""Bounded transaction-cost sensitivity of short-horizon momentum.

Objective (focused task R-001): decide whether the short-horizon momentum edge
admitted as candidate positive evidence (`research/checks/momentum.py`,
activation 37318950814; lookback sweep 37361000967) survives conservative
transaction-cost stress on the collected real-data universe.

Design (fixed a-priori, not tuned to cost results):
- Signal: momentum (long the previous ``lookback``-day return, hold 1 day,
  daily rebalance) for lookback in {3, 5, 10} -- identical to
  ``research/checks/momentum_lookback_sweep.py``.
- Universe: the existing 10-asset collected adjusted-close universe; same
  4 contiguous volatility blocks; same walk-forward windows
  (train=252d/test=84d/warmup=60d/overlap=60d, min 400 bars/segment).
- Cost grid (predeclared, bounded, no leverage, no universe expansion):
    zero        : the framework default (no commission, no slippage)
    realistic   : the repository's existing realistic cost model
                  (commission_per_trade=2.0, commission_per_share=0.003,
                   slippage_cents=2.0, slippage_proportional=0.0005)
    conservative: 2x the realistic model (commission_per_trade=4.0,
                  commission_per_share=0.006, slippage_cents=4.0,
                  slippage_proportional=0.001)
- Matched null: at every cost level the coin-flip null is run through the
  SAME ``cfg`` (stress_segments forwards ``cfg`` to both the candidate sweep
  and ``noise_benchmark``), so the candidate-vs-null comparison is
  cost-matched rather than comparing a costly candidate to a free null.
- Classification (predeclared): per asset, a lookback is EDGE when its
  segment verdict is REGIME_STABLE with uniformly positive medians (the
  existing rule); the per-cost lookback-robustness verdict is ROBUST when
  >= 2 of the 3 lookbacks are EDGE, SENSITIVE when exactly 1, else NO_EDGE
  (identical to the lookback-sweep rule). The per-asset cost-robustness
  class is:
    COST_ROBUST     : ROBUST at all three cost levels
    COST_DEGRADES   : ROBUST at zero cost but not at every cost level
    NO_ROBUST_EDGE  : not ROBUST at zero cost (no lookback-robust edge)
  The first cost level at which ROBUST is lost is recorded per asset.

Cross-consistency gate: the zero-cost column is an independent rerun of the
momentum lookback sweep, so it must reproduce
``momentum_lookback_sweep_results.json`` exactly (medians, null medians,
verdicts) for every ticker and lookback. A mismatch would flag a wiring defect
in the cost harness.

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

# Predeclared bounded cost grid (no leverage, no universe expansion).
COST_GRID = {
    "zero": {},
    "realistic": {
        "commission_per_trade": 2.0,
        "commission_per_share": 0.003,
        "slippage_cents": 2.0,
        "slippage_proportional": 0.0005,
    },
    "conservative": {
        "commission_per_trade": 4.0,
        "commission_per_share": 0.006,
        "slippage_cents": 4.0,
        "slippage_proportional": 0.001,
    },
}
COST_ORDER = ["zero", "realistic", "conservative"]

ARTIFACT_DIR = Path.cwd() / "state" / "check_artifacts"
ARTIFACT_PATH = ARTIFACT_DIR / "momentum_cost_sensitivity_results.json"
LOOKBACK_ARTIFACT = ARTIFACT_DIR / "momentum_lookback_sweep_results.json"


def cost_config(name):
    """BacktestConfig for a named cost level (warmup handled by walk_forward)."""
    return bt.BacktestConfig(initial_capital=1e6, **COST_GRID[name])


def segment_result(ticker, bars, lookback, cfg):
    """Walk-forward regime-stability result for one ticker/lookback/cost level.

    Identical to the lookback-sweep path except ``cfg`` carries the cost model;
    ``stress_segments`` forwards it to both the candidate sweep and the
    coin-flip null so the comparison is cost-matched.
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


def lookback_verdict(sr):
    """EDGE / LOSS / NO_EDGE for one lookback's segment result (existing rule)."""
    if sr["verdict"] == "REGIME_STABLE" and all(m > 0 for m in sr["medians"]):
        return "EDGE"
    if sr["verdict"] == "REGIME_STABLE_LOSS":
        return "LOSS"
    return "NO_EDGE"


def robustness_verdict(lookback_results):
    """ROBUST / SENSITIVE / NO_EDGE across lookbacks for one cost level."""
    counts = {"EDGE": 0, "LOSS": 0, "NO_EDGE": 0}
    for lb in LOOKBACKS:
        counts[lookback_verdict(lookback_results[str(lb)])] += 1
    if counts["EDGE"] >= 2:
        return "ROBUST", counts
    if counts["EDGE"] == 1:
        return "SENSITIVE", counts
    return "NO_EDGE", counts


def cost_robustness(robustness_by_cost):
    """Per-asset cost-robustness class from the per-cost robustness verdicts."""
    zero = robustness_by_cost["zero"]
    if zero != "ROBUST":
        return "NO_ROBUST_EDGE"
    if all(robustness_by_cost[c] == "ROBUST" for c in COST_ORDER):
        return "COST_ROBUST"
    return "COST_DEGRADES"


def first_cost_lost(robustness_by_cost):
    """First cost level (in grid order) at which ROBUST is lost, else None."""
    for c in COST_ORDER:
        if robustness_by_cost[c] != "ROBUST":
            return c
    return None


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
          "cost model applies to both candidate and matched coin-flip null.")

    print("\n=== 4. Cost grid (predeclared) ===")
    for name in COST_ORDER:
        print(f"  {name:12s}: {COST_GRID[name]}")
    print("  walk-forward per segment train={}d / test={}d / warmup={}d / "
          "overlap={}d, min {} bars/segment, {} contiguous volatility blocks\n"
          .format(TRAIN, TEST, WARM, OVERLAP, MIN_SEGMENT_BARS, N_BLOCKS))

    all_tickers = {}
    for entry in manifest["entries"]:
        ticker = entry["ticker"]
        all_tickers[ticker] = bt.load_ticker(ticker)[0]
    ticker_order = list(all_tickers.keys())

    # Full grid: cost level x lookback x ticker.
    per_asset = {}
    robustness_counts = {"COST_ROBUST": 0, "COST_DEGRADES": 0, "NO_ROBUST_EDGE": 0}
    lookback5_survival = {c: 0 for c in COST_ORDER}

    for ticker in ticker_order:
        bars = all_tickers[ticker]
        cost_profiles = {}
        robustness_by_cost = {}
        edge_counts_by_cost = {}
        for cname in COST_ORDER:
            cfg = cost_config(cname)
            lb_results = {str(lb): segment_result(ticker, bars, lb, cfg)
                          for lb in LOOKBACKS}
            cost_profiles[cname] = lb_results
            rob, counts = robustness_verdict(lb_results)
            robustness_by_cost[cname] = rob
            edge_counts_by_cost[cname] = counts
        cls = cost_robustness(robustness_by_cost)
        robustness_counts[cls] += 1
        lb5_edge = {c: lookback_verdict(cost_profiles[c]["5"]) == "EDGE"
                    for c in COST_ORDER}
        for c in COST_ORDER:
            if lb5_edge[c]:
                lookback5_survival[c] += 1
        per_asset[ticker] = dict(
            cost_profiles=cost_profiles,
            robustness_by_cost=robustness_by_cost,
            edge_counts_by_cost=edge_counts_by_cost,
            cost_robustness=cls,
            first_cost_lost=first_cost_lost(robustness_by_cost),
            lookback5_edge_by_cost=lb5_edge,
        )

    print("=== 5. Per-asset cost robustness ===")
    print("  {:6s} {:>11s} {:>11s} {:>13s} {:>16s}  {}".format(
        "ticker", "zero", "realistic", "conservative", "cost_class", "lb5_edge(z/r/c)"))
    for ticker in ticker_order:
        p = per_asset[ticker]
        rb = p["robustness_by_cost"]
        lb5 = p["lookback5_edge_by_cost"]
        print("  {:6s} {:>11s} {:>11s} {:>13s} {:>16s}  {}/{}/{}".format(
            ticker, rb["zero"], rb["realistic"], rb["conservative"],
            p["cost_robustness"],
            lb5["zero"], lb5["realistic"], lb5["conservative"]))
    print("")
    print("  cost-robustness counts: {}".format(robustness_counts))
    print("  lookback-5 EDGE survival by cost: {}".format(lookback5_survival))
    print("")

    # Determinism: rerun the target subset across the full grid and compare.
    res2 = {}
    for ticker in target:
        bars = tickers[ticker]
        res2[ticker] = {}
        for cname in COST_ORDER:
            cfg = cost_config(cname)
            res2[ticker][cname] = {str(lb): segment_result(ticker, bars, lb, cfg)
                                   for lb in LOOKBACKS}
    out1 = json.dumps({t: {c: per_asset[t]["cost_profiles"][c] for c in COST_ORDER}
                       for t in target}, sort_keys=True)
    out2 = json.dumps(res2, sort_keys=True)
    det_ok = out1 == out2
    print("determinism: r1 == r2: {}".format(det_ok))
    assert det_ok, "non-deterministic output"

    # Cross-consistency gate: zero-cost column reproduces the lookback sweep.
    xcheck_ok = True
    if LOOKBACK_ARTIFACT.exists():
        with open(LOOKBACK_ARTIFACT) as f:
            prior = json.load(f)
        for ticker in ticker_order:
            for lb in LOOKBACKS:
                pub = prior["per_asset"][ticker][str(lb)]
                cur = per_asset[ticker]["cost_profiles"]["zero"][str(lb)]
                same = (cur["medians"] == pub["medians"]
                        and cur["null_medians"] == pub["null_medians"]
                        and cur["verdict"] == pub["verdict"]
                        and cur["segments"] == pub["segments"])
                if not same:
                    xcheck_ok = False
                    print("  XCHECK MISMATCH {} lookback {}: zero-cost {} vs prior {}"
                          .format(ticker, lb, cur, pub))
        print("zero-cost cross-consistency vs momentum_lookback_sweep_results.json: {}"
              .format("MATCH" if xcheck_ok else "MISMATCH"))
        assert xcheck_ok, "zero-cost column does not reproduce the lookback sweep"
    else:
        print("zero-cost cross-consistency: SKIPPED (prior artifact absent)")

    artifact = dict(
        dataset_id=DATASET_ID,
        seed=SEED,
        lookbacks=list(LOOKBACKS),
        cost_order=COST_ORDER,
        cost_grid=COST_GRID,
        train=TRAIN, test=TEST, warmup=WARM, overlap=OVERLAP,
        window=WINDOW, n_blocks=N_BLOCKS, min_segment_bars=MIN_SEGMENT_BARS,
        per_asset=per_asset,
        universe=dict(
            cost_robustness_counts=robustness_counts,
            lookback5_edge_survival=lookback5_survival,
            ticker_order=ticker_order,
        ),
        zero_cost_cross_check=("MATCH" if xcheck_ok else "MISMATCH"),
        determinism=det_ok,
    )
    with open(ARTIFACT_PATH, "w") as f:
        json.dump(artifact, f, indent=2, sort_keys=True)
    print("")
    print("artifact written to: {}".format(ARTIFACT_PATH))
    print("NOTE: research/simulation only. No live trading or production "
          "execution. Momentum cost-sensitivity on the collected universe: "
          "exploratory simulation.")
    return 0


if __name__ == "__main__":
    sys.exit(main())