"""Bounded transaction-cost sensitivity of the qualified short-horizon momentum
signal on the collected universe (focused task R-001).

Background: the momentum class (long the previous N-day return, hold 1 day,
daily rebalance) was admitted as candidate positive evidence
(`research/checks/momentum.py`, activation 37318950814): a REGIME_STABLE
positive edge in 7/10 of the collected universe at lookback 5, with a
real-data lookback-robustness sweep (3/5/10) confirming 6/10 assets robust and
0 lookback-sensitive (`research/checks/momentum_lookback_sweep.py`, activation
37361000967). The remaining decision-relevant qualification is execution cost:
the edge is short-horizon and mechanical (daily rebalance, frequent sign
flips), so it is exactly the kind of signal a conservative transaction-cost
model can erase. This check answers the primary question:

  Does the short-horizon momentum edge survive conservative transaction-cost
  stress on the collected real-data universe?

Design (fixed a-priori, NOT tuned to results):
- Lookbacks: LOOKBACKS = (3, 5, 10) -- the predeclared grid from the contract.
- Cost grid (predeclared, ordered):
    zero        : no commission/slippage (reference; replicates the admitted
                  zero-cost evidence and validates the harness).
    realistic   : the repository's canonical realistic cost model, identical to
                  `examples/ma_crossover.py` / `ma_crossover_real_data.py`
                  (commission_per_trade=2.0, commission_per_share=0.003,
                  slippage_cents=2.0, slippage_proportional=0.0005).
    conservative: 2x the realistic cost model (a conservative stress; NOT
                  tuned after seeing results).
- The coin-flip null is run on the same segments with the SAME cost cfg
  (matched null): `stress_segments` forwards `cfg` to both the candidate
  parameter sweep and the `noise_benchmark`, so the comparison is
  cost-matched.
- Universe: the existing 10 collected tickers; same walk-forward windows and
  volatility blocks as the momentum lookback sweep.

Classification (predeclared; applied after the grid runs, never used to select
parameters or costs):
- Per asset, per lookback, per cost: `is_edge` = verdict == REGIME_STABLE and
  every segment median > 0 (a uniformly-positive stable edge).
- Per asset, per lookback, cost profile across (zero, realistic, conservative):
    COST_ROBUST  = edge at all three cost levels;
    COST_ERODED  = edge at zero and realistic, lost at conservative;
    COST_FRAGILE = edge at zero only (lost already at realistic);
    NO_EDGE      = no edge at zero cost.
- Headline (anchored on the admitted reference lookback 5; lookbacks 3/10 are
  reported as context), with a fixed majority threshold MAJORITY = 5 of 10:
    COST_ROBUST  if n_edge(conservative) >= MAJORITY;
    COST_ERODED  elif n_edge(realistic) >= MAJORITY;
    COST_FRAGILE elif n_edge(zero) >= MAJORITY;
    NO_EDGE      otherwise.

A-priori falsification prediction (recorded before execution): if the edge is a
cost artifact of a mechanical daily-rebalanced rule, the positive REGIME_STABLE
set should shrink monotonically as costs rise (zero -> realistic ->
conservative) and collapse below the majority threshold at realistic or
conservative cost (COST_FRAGILE / COST_ERODED). If the edge reflects a genuine
short-horizon autocorrelation with magnitude well above plausible execution
costs, it should persist at realistic and conservative cost (COST_ROBUST).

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
REFERENCE_LOOKBACK = 5
MAJORITY = 5  # fixed a-priori majority threshold (at least half of 10 assets)
ARTIFACT_DIR = Path.cwd() / "state" / "check_artifacts"
ARTIFACT_PATH = ARTIFACT_DIR / "momentum_cost_sensitivity_results.json"

# Predeclared, ordered cost grid. `realistic` is the repository's canonical
# realistic cost model; `conservative` is 2x that model (a stress, not tuned).
COST_LEVELS = ("zero", "realistic", "conservative")


def cost_configs():
    """Ordered dict of cost level -> BacktestConfig (predeclared)."""
    return {
        "zero": bt.BacktestConfig(initial_capital=1e6),
        "realistic": bt.BacktestConfig(
            initial_capital=1e6,
            commission_per_trade=2.0,
            commission_per_share=0.003,
            slippage_cents=2.0,
            slippage_proportional=0.0005,
        ),
        "conservative": bt.BacktestConfig(
            initial_capital=1e6,
            commission_per_trade=4.0,
            commission_per_share=0.006,
            slippage_cents=4.0,
            slippage_proportional=0.001,
        ),
    }


def cost_model_record(cfg):
    """Serializable cost parameters for the artifact's provenance block."""
    return dict(
        commission_per_trade=cfg.commission_per_trade,
        commission_per_share=cfg.commission_per_share,
        slippage_cents=cfg.slippage_cents,
        slippage_proportional=cfg.slippage_proportional,
    )


def segment_result(ticker, bars, lookback, cfg):
    """Walk-forward regime-stability result for one ticker, lookback and cost.

    Uses the framework `stress_segments` with the given cost `cfg`; the matched
    coin-flip null is produced inside `stress_segments` with the same cfg.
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


def is_edge(sr):
    """A uniformly-positive REGIME_STABLE edge (predeclared rule)."""
    return sr["verdict"] == "REGIME_STABLE" and all(m > 0 for m in sr["medians"])


def cost_profile(zero_edge, real_edge, cons_edge):
    """Per-asset per-lookback cost-robustness category (predeclared)."""
    if zero_edge and real_edge and cons_edge:
        return "COST_ROBUST"
    if zero_edge and real_edge and not cons_edge:
        return "COST_ERODED"
    if zero_edge and not real_edge:
        return "COST_FRAGILE"
    return "NO_EDGE"


def headline(n_edge_by_cost):
    """Universe-level classification at the reference lookback (predeclared)."""
    z = n_edge_by_cost["zero"]
    r = n_edge_by_cost["realistic"]
    c = n_edge_by_cost["conservative"]
    if c >= MAJORITY:
        return "COST_ROBUST"
    if r >= MAJORITY:
        return "COST_ERODED"
    if z >= MAJORITY:
        return "COST_FRAGILE"
    return "NO_EDGE"


def main() -> int:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    cfgs = cost_configs()

    manifest = load_manifest()
    assert manifest["dataset_id"] == DATASET_ID, manifest["dataset_id"]

    print("=== 1. Manifest integrity ===")
    for entry in manifest["entries"]:
        actual = sha256_file(Path(entry["location"]))
        status = "OK" if actual == entry["checksum_sha256"] else "MISMATCH"
        print(f"  {entry['ticker']}: {status}")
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

    print("\n=== 3. Leakage review per asset (realistic cost model) ===")
    target = ["AMZN", "JPM"]
    tickers = {}
    for ticker in target:
        bars, dates = bt.load_ticker(ticker)
        tickers[ticker] = bars
        closes = bars.closes_array()
        signals = bt.momentum_signals(closes, lookback=REFERENCE_LOOKBACK)
        bt.check_signal_integrity(signals, [b.date for b in bars], warmup=0)
        res = bt.run_bars(list(bars), signals, cfgs["realistic"])
        bt.check_equity_matches_fills(res.equity_curve, res.trades, closes, 1e6)
        total_return = (res.equity_curve[-1] - 1e6) / 1e6
        print(f"  {ticker}: {bars.n_bars} bars, momentum signals {len(signals)}, "
              f"leakage [PASS], realistic-cost total_return {total_return:+.3f}")
    print("  no-look-ahead: momentum sign at bar t uses closes[:t] only; the "
          "fill-equity audit holds under the realistic cost model.")

    print("\n=== 4. Cost-sensitivity grid (lookback 3/5/10 x cost zero/realistic/"
          "conservative) ===")
    print("  Cost model (realistic) = commission_per_trade=2.0, "
          "commission_per_share=0.003, slippage_cents=2.0, "
          "slippage_proportional=0.0005")
    print("  Cost model (conservative) = 2x realistic. "
          "Walk-forward train={}d/test={}d/warmup={}d/overlap={}d, "
          "min {} bars/segment, 4 volatility blocks, matched coin-flip null "
          "with the same cost cfg.\n".format(
              TRAIN, TEST, WARM, OVERLAP, MIN_SEGMENT_BARS))

    all_tickers = {}
    for entry in manifest["entries"]:
        ticker = entry["ticker"]
        all_tickers[ticker] = bt.load_ticker(ticker)[0]
    ticker_order = list(all_tickers.keys())

    # results[lookback][cost][ticker] = segment result dict
    results = {lb: {cl: {} for cl in COST_LEVELS} for lb in LOOKBACKS}
    for lb in LOOKBACKS:
        for cl in COST_LEVELS:
            for t in ticker_order:
                results[lb][cl][t] = segment_result(t, all_tickers[t], lb, cfgs[cl])

    # Per-asset cost profile per lookback + universe edge counts.
    cost_profile_by_lb = {}
    n_edge_by_lb = {}
    verdict_counts_by_lb = {}
    for lb in LOOKBACKS:
        profiles = {}
        n_edge = {cl: 0 for cl in COST_LEVELS}
        vcounts = {cl: {k: 0 for k in (
            "REGIME_STABLE", "REGIME_STABLE_LOSS", "REGIME_DEPENDENT",
            "CONSISTENT_WITH_NOISE")} for cl in COST_LEVELS}
        for t in ticker_order:
            e = {cl: is_edge(results[lb][cl][t]) for cl in COST_LEVELS}
            for cl in COST_LEVELS:
                if e[cl]:
                    n_edge[cl] += 1
                vcounts[cl][results[lb][cl][t]["verdict"]] += 1
            profiles[t] = dict(
                edge_at={cl: e[cl] for cl in COST_LEVELS},
                category=cost_profile(e["zero"], e["realistic"], e["conservative"]),
            )
        cost_profile_by_lb[lb] = profiles
        n_edge_by_lb[lb] = n_edge
        verdict_counts_by_lb[lb] = vcounts

    # Print a compact per-lookback summary.
    for lb in LOOKBACKS:
        ne = n_edge_by_lb[lb]
        print("  Lookback {}d: n_positive_edge zero={} realistic={} "
              "conservative={}".format(lb, ne["zero"], ne["realistic"],
                                       ne["conservative"]))
        for t in ticker_order:
            p = cost_profile_by_lb[lb][t]
            meds = {cl: results[lb][cl][t]["medians"] for cl in COST_LEVELS}
            print("    {:6s} edge_at={} -> {:12s} medians zero={} realistic={} "
                  "conservative={}".format(
                      t, p["edge_at"], p["category"],
                      meds["zero"], meds["realistic"], meds["conservative"]))
        print("")

    # Headline classification at the reference lookback (5); report all.
    headline_by_lb = {lb: headline(n_edge_by_lb[lb]) for lb in LOOKBACKS}
    ref = REFERENCE_LOOKBACK
    print("  Headline (reference lookback {}d, majority threshold {}/10): "
          "{}".format(ref, MAJORITY, headline_by_lb[ref]))
    for lb in LOOKBACKS:
        print("    lookback {}d -> {}".format(lb, headline_by_lb[lb]))
    print("")

    # Determinism: rerun the AMZN/JPM subset for all lookbacks/costs.
    res2 = {lb: {cl: {t: segment_result(t, tickers[t], lb, cfgs[cl])
                      for t in target} for cl in COST_LEVELS} for lb in LOOKBACKS}
    out1 = json.dumps({lb: {cl: {t: results[lb][cl][t] for t in target}
                            for cl in COST_LEVELS} for lb in LOOKBACKS},
                      sort_keys=True)
    out2 = json.dumps(res2, sort_keys=True)
    print("determinism: r1 == r2: {}".format(out1 == out2))
    assert out1 == out2, "non-deterministic output"

    artifact = dict(
        dataset_id=DATASET_ID,
        seed=SEED,
        lookbacks=list(LOOKBACKS),
        reference_lookback=REFERENCE_LOOKBACK,
        majority_threshold=MAJORITY,
        cost_levels=list(COST_LEVELS),
        cost_models={cl: cost_model_record(cfgs[cl]) for cl in COST_LEVELS},
        train=TRAIN, test=TEST, warmup=WARM, overlap=OVERLAP,
        window=WINDOW, n_blocks=N_BLOCKS, min_segment_bars=MIN_SEGMENT_BARS,
        per_asset={
            str(lb): {
                cl: {t: results[lb][cl][t] for t in ticker_order}
                for cl in COST_LEVELS
            } for lb in LOOKBACKS
        },
        universe=dict(
            ticker_order=ticker_order,
            n_edge_by_lookback={str(lb): n_edge_by_lb[lb] for lb in LOOKBACKS},
            verdict_counts_by_lookback={str(lb): verdict_counts_by_lb[lb]
                                        for lb in LOOKBACKS},
            cost_profile_by_lookback={
                str(lb): cost_profile_by_lb[lb] for lb in LOOKBACKS},
            headline_by_lookback={str(lb): headline_by_lb[lb] for lb in LOOKBACKS},
            headline=headline_by_lb[ref],
        ),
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