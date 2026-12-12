"""Cost-sensitivity check for short-horizon momentum on the collected universe.

Primary question (R-001): does the short-horizon momentum edge survive
conservative transaction-cost stress on the collected real-data universe?

Design (predeclared before execution):
- Signal: momentum_signals (long the previous N-day return, hold 1 day, daily
  rebalance), lookback in {3, 5, 10} -- same as momentum_lookback_sweep.py.
- Cost model: the repository's existing realistic cost configuration from
  examples/ma_crossover_real_data.py (cfg1 there):
  commission_per_trade=2.0, commission_per_share=0.003, slippage_cents=2.0,
  slippage_proportional=0.0005, initial_capital=1e6.
  The beat cost grid is {0x, 1x, 2x, 5x} multiples of that configuration
  (0x = the zero-cost config used by momentum_lookback_sweep.py and
  momentum.py, which therefore serves as an anchor/cross-consistency check).
- Each (cost multiplier, lookback) cell is run through the same walk-forward
  regime-stability gate (stress_segments: train=252d/test=84d/warmup=60d/
  overlap=60d inside the 4 contiguous volatility blocks) with a matched
  coin-flip null at the SAME cost level (noise_benchmark inherits cfg).
- Determinism: rerun the AMZN/JPM subset over the full grid and assert
  identical output (rounding to 3 decimals, as in lookback sweep artifact).

Classification rule (predeclared before execution, applied mechanically):
- Per (asset, cost multiplier): COST_ROBUST if a positive REGIME_STABLE edge
  (regime verdict REGIME_STABLE with uniformly positive medians) appears at
  >= 2 of the 3 lookbacks; SENSITIVE if at exactly 1; NO_EDGE if at none.
- Universe verdict: COST_ROBUST if >= 6/10 assets are COST_ROBUST at both 1x
  and 2x; COST_SENSITIVE if >= 6/10 at 1x but < 6 at 2x (survives the
  realistic model, breaks under 2x stress); FALSIFIED_BY_COSTS if 0/10 assets
  are COST_ROBUST at 1x; otherwise PARTIAL (the 1x-robust count is 1..5, or
  the 5x level is reported descriptively only).
  5x is reported for information only and does not change the classification:
  a 5x failure alone does not falsify a 1x-surviving edge.

No signal tuning after seeing cost results; the only new dimension is the
predeclared cost multiplier grid. Research/simulation only.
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
COST_MULTIPLIERS = (0.0, 1.0, 2.0, 5.0)
# Repository realistic cost config (examples/ma_crossover_real_data.py cfg1).
BASE_COST = dict(
    commission_per_trade=2.0,
    commission_per_share=0.003,
    slippage_cents=2.0,
    slippage_proportional=0.0005,
)
ARTIFACT_DIR = Path.cwd() / "state" / "check_artifacts"
ARTIFACT_PATH = ARTIFACT_DIR / "momentum_cost_sensitivity_results.json"


def cost_cfg(multiplier, warm):
    """BacktestConfig at `multiplier` x the repository realistic cost model."""
    m = float(multiplier)
    return bt.BacktestConfig(
        initial_capital=1e6,
        warmup_periods=warm,
        commission_per_trade=BASE_COST["commission_per_trade"] * m,
        commission_per_share=BASE_COST["commission_per_share"] * m,
        slippage_cents=BASE_COST["slippage_cents"] * m,
        slippage_proportional=BASE_COST["slippage_proportional"] * m,
    )


def segment_result(ticker, bars, lookback, multiplier):
    """Walk-forward regime-stability result for one ticker/lookback/cost cell."""
    closes = bars.closes_array() if isinstance(bars, bt.BarSequence) else np.array(
        [float(b.close) for b in bars], dtype=np.float64)
    labels = bt.volatility_blocks(closes, n_blocks=N_BLOCKS, window=WINDOW)
    seg_fn = bt.segment_fn_from_labels(labels)
    sig = bt.momentum_signals(closes, lookback=lookback)
    if len(sig) != len(closes):
        raise ValueError(f"{ticker}: signals {len(sig)} != bars {len(closes)}")
    cfg = cost_cfg(multiplier, WARM)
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
    """EDGE if uniformly positive REGIME_STABLE; LOSS if REGIME_STABLE_LOSS."""
    if sr["verdict"] == "REGIME_STABLE" and all(m > 0 for m in sr["medians"]):
        return "EDGE"
    if sr["verdict"] == "REGIME_STABLE_LOSS":
        return "LOSS"
    return "NO_EDGE"


def cost_verdict(lookback_results):
    """Per-asset cost verdict at one multiplier (predeclared rule)."""
    counts = {"EDGE": 0, "LOSS": 0, "NO_EDGE": 0}
    for lb in LOOKBACKS:
        counts[lookback_verdict(lookback_results[str(lb)])] += 1
    if counts["EDGE"] >= 2:
        return "COST_ROBUST", counts
    if counts["EDGE"] == 1:
        return "SENSITIVE", counts
    return "NO_EDGE", counts


def universe_verdict(robust_counts):
    """Universe-level classification from per-asset COST_ROBUST counts (predeclared)."""
    r1 = robust_counts["1.0"]
    r2 = robust_counts["2.0"]
    if r1 >= 6 and r2 >= 6:
        return "COST_ROBUST"
    if r1 >= 6:
        return "COST_SENSITIVE"
    if r1 == 0:
        return "FALSIFIED_BY_COSTS"
    return "PARTIAL"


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

    print("\n=== 3. Leakage review per asset (AMZN/JPM, lookback=5, 1x cost) ===")
    target = ["AMZN", "JPM"]
    tickers = {}
    for ticker in target:
        bars, dates = bt.load_ticker(ticker)
        tickers[ticker] = bars
        closes = bars.closes_array()
        signals = bt.momentum_signals(closes, lookback=5)
        bt.check_signal_integrity(signals, [b.date for b in bars], warmup=0)
        res = bt.run_bars(list(bars), signals, cost_cfg(1.0, 0))
        bt.check_equity_matches_fills(res.equity_curve, res.trades, closes, 1e6)
        total_return = (res.equity_curve[-1] - 1e6) / 1e6
        ncomm = sum(f.commission for f in res.trades)
        print(f"  {ticker}: {bars.n_bars} bars, momentum signals {len(signals)}, "
              f"leakage [PASS], total_return {total_return:+.3f}, "
              f"trades {len(res.trades)}, total commission ${ncomm:,.0f}")
    print("  no-look-ahead: momentum sign at bar t uses closes[:t] only; "
          "neutral bars before the lookback window carry the equity forward.")

    print("\n=== 4. Momentum cost-sensitivity grid (lookbacks 3/5/10 x cost 0/1/2/5x) ===")
    print("  Base cost (1x): commission/trade=${} commission/share=${} "
          "slippage={}c + {} prop (examples/ma_crossover_real_data.py)\n".format(
              BASE_COST["commission_per_trade"], BASE_COST["commission_per_share"],
              BASE_COST["slippage_cents"], BASE_COST["slippage_proportional"]))

    all_tickers = {}
    for entry in manifest["entries"]:
        ticker = entry["ticker"]
        all_tickers[ticker] = bt.load_ticker(ticker)[0]
    ticker_order = list(all_tickers.keys())

    # grid[multiplier][lookback][ticker] -> segment result
    grid = {}
    for mult in COST_MULTIPLIERS:
        grid[mult] = {lb: {t: segment_result(t, all_tickers[t], lb, mult)
                           for t in ticker_order} for lb in LOOKBACKS}
        print(f"  completed cost multiplier {mult}x")

    per_asset = {}
    robust_counts = {str(m): 0 for m in COST_MULTIPLIERS}
    sens_counts = {str(m): 0 for m in COST_MULTIPLIERS}
    noedge_counts = {str(m): 0 for m in COST_MULTIPLIERS}
    for ticker in ticker_order:
        per_asset[ticker] = {}
        for mult in COST_MULTIPLIERS:
            profile = {str(lb): grid[mult][lb][ticker] for lb in LOOKBACKS}
            v, counts = cost_verdict(profile)
            profile["edge_counts"] = counts
            profile["cost_verdict"] = v
            profile["cost_medians"] = {str(lb): profile[str(lb)]["medians"]
                                       for lb in LOOKBACKS}
            profile["cost_null_medians"] = {str(lb): profile[str(lb)]["null_medians"]
                                            for lb in LOOKBACKS}
            per_asset[ticker][str(mult)] = profile
            if v == "COST_ROBUST":
                robust_counts[str(mult)] += 1
            elif v == "SENSITIVE":
                sens_counts[str(mult)] += 1
            else:
                noedge_counts[str(mult)] += 1

    per_asset_robust = {
        t: {str(m): per_asset[t][str(m)]["cost_verdict"] for m in COST_MULTIPLIERS}
        for t in ticker_order
    }
    universe_class = universe_verdict(robust_counts)

    print("\n  cost-robust asset counts by multiplier:")
    for mult in COST_MULTIPLIERS:
        print(f"    {mult}x: COST_ROBUST={robust_counts[str(mult)]} "
              f"SENSITIVE={sens_counts[str(mult)]} NO_EDGE={noedge_counts[str(mult)]}")
    print(f"  universe classification (predeclared): {universe_class}\n")
    print("  Per-asset cost verdicts (0x/1x/2x/5x):")
    for ticker in ticker_order:
        print("    {:6s} {}".format(
            ticker,
            " ".join(f"{m}x={per_asset_robust[ticker][str(m)]:11s}"
                     for m in COST_MULTIPLIERS)))
    print("")

    # Determinism: rerun AMZN/JPM over the full grid and assert identical.
    res2 = {mult: {lb: {t: segment_result(t, tickers[t], lb, mult) for t in target}
                   for lb in LOOKBACKS} for mult in COST_MULTIPLIERS}
    out1 = json.dumps({mult: {lb: {t: grid[mult][lb][t] for t in target}
                               for lb in LOOKBACKS} for mult in COST_MULTIPLIERS},
                      sort_keys=True)
    out2 = json.dumps(res2, sort_keys=True)
    print("determinism: r1 == r2: {}".format(out1 == out2))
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
            robust_counts=robust_counts,
            sensitive_counts=sens_counts,
            no_edge_counts=noedge_counts,
            universe_classification=universe_class,
            ticker_order=ticker_order,
            per_asset_robust=per_asset_robust,
            per_asset=dict(
                (t, dict(
                    cost_medians={str(m): per_asset[t][str(m)]["cost_medians"]
                                  for m in COST_MULTIPLIERS},
                    cost_null_medians={str(m): per_asset[t][str(m)]["cost_null_medians"]
                                       for m in COST_MULTIPLIERS},
                    verdicts={m: {str(lb): per_asset[t][str(m)][str(lb)]["verdict"]
                                  for lb in LOOKBACKS} for m in COST_MULTIPLIERS},
                    edge_counts={str(m): per_asset[t][str(m)]["edge_counts"]
                                 for m in COST_MULTIPLIERS},
                    cost_verdicts={str(m): per_asset[t][str(m)]["cost_verdict"]
                                   for m in COST_MULTIPLIERS},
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
