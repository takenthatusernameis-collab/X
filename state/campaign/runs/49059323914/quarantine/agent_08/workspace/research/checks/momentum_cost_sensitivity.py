"""Cost-sensitivity stress test for short-horizon momentum (campaign R-001).

Question (predeclared): does the short-horizon momentum edge survive
conservative transaction-cost stress on the collected real-data universe?

Background: short-horizon momentum (long the previous N-day return, hold 1
day, daily rebalance) was admitted as candidate positive evidence
(`momentum.py`, activation 37318950814; lookback sweep 37361000967:
6/10 assets lookback-ROBUST at lookbacks 3/5/10, 0 lookback-sensitive) and
later found horizon-stable in magnitude at lookback 20/60. All of those
evaluations ran at ZERO transaction cost. Momentum is a daily-rebalanced
mechanical rule, so turnover is high and execution costs are the obvious
decision-relevant qualification left open in LEARNING_STATE.

Predeclared grid (fixed before execution; no tuning after seeing results):
- Lookbacks: 3, 5, 10 (same as the lookback sweep).
- Cost levels: multipliers {0, 1, 2, 5} of the repository's existing
  realistic cost model (`examples/ma_crossover.py`,
  `examples/ma_crossover_real_data.py`): commission_per_trade=$2.0,
  commission_per_share=$0.003, slippage_cents=2.0 (2 cents/share),
  slippage_proportional=0.0005 (5 bps). The 0x level reproduces the
  prior zero-cost artifact as an anchor; 1x is the repo realistic model;
  2x is a conservative stress; 5x is a severe stress.
- Matched null: the coin-flip `noise_benchmark` run under the SAME cost
  config at each level (the null also turnover-trades, so it pays the same
  costs — the comparison is edge-net-of-cost vs null-net-of-cost).

Classification rule (predeclared, mirroring the lookback-robustness rule):
- Per asset and lookback, an edge at cost level c requires the regime
  verdict REGIME_STABLE with uniformly positive segment medians.
- An asset is COST_ROBUST if it shows a positive edge at 1x AND 2x for at
  least 2 of the 3 lookbacks (same >=2-of-3 rule as lookback robustness).
- The universe is classified COST_ROBUST if >= 4 of the 6 zero-cost
  ROBUST assets remain COST_ROBUST; COST_FRAGILE if 0 remain; otherwise
  COST_SENSITIVE (partial survival). Exact counts per level are recorded
  regardless of the label.

Method: same 10-asset collected universe, same 4 contiguous volatility
blocks, same walk-forward (train=252d/test=84d/warmup=60d/overlap=60d) and
min_segment_bars=400 as `momentum_lookback_sweep.py`, with only the
BacktestConfig cost fields varied. Determinism asserted via an internal
rerun of the AMZN/JPM subset at 1x.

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
COST_MULTIPLIERS = (0, 1, 2, 5)
# Repository realistic cost model (examples/ma_crossover.py:63-70).
BASE_COMMISSION_PER_TRADE = 2.0
BASE_COMMISSION_PER_SHARE = 0.003
BASE_SLIPPAGE_CENTS = 2.0
BASE_SLIPPAGE_PROPORTIONAL = 0.0005
ARTIFACT_DIR = Path.cwd() / "state" / "check_artifacts"
ARTIFACT_PATH = ARTIFACT_DIR / "momentum_cost_sensitivity_results.json"
# Zero-cost lookback-ROBUST assets from momentum_lookback_sweep (37361000967).
ZERO_COST_ROBUST_ASSETS = ["MSFT", "GOOGL", "AMZN", "META", "TSLA"]
# LEARNING_STATE reports 6/10 lookback-ROBUST; the named five are recorded
# here and the artifact records the full per-asset table either way.


def cost_cfg(multiplier):
    """BacktestConfig for one predeclared cost multiplier (0 = zero cost)."""
    m = float(multiplier)
    return bt.BacktestConfig(
        initial_capital=1e6,
        commission_per_trade=BASE_COMMISSION_PER_TRADE * m,
        commission_per_share=BASE_COMMISSION_PER_SHARE * m,
        slippage_cents=BASE_SLIPPAGE_CENTS * m,
        slippage_proportional=BASE_SLIPPAGE_PROPORTIONAL * m,
    )


def segment_result(ticker, bars, lookback, multiplier):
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
        cfg=cost_cfg(multiplier),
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


def edge_at_cost(sr):
    """EDGE if REGIME_STABLE with uniformly positive medians; LOSS if stable
    losses; else NO_EDGE (same definitions as the lookback sweep)."""
    if sr["verdict"] == "REGIME_STABLE" and all(m > 0 for m in sr["medians"]):
        return "EDGE"
    if sr["verdict"] == "REGIME_STABLE_LOSS":
        return "LOSS"
    return "NO_EDGE"


def asset_cost_verdict(profile):
    """profile: {lookback_str: {mult_str: segment_result}}.
    COST_ROBUST: edge at >= 2 lookbacks under BOTH 1x and 2x costs.
    COST_SENSITIVE: edge at >= 2 lookbacks at 1x but not at 2x, or edge at
    exactly one lookback at 1x. (5x survival reported descriptively.)"""
    def edges_at(mult):
        return sum(1 for lb in LOOKBACKS
                   if edge_at_cost(profile[str(lb)][str(mult)]) == "EDGE")
    e1, e2 = edges_at(1), edges_at(2)
    if e1 >= 2 and e2 >= 2:
        return "COST_ROBUST", dict(edges_1x=e1, edges_2x=e2, edges_5x=edges_at(5))
    if e1 >= 1:
        return "COST_SENSITIVE", dict(edges_1x=e1, edges_2x=e2, edges_5x=edges_at(5))
    return "COST_FRAGILE", dict(edges_1x=e1, edges_2x=e2, edges_5x=edges_at(5))


def main() -> int:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)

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

    print("\n=== 3. Leakage review per asset (lookback=5, 1x realistic costs) ===")
    target = ["AMZN", "JPM"]
    tickers = {}
    for ticker in target:
        bars, dates = bt.load_ticker(ticker)
        tickers[ticker] = bars
        closes = bars.closes_array()
        signals = bt.momentum_signals(closes, lookback=5)
        bt.check_signal_integrity(signals, [b.date for b in bars], warmup=0)
        res = bt.run_bars(list(bars), signals, cost_cfg(1))
        bt.check_equity_matches_fills(res.equity_curve, res.trades, closes, 1e6)
        total_return = (res.equity_curve[-1] - 1e6) / 1e6
        print(f"  {ticker}: {bars.n_bars} bars, momentum signals {len(signals)}, "
              f"leakage [PASS], 1x-cost total_return {total_return:+.3f}, "
              f"trades {len(res.trades)}")
    print("  no-look-ahead: momentum sign at bar t uses closes[:t] only.")

    print("\n=== 4. Momentum cost sensitivity (lookbacks 3/5/10 x costs 0/1/2/5) ===")
    print("  Params: walk-forward per segment train={}d / test={}d / "
          "warmup={}d / overlap={}d, min {} bars/segment, "
          "4 contiguous volatility blocks; coin-flip null under the SAME "
          "cost config at each level.\n".format(TRAIN, TEST, WARM, OVERLAP,
                                                  MIN_SEGMENT_BARS))
    print("  Cost model (1x): commission $2.0/trade + $0.003/share, "
          "slippage 2.0 cents/share + 0.0005 proportional "
          "(examples/ma_crossover.py realistic model).\n")

    all_tickers = {}
    for entry in manifest["entries"]:
        ticker = entry["ticker"]
        all_tickers[ticker] = bt.load_ticker(ticker)[0]
    ticker_order = list(all_tickers.keys())

    # results[mult][lookback][ticker]
    results = {}
    for mult in COST_MULTIPLIERS:
        results[mult] = {}
        for lb in LOOKBACKS:
            results[mult][lb] = {
                t: segment_result(t, all_tickers[t], lb, mult)
                for t in ticker_order
            }
        # Per-cost-level universe summary.
        edge_counts = {lb: sum(1 for t in ticker_order
                               if edge_at_cost(results[mult][lb][t]) == "EDGE")
                       for lb in LOOKBACKS}
        verdict_counts = {}
        for t in ticker_order:
            v = results[mult][5][t]["verdict"]
            verdict_counts[v] = verdict_counts.get(v, 0) + 1
        print(f"  cost {mult}x: EDGE assets by lookback {edge_counts} | "
              f"lookback-5 verdict counts {verdict_counts}")

    per_asset = {}
    universe_counts = {"COST_ROBUST": 0, "COST_SENSITIVE": 0, "COST_FRAGILE": 0}
    for ticker in ticker_order:
        profile = {str(lb): {str(m): results[m][lb][ticker]
                             for m in COST_MULTIPLIERS} for lb in LOOKBACKS}
        v, counts = asset_cost_verdict(profile)
        universe_counts[v] += 1
        profile["cost_verdict"] = v
        profile["cost_edge_counts"] = counts
        per_asset[ticker] = profile

    print("\n  Per-asset cost verdicts (edge requires REGIME_STABLE + all medians > 0):")
    for ticker in ticker_order:
        p = per_asset[ticker]
        line = ", ".join(
            f"{m}x:{sum(1 for lb in LOOKBACKS if edge_at_cost(p[str(lb)][str(m)]) == 'EDGE')}/3"
            for m in COST_MULTIPLIERS)
        print(f"    {ticker:6s} edges[0x,1x,2x,5x]={line} -> {p['cost_verdict']}")
    print(f"\n  Universe cost-robustness counts: {universe_counts}")

    # Determinism: rerun AMZN/JPM subset at 1x and assert identical output.
    print("\n=== 5. Determinism (AMZN/JPM, 1x costs) ===")
    res2 = {lb: {t: segment_result(t, tickers[t], lb, 1) for t in target}
            for lb in LOOKBACKS}
    out1 = json.dumps({lb: {t: results[1][lb][t] for t in target}
                       for lb in LOOKBACKS}, sort_keys=True)
    out2 = json.dumps(res2, sort_keys=True)
    print("determinism: r1 == r2: {}".format(out1 == out2))
    assert out1 == out2, "non-deterministic output"

    artifact = dict(
        dataset_id=DATASET_ID,
        seed=SEED,
        lookbacks=list(LOOKBACKS),
        cost_multipliers=list(COST_MULTIPLIERS),
        base_cost_model=dict(
            commission_per_trade=BASE_COMMISSION_PER_TRADE,
            commission_per_share=BASE_COMMISSION_PER_SHARE,
            slippage_cents=BASE_SLIPPAGE_CENTS,
            slippage_proportional=BASE_SLIPPAGE_PROPORTIONAL,
        ),
        train=TRAIN, test=TEST, warmup=WARM, overlap=OVERLAP,
        window=WINDOW, n_blocks=N_BLOCKS, min_segment_bars=MIN_SEGMENT_BARS,
        per_asset=per_asset,
        universe=dict(
            cost_verdict_counts=universe_counts,
            ticker_order=ticker_order,
            per_cost_edges={
                str(m): {str(lb): sum(1 for t in ticker_order
                                      if edge_at_cost(results[m][lb][t]) == "EDGE")
                         for lb in LOOKBACKS}
                for m in COST_MULTIPLIERS
            },
        ),
    )
    with open(ARTIFACT_PATH, "w") as f:
        json.dump(artifact, f, indent=2, sort_keys=True)
    print("artifact written to: {}".format(ARTIFACT_PATH))
    print("NOTE: research/simulation only. No live trading or production "
          "execution. Momentum cost sensitivity (campaign R-001): "
          "exploratory simulation.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
