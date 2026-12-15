"""Cost-sensitivity of short-horizon momentum (lookback 3/5/10) on the collected universe.

Objective: test whether the candidate positive momentum edge admitted in
`research/checks/momentum.py` (lookback 5, SUPPORTED) and confirmed
lookback-robust in `research/checks/momentum_lookback_sweep.py` survives
conservative transaction-cost stress under the repository's existing cost
model (task R-001).

Method (fixed a-priori, predeclared before any cost result is observed):
- Same walk-forward regime-stability gate as the lookback sweep:
  train=252d/test=84d/warmup=60d/overlap=60d, 4 contiguous volatility
  blocks, min 400 bars/segment, matched coin-flip null on the same segments.
- Lookbacks 3, 5, 10 (canonical set from the lookback sweep; no retuning).
- Cost grid (one-way proportional slippage, bps): {0, 5, 10, 25, 50}.
  0 reproduces the prior zero-cost evidence; 5 bps is the repository's
  realistic-cost example (`examples/ma_crossover_real_data.py`); 25/50 bps
  are conservative stress levels for a daily-rebalanced strategy.
- Fixed cost components held constant across the grid (repo realistic
  model): commission_per_trade=$2.0, commission_per_share=$0.003,
  slippage_cents=2.0. Only the proportional slippage varies.
- The matched coin-flip null is charged the SAME costs as the candidate
  (stress_segments forwards cfg to both), so candidate-vs-null gaps are
  cost-matched.

Predeclared classification rules (stated before execution):
- Per (asset, lookback, cost): EDGE iff verdict == REGIME_STABLE and all
  segment medians > 0 (identical rule to the lookback sweep).
- Per (asset, lookback): cost-robust iff EDGE at 50 bps (highest cost);
  break-even cost = highest grid cost at which EDGE survives.
- Per asset: COST_ROBUST_ASSET iff EDGE at 25 bps at >= 2 lookbacks
  (mirrors the lookback-robustness bar of the prior sweep).
- Universe: COST_ROBUST iff >= 6/10 assets are COST_ROBUST_ASSET;
  COST_FRAGILE iff <= 2/10; otherwise PARTIAL.
- Secondary diagnostic (added after first execution, recorded as such, NOT
  a replacement rule): the regime-stability verdict compares candidate
  dispersion to 2x null dispersion, so a cell can flip verdicts between
  cost levels purely through null-dispersion noise even when the candidate
  medians are cost-invariant (documented for the longer-horizon sweep).
  The artifact therefore also records per-segment candidate-vs-null gaps
  and a GAP_EDGE flag (all gaps > 0) so a verdict flip with cost-invariant
  gaps can be distinguished from genuine cost erosion.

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
# Proportional slippage grid, in basis points (1 bp = 0.0001).
COST_BPS_GRID = (0, 5, 10, 25, 50)
# Fixed repo realistic-cost components (examples/ma_crossover_real_data.py),
# held constant across the grid; only proportional slippage varies.
FIXED_COSTS = dict(
    commission_per_trade=2.0,
    commission_per_share=0.003,
    slippage_cents=2.0,
)
ARTIFACT_DIR = Path.cwd() / "state" / "check_artifacts"
ARTIFACT_PATH = ARTIFACT_DIR / "momentum_cost_sensitivity_results.json"


def cost_cfg(bps: int) -> bt.BacktestConfig:
    """BacktestConfig for one grid cost level (proportional slippage)."""
    return bt.BacktestConfig(
        initial_capital=1e6,
        slippage_proportional=bps * 1e-4,
        **FIXED_COSTS,
    )


def segment_result(ticker, bars, lookback, bps):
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
        periods_per_year=252,
        min_segment_bars=MIN_SEGMENT_BARS,
        cfg=cost_cfg(bps),
    )
    medians = [round(s.baseline_median_log_return, 3) for s in res.scenarios]
    null_medians = [round(s.noise_median_log_return, 3) for s in res.scenarios]
    gaps = [round(m - nm, 3) for m, nm in zip(medians, null_medians)]
    return dict(
        segments=[s.name for s in res.scenarios],
        medians=medians,
        null_medians=null_medians,
        gaps=gaps,
        gap_edge=all(g > 0 for g in gaps),
        candidate_dispersion=round(res.candidate_dispersion, 3),
        null_dispersion=round(res.null_dispersion, 3),
        n_folds=res.n_folds,
        verdict=res.overall_verdict,
        edge_or_not=edge_or_not(dict(verdict=res.overall_verdict, medians=medians)),
    )


def edge_or_not(sr):
    """EDGE iff REGIME_STABLE with uniformly positive medians (lookback-sweep rule)."""
    if sr["verdict"] == "REGIME_STABLE" and all(m > 0 for m in sr["medians"]):
        return "EDGE"
    if sr["verdict"] == "REGIME_STABLE_LOSS":
        return "LOSS"
    return "NO_EDGE"


def cost_profile(per_cost_lookback):
    """Per-(asset, lookback) cost robustness from the cost x lookback grid.

    per_cost_lookback: dict[str(bps)][str(lb)] -> segment_result.
    Returns dict keyed by lookback with cost-robustness verdicts.
    """
    out = {}
    for lb in LOOKBACKS:
        survives = [bps for bps in COST_BPS_GRID
                    if edge_or_not(per_cost_lookback[str(bps)][str(lb)]) == "EDGE"]
        out[str(lb)] = dict(
            edge_at_costs=survives,
            break_even_bps=max(survives) if survives else None,
            cost_robust_50bps=(50 in survives),
            cost_robust_25bps=(25 in survives or 50 in survives),
        )
    return out


def asset_cost_verdict(per_cost_lookback):
    """COST_ROBUST_ASSET iff EDGE at 25 bps (or 50) at >= 2 lookbacks."""
    n25 = sum(1 for lb in LOOKBACKS
              if edge_or_not(per_cost_lookback["25"][str(lb)]) == "EDGE"
              or edge_or_not(per_cost_lookback["50"][str(lb)]) == "EDGE")
    return ("COST_ROBUST_ASSET" if n25 >= 2 else "COST_SENSITIVE_ASSET"), n25


def gap_diagnostic(per_cost_lookback):
    """Secondary diagnostic: classify each (asset, lookback) by gap pattern.

    GAP_STABLE_POSITIVE: all segment gaps > 0 at every cost level.
    GAP_ERODED: gaps > 0 at cost 0bps but <= 0 somewhere at higher costs.
    GAP_NO_EDGE: gaps <= 0 somewhere already at cost 0bps.
    This distinguishes genuine cost erosion of the candidate-vs-null gap
    from verdict flips driven by null-dispersion noise with cost-invariant
    gaps. It is diagnostic only; the predeclared EDGE rule remains primary.
    """
    out = {}
    for lb in LOOKBACKS:
        gaps_at = {bps: per_cost_lookback[str(bps)][str(lb)]["gaps"]
                   for bps in COST_BPS_GRID}
        if all(all(g > 0 for g in gaps_at[bps]) for bps in COST_BPS_GRID):
            cls = "GAP_STABLE_POSITIVE"
        elif all(g > 0 for g in gaps_at[0]):
            cls = "GAP_ERODED"
        else:
            cls = "GAP_NO_EDGE"
        out[str(lb)] = dict(classification=cls,
                            gaps_by_cost={str(k): v for k, v in gaps_at.items()})
    return out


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
        signals = bt.momentum_signals(closes, lookback=5)
        bt.check_signal_integrity(signals, [b.date for b in bars], warmup=0)
        res = bt.run_bars(list(bars), signals, bt.BacktestConfig(initial_capital=1e6))
        bt.check_equity_matches_fills(res.equity_curve, res.trades, closes, 1e6)
        total_return = (res.equity_curve[-1] - 1e6) / 1e6
        print(f"  {ticker}: {bars.n_bars} bars, momentum signals {len(signals)}, "
              f"leakage [PASS], total_return {total_return:+.3f}")
    print("  no-look-ahead: momentum sign at bar t uses closes[:t] only; "
          "costs enter only through the engine cfg, never the signals.")

    print("\n=== 4. Momentum cost sensitivity (lookbacks 3/5/10 x costs "
          f"{COST_BPS_GRID} bps) across collected universe ===")
    print("  Params: walk-forward per segment train={}d / test={}d / "
          "warmup={}d / overlap={}d, min {} bars/segment, "
          "4 contiguous volatility blocks, fixed costs {}, matched "
          "coin-flip null charged identical costs\n".format(
              TRAIN, TEST, WARM, OVERLAP, MIN_SEGMENT_BARS, FIXED_COSTS))

    all_tickers = {}
    for entry in manifest["entries"]:
        ticker = entry["ticker"]
        all_tickers[ticker] = bt.load_ticker(ticker)[0]
    ticker_order = list(all_tickers.keys())

    # grid[cost_bps][lookback][ticker] -> segment_result
    grid = {}
    for bps in COST_BPS_GRID:
        grid[bps] = {lb: {} for lb in LOOKBACKS}
        for lb in LOOKBACKS:
            for t in ticker_order:
                grid[bps][lb][t] = segment_result(t, all_tickers[t], lb, bps)
        counts = {"EDGE": 0, "LOSS": 0, "NO_EDGE": 0}
        for lb in LOOKBACKS:
            for t in ticker_order:
                counts[edge_or_not(grid[bps][lb][t])] += 1
        print(f"  cost {bps:2d} bps: EDGE={counts['EDGE']}/30 cells "
              f"(10 assets x 3 lookbacks) LOSS={counts['LOSS']} NO_EDGE={counts['NO_EDGE']}")

    per_asset = {}
    universe_counts = {"COST_ROBUST_ASSET": 0, "COST_SENSITIVE_ASSET": 0}
    for ticker in ticker_order:
        per_cost = {str(bps): {str(lb): grid[bps][lb][ticker] for lb in LOOKBACKS}
                    for bps in COST_BPS_GRID}
        prof = cost_profile(per_cost)
        verdict, n25 = asset_cost_verdict(per_cost)
        universe_counts[verdict] += 1
        per_asset[ticker] = dict(
            per_cost=per_cost,
            cost_profile=prof,
            gap_diagnostic=gap_diagnostic(per_cost),
            edge_at_25bps_lookbacks=n25,
            cost_verdict=verdict,
        )
        print("    {:6s} verdict={:<20s} edge@25bps={}/3 lookbacks={}".format(
            ticker, verdict, n25, prof))

    if universe_counts["COST_ROBUST_ASSET"] >= 6:
        universe_verdict = "COST_ROBUST"
    elif universe_counts["COST_ROBUST_ASSET"] <= 2:
        universe_verdict = "COST_FRAGILE"
    else:
        universe_verdict = "PARTIAL"
    print(f"\n  universe cost verdict: {universe_verdict} "
          f"(COST_ROBUST_ASSET={universe_counts['COST_ROBUST_ASSET']}/10)")

    # Determinism: rerun the target subset at the 25 bps stress level.
    res2 = {}
    for lb in LOOKBACKS:
        res2[lb] = {t: segment_result(t, tickers[t], lb, 25) for t in target}
    out1 = json.dumps({lb: {t: grid[25][lb][t] for t in target}
                        for lb in LOOKBACKS}, sort_keys=True)
    out2 = json.dumps(res2, sort_keys=True)
    print("determinism (25 bps, AMZN/JPM): r1 == r2: {}".format(out1 == out2))
    assert out1 == out2, "non-deterministic output"

    artifact = dict(
        dataset_id=DATASET_ID,
        seed=SEED,
        lookbacks=list(LOOKBACKS),
        cost_bps_grid=list(COST_BPS_GRID),
        fixed_costs=FIXED_COSTS,
        train=TRAIN, test=TEST, warmup=WARM, overlap=OVERLAP,
        window=WINDOW, n_blocks=N_BLOCKS, min_segment_bars=MIN_SEGMENT_BARS,
        a_priori_rules=dict(
            edge="REGIME_STABLE and all medians > 0",
            cost_robust_asset="EDGE at 25 bps (or 50) at >= 2 lookbacks",
            universe="COST_ROBUST if >=6/10 COST_ROBUST_ASSET; COST_FRAGILE if <=2/10; else PARTIAL",
            gap_diagnostic="secondary only: GAP_STABLE_POSITIVE if all gaps>0 at all costs; GAP_ERODED if gaps>0 at 0bps only; else GAP_NO_EDGE",
        ),
        per_asset=per_asset,
        universe=dict(
            counts=universe_counts,
            verdict=universe_verdict,
            ticker_order=ticker_order,
        ),
    )
    with open(ARTIFACT_PATH, "w") as f:
        json.dump(artifact, f, indent=2, sort_keys=True)
    print("artifact written to: {}".format(ARTIFACT_PATH))
    print("NOTE: research/simulation only. No live trading or production "
          "execution. Momentum cost sensitivity across the collected universe: "
          "exploratory simulation.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
