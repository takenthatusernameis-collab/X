"""Cost-sensitivity check for short-horizon momentum (lookback 3/5/10).

Task R-001 (campaign slot 02, run 49232544430). Primary question: does the
short-horizon momentum edge survive conservative transaction-cost stress on
the collected real-data universe?

Background: `research/checks/momentum.py` and `momentum_lookback_sweep.py`
admitted lookback 3/5/10 momentum as candidate positive evidence with
REGIME_STABLE positive edges in 6/10 assets, but both ran under zero costs
(the framework default `BacktestConfig()`). Momentum rebalances daily and
trades almost every bar, so turnover is maximal and transaction costs are
the decision-relevant qualification left open by LEARNING_STATE.md.

Method (predeclared before any cost result is seen; no signal tuning, no
universe expansion, no leverage):
- Same 10-asset collected universe, same momentum implementation
  (`bt.momentum_signals`, LONG previous N-day return), same walk-forward
  (train=252d/test=84d/warmup=60d/overlap=60d), same 4 volatility blocks,
  same matched coin-flip null (`noise_benchmark` inside `stress_segments`)
  as `momentum_lookback_sweep.py`.
- Cost grid: scalar multipliers of the repository's existing realistic
  cost model (`examples/ma_crossover_real_data.py`):
  commission_per_trade=$2.00, commission_per_share=$0.003, slippage 2c/share,
  slippage_proportional=5bps. Grid multipliers {0, 0.5, 1, 2, 3} applied to
  all four cost components. Multiplier 0 reproduces the prior zero-cost
  result and serves as the cross-consistency anchor.
- Classification per (ticker, lookback): a cell counts as EDGE at a cost
  level iff verdict==REGIME_STABLE and all segment medians > 0. Cost-robustness
  class (per ticker, across the 3 lookbacks at realistic cost x1):
  ROBUST if EDGE at >=2 lookbacks under x1 costs, SENSITIVE if EDGE at exactly
  1 lookback under x1, NO_EDGE if none. Breakeven bracket per (ticker,
  lookback): last multiplier where the cell is still EDGE (null if never EDGE
  even at x0). Universe COST_ROBUST if >=6/10 tickers ROBUST at x1 (matching
  the prior 6/10 zero-cost ROBUST count), COST_FRAGILE if <6/10 ROBUST at x1
  while >=6/10 were ROBUST at x0, NO_EDGE_AT_BASE if <6/10 ROBUST even at x0
  (would contradict the prior artifact and flag a reproduction defect).

Gates: manifest integrity, real-data preflight, leakage review on AMZN/JPM
(including with the realistic cost config), then the cost grid. Determinism
asserted via an internal recomputation of the AMZN/JPM subset. The artifact
`state/check_artifacts/momentum_cost_sensitivity_results.json` is later
recomputed by `verify_momentum_cost_sensitivity.py` through an independent
path.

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
# Predeclared cost grid: multipliers of the repository's realistic cost model.
COST_MULTIPLIERS = (0.0, 0.5, 1.0, 2.0, 3.0)
BASE_COST = dict(
    commission_per_trade=2.0,
    commission_per_share=0.003,
    slippage_cents=2.0,
    slippage_proportional=0.0005,
)
REALISTIC_MULTIPLIER = 1.0
ARTIFACT_DIR = Path.cwd() / "state" / "check_artifacts"
ARTIFACT_PATH = ARTIFACT_DIR / "momentum_cost_sensitivity_results.json"


def cost_config(multiplier):
    """BacktestConfig scaling every realistic cost component by `multiplier`."""
    m = float(multiplier)
    return bt.BacktestConfig(
        initial_capital=1e6,
        commission_per_trade=BASE_COST["commission_per_trade"] * m,
        commission_per_share=BASE_COST["commission_per_share"] * m,
        slippage_cents=BASE_COST["slippage_cents"] * m,
        slippage_proportional=BASE_COST["slippage_proportional"] * m,
    )


def mult_key(multiplier):
    return str(multiplier)


def segment_result(ticker, bars, lookback, multiplier):
    """Walk-forward regime-stability result for one ticker/lookback under costs."""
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
        cfg=cost_config(multiplier),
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


def cell_is_edge(cell):
    return cell["verdict"] == "REGIME_STABLE" and all(m > 0 for m in cell["medians"])


def robustness_at(cost_results_for_ticker, cost_key):
    """ROBUST/SENSITIVE/NO_EDGE for one ticker at one cost level (3 lookbacks)."""
    # cost_results_for_ticker: {lookback_str: {cost_key: cell}}
    edges = sum(1 for lb in LOOKBACKS
                if cell_is_edge(cost_results_for_ticker[str(lb)][cost_key]))
    if edges >= 2:
        return "ROBUST", edges
    if edges == 1:
        return "SENSITIVE", edges
    return "NO_EDGE", edges


def breakeven_bracket(cells_by_cost):
    """Highest predeclared cost multiplier at which the cell is still EDGE.

    Returns None if the cell is not EDGE even at zero cost.
    """
    bracket = None
    for m in COST_MULTIPLIERS:
        if cell_is_edge(cells_by_cost[mult_key(m)]):
            bracket = m
    return bracket


def universe_class(robust_counts_by_cost):
    """Universe-level cost-robustness classification (predeclared rule)."""
    robust_x0 = robust_counts_by_cost[mult_key(0.0)]
    robust_x1 = robust_counts_by_cost[mult_key(REALISTIC_MULTIPLIER)]
    if robust_x0 < 6:
        return "NO_EDGE_AT_BASE"
    if robust_x1 >= 6:
        return "COST_ROBUST"
    return "COST_FRAGILE"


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

    print("\n=== 3. Leakage review per asset (lookback=5, zero + realistic costs) ===")
    target = ["AMZN", "JPM"]
    tickers = {}
    for ticker in target:
        bars, dates = bt.load_ticker(ticker)
        tickers[ticker] = bars
        closes = bars.closes_array()
        signals = bt.momentum_signals(closes, lookback=5)
        bt.check_signal_integrity(signals, [b.date for b in bars], warmup=0)
        for label, cfg in [("zero-cost", bt.BacktestConfig(initial_capital=1e6)),
                           ("realistic-x1", cost_config(1.0))]:
            res = bt.run_bars(list(bars), signals, cfg)
            bt.check_equity_matches_fills(res.equity_curve, res.trades, closes, 1e6)
            total_return = (res.equity_curve[-1] - 1e6) / 1e6
            print(f"  {ticker} [{label}]: {bars.n_bars} bars, leakage [PASS], "
                  f"fills {len(res.trades)}, total_return {total_return:+.3f}")
    print("  no-look-ahead: momentum sign at bar t uses closes[:t] only; "
          "neutral bars before the lookback window carry the equity forward.")

    print("\n=== 4. Momentum cost-sensitivity grid (lookbacks 3/5/10 x cost multipliers "
          f"{COST_MULTIPLIERS}) ===")
    print("  Base realistic cost model (examples/ma_crossover_real_data.py): "
          f"{BASE_COST}; each grid point scales all four components.")
    print("  Params: walk-forward per segment train={}d / test={}d / warmup={}d / "
          "overlap={}d, min {} bars/segment, 4 contiguous volatility blocks, "
          "each cell vs matched coin-flip null on the same segments\n".format(
              TRAIN, TEST, WARM, OVERLAP, MIN_SEGMENT_BARS))

    all_tickers = {}
    for entry in manifest["entries"]:
        ticker = entry["ticker"]
        all_tickers[ticker] = bt.load_ticker(ticker)[0]
    ticker_order = list(all_tickers.keys())

    # results[lookback_str][cost_key][ticker] -> cell
    results = {}
    for lb in LOOKBACKS:
        results[str(lb)] = {}
        for m in COST_MULTIPLIERS:
            results[str(lb)][mult_key(m)] = {
                t: segment_result(t, all_tickers[t], lb, m) for t in ticker_order
            }

    per_asset = {}
    robustness_by_cost = {mult_key(m): {"ROBUST": 0, "SENSITIVE": 0, "NO_EDGE": 0}
                          for m in COST_MULTIPLIERS}
    edge_counts_by_cost = {mult_key(m): 0 for m in COST_MULTIPLIERS}
    for ticker in ticker_order:
        profile = {}
        for lb in LOOKBACKS:
            profile[str(lb)] = {}
            for m in COST_MULTIPLIERS:
                profile[str(lb)][mult_key(m)] = results[str(lb)][mult_key(m)][ticker]
        # Per-ticker robustness at each cost level.
        profile["robustness_by_cost"] = {}
        for m in COST_MULTIPLIERS:
            v, edges = robustness_at(profile, mult_key(m))
            profile["robustness_by_cost"][mult_key(m)] = dict(verdict=v, edge_lookbacks=edges)
            robustness_by_cost[mult_key(m)][v] += 1
            edge_counts_by_cost[mult_key(m)] += edges
        # Breakeven bracket per lookback.
        profile["breakeven_bracket"] = {
            str(lb): breakeven_bracket(profile[str(lb)]) for lb in LOOKBACKS
        }
        per_asset[ticker] = profile

    robust_counts = {k: v["ROBUST"] for k, v in robustness_by_cost.items()}
    uclass = universe_class(robust_counts)
    print(f"  Universe classification: {uclass}")
    print(f"  ROBUST tickers by cost multiplier: {robust_counts}")
    print(f"  EDGE (ticker,lookback) cells by cost multiplier: {edge_counts_by_cost}")
    print(f"  Robustness counts by cost: {robustness_by_cost}\n")
    print("  Per-asset cost profiles (edge lookbacks per cost level):")
    for ticker in ticker_order:
        p = per_asset[ticker]
        line = ", ".join(
            "x{}:{}({})".format(m, p["robustness_by_cost"][mult_key(m)]["verdict"],
                                p["robustness_by_cost"][mult_key(m)]["edge_lookbacks"])
            for m in COST_MULTIPLIERS)
        print("    {:6s} {:<110s} breakeven={}".format(
            ticker, line, p["breakeven_bracket"]))

    # Determinism: rerun the target subset at every cost level / lookback.
    res2 = {}
    for lb in LOOKBACKS:
        res2[str(lb)] = {}
        for m in COST_MULTIPLIERS:
            res2[str(lb)][mult_key(m)] = {
                t: segment_result(t, tickers[t], lb, m) for t in target
            }
    out1 = json.dumps({str(lb): {mult_key(m): {t: results[str(lb)][mult_key(m)][t]
                                                 for t in target}
                                  for m in COST_MULTIPLIERS}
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
        realistic_multiplier=REALISTIC_MULTIPLIER,
        train=TRAIN, test=TEST, warmup=WARM, overlap=OVERLAP,
        window=WINDOW, n_blocks=N_BLOCKS, min_segment_bars=MIN_SEGMENT_BARS,
        per_asset=per_asset,
        universe=dict(
            ticker_order=ticker_order,
            robustness_by_cost=robustness_by_cost,
            robust_counts=robust_counts,
            edge_counts_by_cost=edge_counts_by_cost,
            classification=uclass,
            per_asset=dict(
                (t, dict(
                    robustness_by_cost=per_asset[t]["robustness_by_cost"],
                    breakeven_bracket=per_asset[t]["breakeven_bracket"],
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
