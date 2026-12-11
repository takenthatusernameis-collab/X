"""Cost-sensitivity check for short-horizon momentum on the collected universe.

Objective (task R-001, activation 48878138192): does the candidate positive
short-horizon momentum evidence (lookbacks 3/5/10, activation 37361000967:
6/10 assets lookback-ROBUST, 0 SENSITIVE) survive conservative transaction-cost
stress under the repository's existing realistic cost model and a matched
coin-flip null?

Background: the prior momentum checks ran under the framework's zero-cost
`BacktestConfig`. Momentum is a mechanical 1-day-ahead bet with daily
rebalancing, so it generates very high turnover: the gross edge is charged
for near-daily round trips. A short-horizon edge that is real gross of costs
can be entirely attributable to turnover frictions; conversely an edge that
survives conservative cost multiples is materially stronger evidence.

Predeclared cost grid (fixed before any computation; no post-hoc tuning):
  zero         : framework default (reproduces the admitted baseline artifact)
  realistic    : the repository's canonical realistic cost model, used in
                 `examples/ma_crossover_real_data.py` and `examples/ma_crossover.py`:
                 commission_per_trade=2.0, commission_per_share=0.003,
                 slippage_cents=2.0, slippage_proportional=0.0005 (5 bps)
  2x_realistic : every cost parameter scaled by 2
  4x_realistic : every cost parameter scaled by 4

For each lookback in {3, 5, 10}, each cost level, and each of the 10 collected
tickers, momentum (long the previous N-day return, hold 1 day, daily
rebalance) is walk-forward validated (train=252d/test=84d/warmup=60d/
overlap=60d) inside each of the 4 contiguous volatility blocks of the
real-data regime family, with the cost config forwarded to both the candidate
mapping and the matched coin-flip null (`noise_benchmark` under the same cost
config, seed 42). A cell is an EDGE under the same rule as the lookback sweep:
REGIME_STABLE verdict with uniformly positive segment medians. The zero-cost
cells must reproduce `momentum_lookback_sweep_results.json` exactly
(cross-consistency gate).

Classification (fixed before execution):
  Per asset, the cost-survival multiplier is the largest grid multiplier at
  which the asset still shows an EDGE at >= 2 lookbacks (the same >=2-of-3
  robustness rule as the lookback sweep).
  - COST_ROBUST    : zero-cost ROBUST assets that remain ROBUST at 4x_realistic
  - COST_SENSITIVE : zero-cost ROBUST assets that stay ROBUST at realistic but
                     lose the edge at 2x or 4x
  - COST_FRAGILE   : zero-cost ROBUST assets that lose the edge already at
                     realistic costs
  Universe-level counts are reported for all three categories plus genes of
  assets never ROBUST even at zero cost. The primary question is answered by
  whether any zero-cost ROBUST asset remains COST_ROBUST.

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
BASELINE_ARTIFACT = ARTIFACT_DIR / "momentum_lookback_sweep_results.json"

# Predeclared cost grid: (label, multiplier, cfg kwargs). The base parameters
# are the repository's canonical realistic cost model.
_BASE_COST = dict(
    commission_per_trade=2.0,
    commission_per_share=0.003,
    slippage_cents=2.0,
    slippage_proportional=0.0005,
)
COST_GRID = (
    ("zero", 0.0, {}),
    ("realistic", 1.0, dict(_BASE_COST)),
    ("2x_realistic", 2.0, {k: v * 2.0 for k, v in _BASE_COST.items()}),
    ("4x_realistic", 4.0, {k: v * 4.0 for k, v in _BASE_COST.items()}),
)


def cost_cfg(label: str, kwargs: dict) -> bt.BacktestConfig:
    return bt.BacktestConfig(initial_capital=1e6, **kwargs)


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


def cell_edge(sr):
    """EDGE if REGIME_STABLE with uniformly positive medians (lookback-sweep rule)."""
    if sr["verdict"] == "REGIME_STABLE" and all(m > 0 for m in sr["medians"]):
        return "EDGE"
    if sr["verdict"] == "REGIME_STABLE_LOSS":
        return "LOSS"
    return "NO_EDGE"


def classify(asset_profiles):
    """Apply the predeclared classification rule.

    asset_profiles: ticker -> cost label -> lookback str -> segment_result.
    Returns per-asset classification and universe counts.
    """
    per_asset = {}
    counts = {"COST_ROBUST": 0, "COST_SENSITIVE": 0, "COST_FRAGILE": 0,
              "NEVER_ROBUST": 0}
    max_mult = {label: mult for label, mult, _ in COST_GRID}
    for ticker, cost_profiles in asset_profiles.items():
        # edge count per cost level across lookbacks
        edges_by_cost = {}
        for label, _, _ in COST_GRID:
            edges = sum(
                1 for lb in LOOKBACKS
                if cell_edge(cost_profiles[label][str(lb)]) == "EDGE"
            )
            edges_by_cost[label] = edges
        robust_levels = [label for label, _, _ in COST_GRID
                         if edges_by_cost[label] >= 2]
        if "zero" not in robust_levels:
            cls = "NEVER_ROBUST"
            survival = None
        else:
            survival = max(max_mult[l] for l in robust_levels)
            if "4x_realistic" in robust_levels:
                cls = "COST_ROBUST"
            elif "realistic" in robust_levels:
                cls = "COST_SENSITIVE"
            else:
                cls = "COST_FRAGILE"
        counts[cls] += 1
        per_asset[ticker] = dict(
            edges_by_cost=edges_by_cost,
            robust_levels=robust_levels,
            survival_multiplier=survival,
            classification=cls,
        )
    return per_asset, counts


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
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "research" / "data"))
    from importlib import import_module
    pf = import_module("preflight")
    rc = pf.main()
    if rc != 0:
        print("PREFLIGHT FAILED; aborting real-data run.")
        sys.exit(1)

    print("\n=== 3. Leakage review per asset (lookback=5 reference, realistic costs) ===")
    target = ["AMZN", "JPM"]
    tickers = {}
    for ticker in target:
        bars, dates = bt.load_ticker(ticker)
        tickers[ticker] = bars
        closes = bars.closes_array()
        signals = bt.momentum_signals(closes, lookback=5)
        bt.check_signal_integrity(signals, [b.date for b in bars], warmup=0)
        res = bt.run_bars(list(bars), signals, cost_cfg("realistic", dict(_BASE_COST)))
        bt.check_equity_matches_fills(res.equity_curve, res.trades, closes, 1e6)
        total_return = (res.equity_curve[-1] - 1e6) / 1e6
        print(f"  {ticker}: {bars.n_bars} bars, momentum signals {len(signals)}, "
              f"leakage [PASS], total_return {total_return:+.3f}")
    print("  no-look-ahead: momentum sign at bar t uses closes[:t] only; "
          "neutral bars before the lookback window carry the equity forward.")

    print("\n=== 4. Momentum cost-sensitivity sweep (lookbacks 3/5/10 x cost grid) ===")
    print("  Params: walk-forward per segment train={}d / test={}d / "
          "warmup={}d / overlap={}d, min {} bars/segment, "
          "4 contiguous volatility blocks, each cell vs a matched coin-flip "
          "null under the SAME cost config\n".format(
              TRAIN, TEST, WARM, OVERLAP, MIN_SEGMENT_BARS))
    print("  Cost grid (predeclared): " + ", ".join(
        f"{label} x{mult:g}" for label, mult, _ in COST_GRID))

    all_tickers = {}
    for entry in manifest["entries"]:
        ticker = entry["ticker"]
        all_tickers[ticker] = bt.load_ticker(ticker)[0]
    ticker_order = list(all_tickers.keys())

    # cost_results[cost_label][lookback][ticker] -> segment_result
    cost_results = {}
    for label, mult, kwargs in COST_GRID:
        cfg = cost_cfg(label, kwargs)
        cost_results[label] = {
            lb: {t: segment_result(t, all_tickers[t], lb, cfg) for t in ticker_order}
            for lb in LOOKBACKS
        }
        print(f"  [{label}] done")
    print("")

    # Per-asset profiles for classification: ticker -> cost -> lookback -> result
    profiles = {
        t: {label: {str(lb): cost_results[label][lb][t] for lb in LOOKBACKS}
            for label, _, _ in COST_GRID}
        for t in ticker_order
    }
    classification, univ_counts = classify(profiles)

    # Cross-consistency gate: zero-cost cells must reproduce the admitted
    # lookback-sweep artifact exactly.
    with open(BASELINE_ARTIFACT) as f:
        baseline = json.load(f)
    gate_ok = True
    for ticker in ticker_order:
        for lb in LOOKBACKS:
            got = cost_results["zero"][lb][ticker]
            pub = baseline["per_asset"][ticker][str(lb)]
            if (got["medians"] != pub["medians"]
                    or got["null_medians"] != pub["null_medians"]
                    or got["verdict"] != pub["verdict"]):
                gate_ok = False
                print(f"  ZERO-COST MISMATCH {ticker} lookback={lb}: "
                      f"{got['medians']} vs {pub['medians']}; "
                      f"{got['null_medians']} vs {pub['null_medians']}; "
                      f"{got['verdict']} vs {pub['verdict']}")
    print("cross-consistency (zero cost vs momentum_lookback_sweep_results.json): "
          "{}".format("MATCH" if gate_ok else "MISMATCH"))
    assert gate_ok, "zero-cost cells do not reproduce the admitted baseline artifact"

    print("\n  Universe classification counts: {}".format(univ_counts))
    print("  Per-asset classification:")
    for ticker in ticker_order:
        c = classification[ticker]
        print("    {:6s} edges_by_cost={} robust_levels={} survival={} -> {}".format(
            ticker, c["edges_by_cost"], c["robust_levels"],
            c["survival_multiplier"], c["classification"]))
    print("")

    # Determinism: rerun the AMZN/JPM subset at realistic costs and assert
    # identical output.
    cfg_r = cost_cfg("realistic", dict(_BASE_COST))
    res2 = {
        lb: {t: segment_result(t, tickers[t], lb, cfg_r) for t in target}
        for lb in LOOKBACKS
    }
    out1 = json.dumps({lb: {t: cost_results["realistic"][lb][t] for t in target}
                       for lb in LOOKBACKS}, sort_keys=True)
    out2 = json.dumps(res2, sort_keys=True)
    print("determinism (AMZN/JPM, realistic): r1 == r2: {}".format(out1 == out2))
    assert out1 == out2, "non-deterministic output"

    artifact = dict(
        dataset_id=DATASET_ID,
        seed=SEED,
        lookbacks=list(LOOKBACKS),
        train=TRAIN, test=TEST, warmup=WARM, overlap=OVERLAP,
        window=WINDOW, n_blocks=N_BLOCKS, min_segment_bars=MIN_SEGMENT_BARS,
        cost_grid=[
            dict(label=label, multiplier=mult, kwargs=kwargs)
            for label, mult, kwargs in COST_GRID
        ],
        per_asset={
            t: {label: {str(lb): profiles[t][label][str(lb)] for lb in LOOKBACKS}
                for label, _, _ in COST_GRID}
            for t in ticker_order
        },
        classification=classification,
        universe=dict(
            counts=univ_counts,
            ticker_order=ticker_order,
        ),
        zero_cost_cross_consistency="MATCH",
    )
    with open(ARTIFACT_PATH, "w") as f:
        json.dump(artifact, f, indent=2, sort_keys=True)
    print("artifact written to: {}".format(ARTIFACT_PATH))
    print("NOTE: research/simulation only. No live trading or production "
          "execution. Momentum cost-sensitivity sweep: exploratory simulation.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
