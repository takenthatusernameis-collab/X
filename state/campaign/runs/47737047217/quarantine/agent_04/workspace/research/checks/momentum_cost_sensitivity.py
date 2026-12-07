"""Real-data transaction-cost sensitivity of the short-horizon momentum edge.

Background: short-horizon momentum (long the previous N-day return, hold 1 day,
daily rebalance) was admitted as candidate positive evidence (activation
37318950814; lookback-sweep verification 37361000967) with a REGIME_STABLE
positive edge in 7/10 of the collected universe. The remaining decision-relevant
qualification is execution-cost robustness: a 1-day-hold, daily-rebalanced rule
turns over the book every bar, so transaction costs are a first-order concern.

This check runs a *predeclared* cost grid (declared before any result is seen,
not tuned to OOS) through the same walk-forward regime-stability gate and matched
coin-flip null used by `research/checks/momentum.py`:

  cost levels (BacktestConfig, the repository's existing realistic cost model):
    C0 zero_cost   : commission_per_trade=0, commission_per_share=0,
                     slippage_cents=0, slippage_proportional=0
    C1 realistic   : commission_per_trade=2.0, commission_per_share=0.003,
                     slippage_cents=2.0, slippage_proportional=0.0005
    C2 conservative: commission_per_trade=5.0, commission_per_share=0.005,
                     slippage_cents=5.0, slippage_proportional=0.0010 (10 bps)

  lookbacks: 3, 5, 10 (the same bounded set as the lookback sweep)

For each (cost level, lookback, ticker) momentum is walk-forward validated
(train=252d/test=84d/warmup=60d/overlap=60d) inside each of the 4 contiguous
volatility blocks of the real-data regime family. The per-segment median log
return is compared against a coin-flip sign null run on the same segments under
the *same* cost config, so the null carries the identical cost drag. A cost level
is COST_ROBUST for an asset if it shows a uniformly-positive REGIME_STABLE edge
at >= 2 of the 3 lookbacks; the edge is COST_FRAGILE if the zero-cost edge
disappears (no positive REGIME_STABLE edge at any lookback) once costs are
applied.

Determinism is asserted via an internal independent recomputation of the AMZN/JPM
subset. Research / simulation only. No live trading or production execution.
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

# Predeclared cost grid (fixed before execution; the repository's existing
# realistic cost model is C1, matching examples/ma_crossover_real_data.py).
COST_LEVELS = {
    "C0_zero_cost": dict(
        commission_per_trade=0.0, commission_per_share=0.0,
        slippage_cents=0.0, slippage_proportional=0.0,
    ),
    "C1_realistic": dict(
        commission_per_trade=2.0, commission_per_share=0.003,
        slippage_cents=2.0, slippage_proportional=0.0005,
    ),
    "C2_conservative": dict(
        commission_per_trade=5.0, commission_per_share=0.005,
        slippage_cents=5.0, slippage_proportional=0.0010,
    ),
}
COST_ORDER = ["C0_zero_cost", "C1_realistic", "C2_conservative"]


def make_cfg(cost_name):
    """BacktestConfig for a named cost level (warmup applied per fold)."""
    c = COST_LEVELS[cost_name]
    return bt.BacktestConfig(
        initial_capital=1e6,
        warmup_periods=WARM,
        commission_per_trade=c["commission_per_trade"],
        commission_per_share=c["commission_per_share"],
        slippage_cents=c["slippage_cents"],
        slippage_proportional=c["slippage_proportional"],
    )


def segment_result(ticker, bars, lookback, cost_name):
    """Walk-forward regime-stability result for one ticker/lookback/cost level."""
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
        cfg=make_cfg(cost_name),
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
    """EDGE if uniformly-positive REGIME_STABLE; LOSS if REGIME_STABLE_LOSS."""
    if sr["verdict"] == "REGIME_STABLE" and all(m > 0 for m in sr["medians"]):
        return "EDGE"
    if sr["verdict"] == "REGIME_STABLE_LOSS":
        return "LOSS"
    return "NO_EDGE"


def robustness_verdict(lookback_results):
    """COST_ROBUST if a positive REGIME_STABLE edge at >= 2 lookbacks.

    COST_FRAGILE if no lookback shows a positive REGIME_STABLE edge (the edge
    did not survive costs at any lookback).
    """
    counts = {"EDGE": 0, "LOSS": 0, "NO_EDGE": 0}
    for lb in LOOKBACKS:
        counts[lookback_verdict(lookback_results[str(lb)])] += 1
    if counts["EDGE"] >= 2:
        return "COST_ROBUST", counts
    return "COST_FRAGILE", counts


def main() -> int:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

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
          "neutral bars before the lookback window carry the equity forward.")

    print("\n=== 4. Cost-sensitivity grid (predeclared) ===")
    print("  Cost levels (repository's existing realistic cost model = C1):")
    for name in COST_ORDER:
        c = COST_LEVELS[name]
        print("    {:16s} commission/trade={:.1f} commission/share={:.3f} "
              "slippage_cents={:.1f} slippage_prop={:.4f}".format(
                  name, c["commission_per_trade"], c["commission_per_share"],
                  c["slippage_cents"], c["slippage_proportional"]))
    print("  Lookbacks: {} | walk-forward per segment train={}d / test={}d / "
          "warmup={}d / overlap={}d, min {} bars/segment, "
          "4 contiguous volatility blocks, matched coin-flip null under the "
          "same cost config\n".format(
              list(LOOKBACKS), TRAIN, TEST, WARM, OVERLAP, MIN_SEGMENT_BARS))

    all_tickers = {}
    for entry in manifest["entries"]:
        ticker = entry["ticker"]
        all_tickers[ticker] = bt.load_ticker(ticker)[0]
    ticker_order = list(all_tickers.keys())

    # Results indexed [cost][lookback][ticker].
    results = {
        cost: {lb: {t: segment_result(t, all_tickers[t], lb, cost)
                    for t in ticker_order}
               for lb in LOOKBACKS}
        for cost in COST_ORDER
    }

    # Per-asset, per-cost robustness verdicts + lookback medians/nulls.
    per_asset = {}
    robustness_counts = {cost: {"COST_ROBUST": 0, "COST_FRAGILE": 0}
                         for cost in COST_ORDER}
    for ticker in ticker_order:
        per_asset[ticker] = {}
        for cost in COST_ORDER:
            profile = {str(lb): results[cost][lb][ticker] for lb in LOOKBACKS}
            v, counts = robustness_verdict(
                {str(lb): profile[str(lb)] for lb in LOOKBACKS})
            robustness_counts[cost][v] += 1
            profile["edge_counts"] = counts
            profile["robustness_verdict"] = v
            profile["lookback_medians"] = {
                str(lb): profile[str(lb)]["medians"] for lb in LOOKBACKS}
            profile["lookback_null_medians"] = {
                str(lb): profile[str(lb)]["null_medians"] for lb in LOOKBACKS}
            per_asset[ticker][cost] = profile

    print("  Per-cost robustness verdict counts across the 10-asset universe:")
    for cost in COST_ORDER:
        rc_ = robustness_counts[cost]
        print("    {:16s} COST_ROBUST={} (>=2 lookbacks positive edge) | "
              "COST_FRAGILE={}".format(
                  cost, rc_["COST_ROBUST"], rc_["COST_FRAGILE"]))
    print("")

    # Per-asset detail: zero-cost vs realistic vs conservative robustness.
    print("  Per-asset robustness (C0 / C1 / C2) with C0 lookback medians:")
    for ticker in ticker_order:
        c0 = per_asset[ticker]["C0_zero_cost"]
        med0 = ", ".join(
            "{}:{:6.3f}".format(lb, c0[str(lb)]["medians"][0])
            for lb in LOOKBACKS
        )
        rob = " / ".join(
            per_asset[ticker][cost]["robustness_verdict"] for cost in COST_ORDER)
        print("    {:6s} C0_medians={:<34s} rob(C0/C1/C2)={}".format(
            ticker, med0, rob))
    print("")

    # Determinism: rerun the target subset under the realistic cost and assert
    # identical output.
    res2 = {lb: {t: segment_result(t, tickers[t], lb, "C1_realistic")
                 for t in target}
            for lb in LOOKBACKS}
    out1 = json.dumps({lb: {t: results["C1_realistic"][lb][t] for t in target}
                       for lb in LOOKBACKS}, sort_keys=True)
    out2 = json.dumps(res2, sort_keys=True)
    print("determinism: r1 == r2: {}".format(out1 == out2))
    assert out1 == out2, "non-deterministic output"

    artifact = dict(
        dataset_id=DATASET_ID,
        seed=SEED,
        lookbacks=list(LOOKBACKS),
        cost_order=COST_ORDER,
        cost_levels=COST_LEVELS,
        train=TRAIN, test=TEST, warmup=WARM, overlap=OVERLAP,
        window=WINDOW, n_blocks=N_BLOCKS, min_segment_bars=MIN_SEGMENT_BARS,
        per_asset=per_asset,
        universe=dict(
            robustness_counts=robustness_counts,
            ticker_order=ticker_order,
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