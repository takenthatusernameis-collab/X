"""Real-data transaction-cost sensitivity of the short-horizon momentum edge.

Objective (focused task R-001, campaign slot 02): run a bounded cost-sensitivity
check for lookback 3 / 5 / 10 momentum under the repository's existing realistic
cost model and a matched (cost-paying) coin-flip null, and classify cost
robustness on the collected 10-asset universe.

Background: short-horizon per-asset momentum (long the previous N-day return,
hold 1 day, daily rebalance) was ADMITTED AS CANDIDATE POSITIVE EVIDENCE
(`research/checks/momentum.py`, activation 37318950814) and shown lookback-robust
on real data at zero cost (`research/checks/momentum_lookback_sweep.py`,
activation 37361000967: 6/10 assets ROBUST at >= 2 lookbacks). The remaining
decision-relevant qualification is execution-cost robustness: momentum is a
high-turnover, daily-rebalanced bet, so a realistic per-trade + per-share
commission and slippage model can materially erode a small per-bar edge.

Design (fixed a-priori, NOT tuned to cost outcomes):
  * Universe: the existing 10 collected tickers (unchanged).
  * Signal: ``bt.momentum_signals`` (unchanged), lookbacks {3, 5, 10}.
  * Gate: the existing ``bt.stress_segments`` regime-stability gate over the 4
    contiguous volatility blocks, walk-forward train=252d/test=84d/warmup=60d/
    overlap=60d, min 400 bars/segment (identical to the zero-cost lookback
    sweep).
  * Cost grid (predeclared, bounded): three levels applied identically to the
    candidate and to the coin-flip null inside ``stress_segments`` (matched
    null) --
        zero      : BacktestConfig defaults (no commission/slippage)
        realistic : the repository's existing realistic model
                    (commission_per_trade=2.0, commission_per_share=0.003,
                     slippage_cents=2.0, slippage_proportional=0.0005) --
                    the exact model used by examples/ma_crossover_real_data.py
        stress2x  : 2x the realistic model (a conservative stress case)
  * Classification (per asset, a-priori rule mirroring the lookback sweep):
        edge_lookbacks(cost) = #lookbacks in {3,5,10} whose per-segment
            verdict is REGIME_STABLE with uniformly positive medians.
        COST_ROBUST : edge_lookbacks(realistic) >= 2
        COST_FRAGILE: edge_lookbacks(zero) >= 2 and edge_lookbacks(realistic) < 2
        NO_EDGE     : edge_lookbacks(zero) < 2 (no robust zero-cost edge to
                      degrade; cost robustness is not applicable)
    The candidate is admitted as cost-robust evidence only if the universe shows
    COST_ROBUST assets under the realistic model; otherwise the cost
    qualification is recorded as a (partial or full) negative result.

A-priori falsification prediction (stated BEFORE execution, not tuned):
  Momentum is a daily-rebalanced, always-in-position bet. Under the realistic
  cost model the per-segment candidate medians are expected to fall materially
  relative to zero cost, and the count of assets with a REGIME_STABLE positive
  edge at >= 2 lookbacks is expected to be LOWER than the zero-cost 6/10. The
  edge is expected to be at least partially cost-sensitive (some zero-cost
  ROBUST assets become COST_FRAGILE); a fully cost-fragile outcome (no
  COST_ROBUST asset under realistic costs) is also consistent with the
  high-turnover design. Either outcome is a durable negative/qualifying result.

Out of scope (respected): no signal-rule tuning after seeing cost results, no
universe expansion, no leverage.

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

# Predeclared bounded cost grid. Each level is applied identically to the
# candidate and to the coin-flip null (matched null) via stress_segments(cfg=).
COST_LEVELS = {
    "zero": {},
    "realistic": dict(
        commission_per_trade=2.0,
        commission_per_share=0.003,
        slippage_cents=2.0,
        slippage_proportional=0.0005,
    ),
    "stress2x": dict(
        commission_per_trade=4.0,
        commission_per_share=0.006,
        slippage_cents=4.0,
        slippage_proportional=0.001,
    ),
}

ARTIFACT_DIR = Path.cwd() / "state" / "check_artifacts"
ARTIFACT_PATH = ARTIFACT_DIR / "momentum_cost_sensitivity_results.json"


def make_cfg(cost_kwargs):
    """BacktestConfig for one cost level (warmup enforced per fold by walk_forward)."""
    return bt.BacktestConfig(initial_capital=1e6, **cost_kwargs)


def segment_result(bars, lookback, cfg):
    """One ticker / one lookback / one cost level through the regime gate."""
    closes = bars.closes_array()
    labels = bt.volatility_blocks(closes, n_blocks=N_BLOCKS, window=WINDOW)
    seg_fn = bt.segment_fn_from_labels(labels)
    sig = bt.momentum_signals(closes, lookback=lookback)
    if len(sig) != len(closes):
        raise ValueError(f"signals {len(sig)} != bars {len(closes)}")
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
    """EDGE only for a REGIME_STABLE verdict with uniformly positive medians."""
    if sr["verdict"] == "REGIME_STABLE" and all(m > 0 for m in sr["medians"]):
        return "EDGE"
    if sr["verdict"] == "REGIME_STABLE_LOSS":
        return "LOSS"
    return "NO_EDGE"


def edge_lookback_count(cost_profile):
    return sum(1 for lb in LOOKBACKS if lookback_verdict(cost_profile[str(lb)]) == "EDGE")


def classify_cost(edge_zero, edge_real):
    if edge_real >= 2:
        return "COST_ROBUST"
    if edge_zero >= 2:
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

    print("\n=== 4. Cost grid x lookback sweep across collected universe ===")
    print("  Cost levels (applied to candidate AND matched coin-flip null):")
    for name, kw in COST_LEVELS.items():
        print(f"    {name:10s}: {kw if kw else 'BacktestConfig defaults (no cost)'}")
    print("  Lookbacks: {} | walk-forward train={}d/test={}d/warmup={}d/"
          "overlap={}d, min {} bars/segment, 4 volatility blocks\n".format(
              list(LOOKBACKS), TRAIN, TEST, WARM, OVERLAP, MIN_SEGMENT_BARS))

    all_tickers = {}
    for entry in manifest["entries"]:
        ticker = entry["ticker"]
        all_tickers[ticker] = bt.load_ticker(ticker)[0]
    ticker_order = list(all_tickers.keys())

    cfgs = {name: make_cfg(kw) for name, kw in COST_LEVELS.items()}

    # per_asset[ticker][cost][lookback] = segment_result dict
    per_asset = {}
    class_counts = {"COST_ROBUST": 0, "COST_FRAGILE": 0, "NO_EDGE": 0}
    real_edge_hist = {}
    for ticker in ticker_order:
        bars = all_tickers[ticker]
        profile = {}
        for cost in COST_LEVELS:
            profile[cost] = {str(lb): segment_result(bars, lb, cfgs[cost]) for lb in LOOKBACKS}
        edge_zero = edge_lookback_count(profile["zero"])
        edge_real = edge_lookback_count(profile["realistic"])
        edge_stress = edge_lookback_count(profile["stress2x"])
        cls = classify_cost(edge_zero, edge_real)
        class_counts[cls] += 1
        real_edge_hist[edge_real] = real_edge_hist.get(edge_real, 0) + 1
        profile["edge_counts"] = {
            "zero": edge_zero, "realistic": edge_real, "stress2x": edge_stress,
        }
        profile["cost_class"] = cls
        per_asset[ticker] = profile

    print("  Per-asset cost classification (edge = REGIME_STABLE positive at a lookback):")
    for ticker in ticker_order:
        p = per_asset[ticker]
        ec = p["edge_counts"]
        # lookback-5 candidate medians across cost levels for a concrete drag view
        m5 = {c: p[c]["5"]["medians"] for c in COST_LEVELS}
        print("    {:6s} class={:<11s} edge(zero/real/stress)={}/{}/{}  "
              "lb5 medians zero={} real={} stress={}".format(
                  ticker, p["cost_class"], ec["zero"], ec["realistic"], ec["stress2x"],
                  m5["zero"], m5["realistic"], m5["stress2x"]))
    print("")
    print("  Cost-class counts: {}".format(class_counts))
    print("  Realistic edge-lookback histogram: {}".format(real_edge_hist))
    print("")

    # Determinism: rerun the target subset at realistic cost and compare.
    res2 = {t: {str(lb): segment_result(tickers[t], lb, cfgs["realistic"]) for lb in LOOKBACKS}
            for t in target}
    out1 = json.dumps({t: per_asset[t]["realistic"] for t in target}, sort_keys=True)
    # per_asset realistic holds extra keys only at top level, not per-lookback; compare lookbacks
    out1 = json.dumps({t: {str(lb): per_asset[t]["realistic"][str(lb)] for lb in LOOKBACKS}
                       for t in target}, sort_keys=True)
    out2 = json.dumps(res2, sort_keys=True)
    print("determinism: r1 == r2 (realistic, AMZN/JPM): {}".format(out1 == out2))
    assert out1 == out2, "non-deterministic output"

    universe = dict(
        cost_class_counts=class_counts,
        realistic_edge_hist=real_edge_hist,
        ticker_order=ticker_order,
        per_asset=dict(
            (t, dict(
                cost_class=per_asset[t]["cost_class"],
                edge_counts=per_asset[t]["edge_counts"],
                medians_by_cost_lookback={
                    c: {str(lb): per_asset[t][c][str(lb)]["medians"] for lb in LOOKBACKS}
                    for c in COST_LEVELS
                },
                null_medians_by_cost_lookback={
                    c: {str(lb): per_asset[t][c][str(lb)]["null_medians"] for lb in LOOKBACKS}
                    for c in COST_LEVELS
                },
                verdicts_by_cost_lookback={
                    c: {str(lb): per_asset[t][c][str(lb)]["verdict"] for lb in LOOKBACKS}
                    for c in COST_LEVELS
                },
            ))
            for t in ticker_order
        ),
    )

    artifact = dict(
        dataset_id=DATASET_ID,
        seed=SEED,
        lookbacks=list(LOOKBACKS),
        cost_levels={name: kw for name, kw in COST_LEVELS.items()},
        train=TRAIN, test=TEST, warmup=WARM, overlap=OVERLAP,
        window=WINDOW, n_blocks=N_BLOCKS, min_segment_bars=MIN_SEGMENT_BARS,
        per_asset=per_asset,
        universe=universe,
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