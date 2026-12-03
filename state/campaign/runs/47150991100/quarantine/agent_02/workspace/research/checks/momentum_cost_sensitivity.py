"""Real-data transaction-cost sensitivity of the short-horizon momentum edge.

Objective (focused task R-001): decide whether the candidate positive momentum
evidence (admitted at lookback 5 in `research/checks/momentum.py`, activation
37318950814, and shown lookback-robust 3/5/10 in
`research/checks/momentum_lookback_sweep.py`, activation 37361000967) survives
conservative transaction-cost stress on the collected real-data universe.

The existing momentum checks run at ZERO cost (`cfg=BacktestConfig()`). This
check re-runs the identical signal / walk-forward / regime-stability / matched
coin-flip-null machinery under the repository's existing realistic cost model
(the one used in `examples/volatility_regime_filter.py` and
`examples/ma_crossover_real_data.py`):

    commission_per_trade = 2.0
    commission_per_share = 0.003
    slippage_cents       = 2.0
    slippage_proportional = 0.0005   (5 bps)

Predeclared, fixed a-priori (NOT tuned to results):
  * universe      : the existing 10 collected tickers.
  * lookbacks     : {3, 5, 10} (same grid as the lookback-sweep cell).
  * cost levels   : {zero (reference), realistic} -- the minimal sensitivity
                    pair; the realistic level is the decision-relevant stress.
  * walk-forward  : train=252 / test=84 / warmup=60 / overlap=60,
                    4 contiguous volatility blocks, min 400 bars/segment.
  * matched null  : the framework coin-flip null run under the SAME cost cfg,
                    so the candidate is judged against a null that pays the
                    same costs (turnover-matched).

Cost-robustness classification (predeclared), per asset, using the same
"edge" definition as the lookback sweep (EDGE = REGIME_STABLE verdict with
uniformly positive segment medians):
  * COST_ROBUST     : zero-cost edge at >= 2 lookbacks AND realistic-cost edge
                      at >= 2 lookbacks (the edge survives costs).
  * COST_ERODED     : zero-cost edge at >= 2 lookbacks but realistic-cost edge
                      at < 2 lookbacks (costs destroy the robust edge).
  * NO_ROBUST_EDGE  : fewer than 2 zero-cost edges (no robust edge to erode).

The zero-cost columns are an independent rerun of the lookback-sweep cell and
must reproduce `momentum_lookback_sweep_results.json` exactly (cross-consistency
gate), which validates that the only thing changed here is the cost model.

Determinism is asserted via an internal independent recomputation of the
AMZN/JPM realistic-cost subset.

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

# Repository's existing realistic cost model (examples/volatility_regime_filter.py,
# examples/ma_crossover_real_data.py). Kept identical so the stress is comparable.
REALISTIC_COST = dict(
    commission_per_trade=2.0,
    commission_per_share=0.003,
    slippage_cents=2.0,
    slippage_proportional=0.0005,
)

ZERO_CFG = bt.BacktestConfig(initial_capital=1e6)
REALISTIC_CFG = bt.BacktestConfig(initial_capital=1e6, **REALISTIC_COST)
COST_CFGS = {"zero": ZERO_CFG, "realistic": REALISTIC_CFG}

ARTIFACT_DIR = Path.cwd() / "state" / "check_artifacts"
ARTIFACT_PATH = ARTIFACT_DIR / "momentum_cost_sensitivity_results.json"
LOOKBACK_ARTIFACT = ARTIFACT_DIR / "momentum_lookback_sweep_results.json"


def universe_summary(tickers, lookback, cfg):
    """Regime-stability summary across the universe for one lookback and cost."""
    return bt.stress_segments_across_tickers(
        tickers=tickers,
        signals_fn=lambda c, **kw: bt.momentum_signals(c, lookback=lookback),
        regime_labels_fn=lambda c: bt.volatility_blocks(c, n_blocks=N_BLOCKS, window=WINDOW),
        baseline=(("lookback", lookback),),
        param_grid=[{"lookback": lookback}],
        train_window=TRAIN,
        test_window=TEST,
        warmup=WARM,
        overlap_window=OVERLAP,
        cfg=cfg,
        periods_per_year=252,
        min_segment_bars=MIN_SEGMENT_BARS,
    )


def scenario_view(res):
    """Compact per-segment view of one asset's RegimeStressResult."""
    return dict(
        segments=[s.name for s in res.scenarios],
        medians=[round(s.baseline_median_log_return, 3) for s in res.scenarios],
        null_medians=[round(s.noise_median_log_return, 3) for s in res.scenarios],
        candidate_dispersion=round(res.candidate_dispersion, 3),
        null_dispersion=round(res.null_dispersion, 3),
        n_folds=res.n_folds,
        verdict=res.overall_verdict,
    )


def edge_or_not(verdict, medians):
    """EDGE / LOSS / NO_EDGE for one lookback's scenario result (predeclared)."""
    if verdict == "REGIME_STABLE" and all(m > 0 for m in medians):
        return "EDGE"
    if verdict == "REGIME_STABLE_LOSS":
        return "LOSS"
    return "NO_EDGE"


def edge_count(per_lookback):
    counts = {"EDGE": 0, "LOSS": 0, "NO_EDGE": 0}
    for lb in LOOKBACKS:
        counts[edge_or_not(per_lookback[str(lb)]["verdict"],
                           per_lookback[str(lb)]["medians"])] += 1
    return counts


def cost_robustness(zero_ec, realistic_ec):
    """Predeclared cost-robustness classification from edge counts."""
    if zero_ec >= 2 and realistic_ec >= 2:
        return "COST_ROBUST"
    if zero_ec >= 2 and realistic_ec < 2:
        return "COST_ERODED"
    return "NO_ROBUST_EDGE"


def mean_cost_drag(ticker, results):
    """Mean (realistic_median - zero_median) across lookbacks and segments.

    Computed from the UNROUNDED per-segment medians so a near-zero drag is a
    real measurement rather than a 3-decimal rounding artifact. A negative
    number is the average per-segment log-return lost to costs.
    """
    diffs = []
    for lb in LOOKBACKS:
        z = results["zero"][lb].assets[ticker].scenarios
        r = results["realistic"][lb].assets[ticker].scenarios
        for zs, rs in zip(z, r):
            diffs.append(rs.baseline_median_log_return - zs.baseline_median_log_return)
    return float(np.mean(diffs)) if diffs else 0.0


def main() -> int:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest()
    assert manifest["dataset_id"] == DATASET_ID, manifest["dataset_id"]

    print("=== 1. Manifest integrity ===")
    for entry in manifest["entries"]:
        actual = sha256_file(Path(entry["location"]))
        print(f"  {entry['ticker']}: {'OK' if actual == entry['checksum_sha256'] else 'MISMATCH'}")
    print(f"  dataset: {manifest['dataset_id']} | collection: {manifest['collection_date']} "
          f"| universe: {len(manifest['universe'])}")

    print("\n=== 2. Data preflight (research/data/preflight.py) ===")
    sys.path.insert(0, str(Path.cwd() / "research" / "data"))
    from importlib import import_module
    pf = import_module("preflight")
    rc = pf.main()
    if rc != 0:
        print("PREFLIGHT FAILED; aborting real-data run.")
        sys.exit(1)

    print("\n=== 3. Leakage review per asset (realistic-cost reference run) ===")
    target = ["AMZN", "JPM"]
    tickers = {}
    for ticker in target:
        bars, dates = bt.load_ticker(ticker)
        tickers[ticker] = bars
        closes = bars.closes_array()
        signals = bt.momentum_signals(closes, lookback=5)
        bt.check_signal_integrity(signals, [b.date for b in bars], warmup=0)
        res = bt.run_bars(list(bars), signals, REALISTIC_CFG)
        bt.check_equity_matches_fills(res.equity_curve, res.trades, closes, 1e6)
        total_return = (res.equity_curve[-1] - 1e6) / 1e6
        print(f"  {ticker}: {bars.n_bars} bars, momentum signals {len(signals)}, "
              f"leakage [PASS], realistic-cost total_return {total_return:+.3f}")
    print("  no-look-ahead: momentum sign at bar t uses closes[:t] only; "
          "costs are charged on fills at close + slippage, never on future bars.")

    print("\n=== 4. Cost grid (lookback 3/5/10 x cost {zero, realistic}) ===")
    print("  realistic cost model: " + json.dumps(REALISTIC_COST, sort_keys=True))
    print("  walk-forward train={}/test={}/warmup={}/overlap={}, {} volatility "
          "blocks, matched coin-flip null under the same cost cfg\n".format(
              TRAIN, TEST, WARM, OVERLAP, N_BLOCKS))

    all_tickers = {}
    for entry in manifest["entries"]:
        ticker = entry["ticker"]
        all_tickers[ticker] = bt.load_ticker(ticker)[0]
    ticker_order = list(all_tickers.keys())

    # results[cost][lookback] = RegimeUniverseSummary
    results = {}
    for cost_name, cfg in COST_CFGS.items():
        results[cost_name] = {}
        for lb in LOOKBACKS:
            results[cost_name][lb] = universe_summary(all_tickers, lb, cfg)

    # Build per-asset profiles.
    per_asset = {}
    counts = {"COST_ROBUST": 0, "COST_ERODED": 0, "NO_ROBUST_EDGE": 0}
    for ticker in ticker_order:
        zero_prof = {str(lb): scenario_view(results["zero"][lb].assets[ticker])
                     for lb in LOOKBACKS}
        real_prof = {str(lb): scenario_view(results["realistic"][lb].assets[ticker])
                     for lb in LOOKBACKS}
        zc = edge_count(zero_prof)
        rc_ = edge_count(real_prof)
        rob = cost_robustness(zc["EDGE"], rc_["EDGE"])
        counts[rob] += 1
        per_asset[ticker] = dict(
            zero=zero_prof,
            realistic=real_prof,
            edge_counts=dict(zero=zc, realistic=rc_),
            zero_edge_count=zc["EDGE"],
            realistic_edge_count=rc_["EDGE"],
            cost_robustness=rob,
            mean_cost_drag=round(mean_cost_drag(ticker, results), 6),
        )

    print("  Cost-robustness verdict counts across universe: "
          f"COST_ROBUST={counts['COST_ROBUST']} "
          f"COST_ERODED={counts['COST_ERODED']} "
          f"NO_ROBUST_EDGE={counts['NO_ROBUST_EDGE']}\n")
    print("  Per-asset cost sensitivity (zero -> realistic edge counts, drag):")
    for ticker in ticker_order:
        p = per_asset[ticker]
        zmed = {lb: p["zero"][str(lb)]["medians"][0] for lb in LOOKBACKS}
        rmed = {lb: p["realistic"][str(lb)]["medians"][0] for lb in LOOKBACKS}
        print("    {:6s} zero_ec={} real_ec={} rob={:<14s} drag={:+.6f}  "
              "med0=({:+.3f},{:+.3f},{:+.3f}) medR=({:+.3f},{:+.3f},{:+.3f})".format(
                  ticker, p["zero_edge_count"], p["realistic_edge_count"],
                  p["cost_robustness"], p["mean_cost_drag"],
                  zmed[3], zmed[5], zmed[10], rmed[3], rmed[5], rmed[10]))
    print("")

    # Cross-consistency gate: zero-cost columns must reproduce the lookback sweep.
    print("=== 5. Cross-consistency: zero-cost columns vs momentum_lookback_sweep.json ===")
    xcheck_ok = True
    if LOOKBACK_ARTIFACT.exists():
        with open(LOOKBACK_ARTIFACT) as f:
            prior = json.load(f)
        prior_lp = prior["universe"]["per_asset"]
        for ticker in ticker_order:
            for lb in LOOKBACKS:
                pub = prior_lp[ticker]["lookback_medians"][str(lb)]
                pubn = prior_lp[ticker]["lookback_null_medians"][str(lb)]
                pubv = prior_lp[ticker]["verdicts_5"] if lb == 5 else None
                cur = per_asset[ticker]["zero"][str(lb)]
                ok = (cur["medians"] == pub and cur["null_medians"] == pubn)
                if lb == 5:
                    ok = ok and (cur["verdict"] == pubv)
                if not ok:
                    xcheck_ok = False
                    print(f"  MISMATCH {ticker} lookback {lb}: "
                          f"cur med {cur['medians']} vs {pub}; "
                          f"cur null {cur['null_medians']} vs {pubn}; "
                          f"cur verdict {cur['verdict']} vs {pubv}")
        print("  zero-cost reproduction of lookback sweep: "
              + ("MATCH (all 10 tickers x 3 lookbacks)" if xcheck_ok else "MISMATCH"))
    else:
        xcheck_ok = False
        print("  lookback-sweep artifact missing; cross-consistency UNVERIFIED")
    print("")

    # Determinism: rerun AMZN/JPM realistic subset and assert identical output.
    res2 = {lb: universe_summary(tickers, lb, REALISTIC_CFG) for lb in LOOKBACKS}
    out1 = json.dumps({lb: {t: scenario_view(results["realistic"][lb].assets[t])
                            for t in target} for lb in LOOKBACKS}, sort_keys=True)
    out2 = json.dumps({lb: {t: scenario_view(res2[lb].assets[t])
                            for t in target} for lb in LOOKBACKS}, sort_keys=True)
    det_ok = out1 == out2
    print("determinism: realistic-cost r1 == r2: {}".format(det_ok))
    assert det_ok, "non-deterministic output"

    artifact = dict(
        dataset_id=DATASET_ID,
        seed=SEED,
        lookbacks=list(LOOKBACKS),
        cost_model=dict(zero=dict(commission_per_trade=0.0, commission_per_share=0.0,
                                  slippage_cents=0.0, slippage_proportional=0.0),
                        realistic=REALISTIC_COST),
        train=TRAIN, test=TEST, warmup=WARM, overlap=OVERLAP,
        window=WINDOW, n_blocks=N_BLOCKS, min_segment_bars=MIN_SEGMENT_BARS,
        per_asset=per_asset,
        universe=dict(
            cost_robustness_counts=counts,
            ticker_order=ticker_order,
            per_asset=dict(
                (t, dict(
                    zero_edge_count=per_asset[t]["zero_edge_count"],
                    realistic_edge_count=per_asset[t]["realistic_edge_count"],
                    cost_robustness=per_asset[t]["cost_robustness"],
                    mean_cost_drag=per_asset[t]["mean_cost_drag"],
                    zero_medians={str(lb): per_asset[t]["zero"][str(lb)]["medians"]
                                  for lb in LOOKBACKS},
                    realistic_medians={str(lb): per_asset[t]["realistic"][str(lb)]["medians"]
                                       for lb in LOOKBACKS},
                    zero_verdicts={str(lb): per_asset[t]["zero"][str(lb)]["verdict"]
                                   for lb in LOOKBACKS},
                    realistic_verdicts={str(lb): per_asset[t]["realistic"][str(lb)]["verdict"]
                                        for lb in LOOKBACKS},
                ))
                for t in ticker_order
            ),
        ),
        cross_consistency_zero_vs_lookback_sweep=xcheck_ok,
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