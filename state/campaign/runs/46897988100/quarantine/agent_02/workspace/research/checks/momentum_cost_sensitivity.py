"""Real-data transaction-cost sensitivity of the short-horizon momentum edge.

Objective (focused task R-001): decide whether the candidate positive momentum
evidence (lookback 3 / 5 / 10; long the previous N-day return, hold 1 day,
daily rebalance) survives conservative transaction-cost stress on the collected
10-asset universe, under the repository's EXISTING realistic cost model and a
matched coin-flip null.

Why this cell: every prior momentum check (`momentum.py`,
`momentum_lookback_sweep.py`, `momentum_longer_horizon.py`) ran with the default
`BacktestConfig(initial_capital=1e6)`, i.e. ZERO commission and ZERO slippage.
The lookback-5 edge was admitted as candidate positive evidence at 7/10 assets
REGIME_STABLE, but that admission is gross-of-cost. This check applies the same
realistic cost model the repository already uses in `examples/ma_crossover.py`,
`examples/ma_crossover_real_data.py` and `examples/volatility_regime_filter.py`:

    commission_per_trade=2.0, commission_per_share=0.003,
    slippage_cents=2.0, slippage_proportional=0.0005

and re-runs the identical walk-forward / volatility-block / matched-null
pipeline for lookbacks 3 / 5 / 10 across all 10 collected tickers. The
zero-cost reference is the durable, independently verified
`momentum_lookback_sweep_results.json` artifact (cross-consistency baseline).

Predeclared classification (fixed BEFORE running; not tuned to results):

Per (asset, lookback) cell, comparing realistic-cost candidate medians to the
zero-cost candidate medians and the realistic-cost verdict:
  SURVIVES : realistic verdict == REGIME_STABLE and every realistic median > 0.
  DEGRADED : still positive somewhere but the edge is weakened -- realistic
             verdict is not REGIME_STABLE, or some (not all) medians <= 0,
             while the zero-cost cell showed a positive edge.
  FAILS    : realistic verdict is REGIME_STABLE_LOSS or CONSISTENT_WITH_NOISE,
             or the realistic medians are uniformly negative where the
             zero-cost cell was not.

Universe headline (anchored to the 7 zero-cost REGIME_STABLE assets:
AAPL, MSFT, GOOGL, AMZN, META, NVDA, TSLA), counting SURVIVES at lookback 5:
  COST_ROBUST   : >= 6 of the 7 remain SURVIVES.
  COST_DEGRADED : 3-5 remain SURVIVES.
  COST_FRAGILE  : <= 2 remain SURVIVES.

The matched null is computed inside `stress_segments` with the SAME `cfg`
(realistic costs) as the candidate, so the null is a cost-matched coin-flip
benchmark on the same segments (framework convention: null warmup=0/overlap=0).

Determinism is asserted via an internal independent recomputation of the
AMZN/JPM subset. Research / simulation only. No live trading or production
execution.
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

# Repository's existing realistic cost model (see examples/ma_crossover*.py,
# examples/volatility_regime_filter.py). Applied to BOTH the candidate and the
# matched coin-flip null via stress_segments(cfg=...).
REALISTIC_COST = bt.BacktestConfig(
    initial_capital=1e6,
    commission_per_trade=2.0,
    commission_per_share=0.003,
    slippage_cents=2.0,
    slippage_proportional=0.0005,
)

ARTIFACT_DIR = Path.cwd() / "state" / "check_artifacts"
ARTIFACT_PATH = ARTIFACT_DIR / "momentum_cost_sensitivity_results.json"
ZERO_COST_ARTIFACT = ARTIFACT_DIR / "momentum_lookback_sweep_results.json"

# The 7 assets admitted as REGIME_STABLE positive edge at zero cost (lookback 5).
ZERO_COST_POSITIVE = ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA"]


def classify_cell(zero_medians, real_medians, real_verdict, zero_verdict):
    """Predeclared per-cell cost-robustness class (see module docstring)."""
    real_all_pos = all(m > 0 for m in real_medians)
    zero_all_pos = all(m > 0 for m in zero_medians)
    zero_had_edge = zero_verdict == "REGIME_STABLE" and (zero_all_pos or zero_verdict == "REGIME_STABLE")
    if real_verdict == "REGIME_STABLE" and real_all_pos:
        return "SURVIVES"
    if real_verdict in ("REGIME_STABLE_LOSS", "CONSISTENT_WITH_NOISE"):
        return "FAILS"
    if not real_all_pos and not zero_all_pos and real_verdict == "REGIME_DEPENDENT":
        # was already non-uniform; a regime-dependent realistic result is a fail
        return "FAILS"
    if real_all_pos:
        return "DEGRADED"
    if zero_had_edge:
        return "DEGRADED"
    return "FAILS"


def universe_headline(survives_count):
    """Predeclared universe-level class from the SURVIVES count at lookback 5."""
    if survives_count >= 6:
        return "COST_ROBUST"
    if survives_count >= 3:
        return "COST_DEGRADED"
    return "COST_FRAGILE"


def segment_result(ticker, bars, lookback):
    """Realistic-cost walk-forward regime-stability result for one ticker and
    lookback, using the framework `stress_segments` with `cfg=REALISTIC_COST`
    (candidate and matched null both carry realistic costs)."""
    closes = bars.closes_array()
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
        cfg=REALISTIC_COST,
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


def main() -> int:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest()
    assert manifest["dataset_id"] == DATASET_ID, manifest["dataset_id"]

    print("=== 1. Manifest integrity ===")
    for entry in manifest["entries"]:
        actual = sha256_file(Path(entry["location"]))
        print(f"  {entry['ticker']}: {'OK' if actual == entry['checksum_sha256'] else 'MISMATCH'}")
    print(f"  dataset: {manifest['dataset_id']} | collection: {manifest['collection_date']} | "
          f"universe: {len(manifest['universe'])}")

    print("\n=== 2. Data preflight (research/data/preflight.py) ===")
    sys.path.insert(0, str(Path.cwd() / "research" / "data"))
    from importlib import import_module
    pf = import_module("preflight")
    rc = pf.main()
    if rc != 0:
        print("PREFLIGHT FAILED; aborting real-data run.")
        sys.exit(1)

    print("\n=== 3. Leakage review per asset (lookback=5, realistic costs) ===")
    target = ["AMZN", "JPM"]
    tickers = {}
    for ticker in target:
        bars, dates = bt.load_ticker(ticker)
        tickers[ticker] = bars
        closes = bars.closes_array()
        signals = bt.momentum_signals(closes, lookback=REFERENCE_LOOKBACK)
        bt.check_signal_integrity(signals, [b.date for b in bars], warmup=0)
        res = bt.run_bars(list(bars), signals, REALISTIC_COST)
        bt.check_equity_matches_fills(res.equity_curve, res.trades, closes, 1e6)
        total_return = (res.equity_curve[-1] - 1e6) / 1e6
        print(f"  {ticker}: {bars.n_bars} bars, momentum signals {len(signals)}, "
              f"leakage [PASS], realistic-cost total_return {total_return:+.3f}")
    print("  no-look-ahead: momentum sign at bar t uses closes[:t] only; "
          "neutral bars before the lookback window carry the equity forward.")

    # Zero-cost reference (durable, independently verified artifact).
    with open(ZERO_COST_ARTIFACT) as f:
        zero = json.load(f)
    assert zero["dataset_id"] == DATASET_ID
    assert zero["lookbacks"] == list(LOOKBACKS)
    zero_lp = zero["universe"]["per_asset"]

    print("\n=== 4. Realistic-cost momentum lookback sweep (3 / 5 / 10) ===")
    print("  Cost model: commission_per_trade=2.0, commission_per_share=0.003, "
          "slippage_cents=2.0, slippage_proportional=0.0005")
    print("  Params: walk-forward per segment train={}d / test={}d / warmup={}d / "
          "overlap={}d, min {} bars/segment, {} contiguous volatility blocks, "
          "each lookback vs a matched coin-flip null on the same segments\n".format(
              TRAIN, TEST, WARM, OVERLAP, MIN_SEGMENT_BARS, N_BLOCKS))

    all_tickers = {}
    for entry in manifest["entries"]:
        ticker = entry["ticker"]
        all_tickers[ticker] = bt.load_ticker(ticker)[0]
    ticker_order = list(all_tickers.keys())

    # realistic_results[lookback][ticker]
    realistic_results = {lb: {t: segment_result(t, all_tickers[t], lb) for t in ticker_order}
                         for lb in LOOKBACKS}

    # Build per-asset cost-robustness profile.
    per_asset = {}
    cell_class_counts = {"SURVIVES": 0, "DEGRADED": 0, "FAILS": 0}
    for ticker in ticker_order:
        profile = {}
        for lb in LOOKBACKS:
            zr = zero_lp[ticker]
            z_med = zr["lookback_medians"][str(lb)]
            z_null = zr["lookback_null_medians"][str(lb)]
            z_verdict = zr["verdicts_5"] if lb == REFERENCE_LOOKBACK else None
            rr = realistic_results[lb][ticker]
            # For the zero-cost verdict at non-reference lookbacks, re-derive it
            # from the artifact medians/nulls with the framework rule so the
            # cell comparison uses a like-for-like verdict.
            if z_verdict is None:
                z_verdict = _derive_verdict(z_med, z_null)
            cls = classify_cell(z_med, rr["medians"], rr["verdict"], z_verdict)
            cell_class_counts[cls] += 1
            drag = round(float(np.mean(z_med)) - float(np.mean(rr["medians"])), 3)
            profile[str(lb)] = dict(
                zero_medians=z_med,
                zero_null_medians=z_null,
                zero_verdict=z_verdict,
                real_medians=rr["medians"],
                real_null_medians=rr["null_medians"],
                real_verdict=rr["verdict"],
                mean_cost_drag=drag,
                cell_class=cls,
                segments=rr["segments"],
                n_folds=rr["n_folds"],
            )
        # Reference-lookback class drives the per-asset headline.
        ref_cls = profile[str(REFERENCE_LOOKBACK)]["cell_class"]
        profile["reference_class"] = ref_cls
        per_asset[ticker] = profile

    # Headline is anchored to the 7 zero-cost-positive assets (the candidates
    # whose edge is in question), per the predeclared rule.
    survives_ref = sum(1 for t in ZERO_COST_POSITIVE
                       if per_asset[t]["reference_class"] == "SURVIVES")
    survives_all = sum(1 for t in ticker_order
                       if per_asset[t]["reference_class"] == "SURVIVES")
    headline = universe_headline(survives_ref)

    print("  Per-asset cost-robustness (reference lookback {}):".format(REFERENCE_LOOKBACK))
    for ticker in ticker_order:
        p = per_asset[ticker]
        ref = p[str(REFERENCE_LOOKBACK)]
        cells = " ".join(
            "{}:{}(z{:+.3f}->r{:+.3f})".format(
                lb, p[str(lb)]["cell_class"][:4],
                float(np.mean(p[str(lb)]["zero_medians"])),
                float(np.mean(p[str(lb)]["real_medians"])))
            for lb in LOOKBACKS
        )
        print("    {:6s} ref={:<8} drag@5={:+.3f} | {}".format(
            ticker, p["reference_class"], ref["mean_cost_drag"], cells))
    print("")
    print("  Cell class counts (all 30 cells): {}".format(cell_class_counts))
    print("  SURVIVES at lookback {} among the 7 zero-cost-positive assets: {}/7".format(
        REFERENCE_LOOKBACK, survives_ref))
    print("  SURVIVES at lookback {} among all 10 assets: {}/10".format(
        REFERENCE_LOOKBACK, survives_all))
    print("  Universe cost-robustness headline: {}".format(headline))
    print("")

    # Determinism: rerun the target subset and assert identical output.
    res2 = {lb: {t: segment_result(t, tickers[t], lb) for t in target}
            for lb in LOOKBACKS}
    out1 = json.dumps({lb: {t: realistic_results[lb][t] for t in target}
                       for lb in LOOKBACKS}, sort_keys=True)
    out2 = json.dumps(res2, sort_keys=True)
    print("determinism: r1 == r2: {}".format(out1 == out2))
    assert out1 == out2, "non-deterministic output"

    artifact = dict(
        dataset_id=DATASET_ID,
        seed=SEED,
        lookbacks=list(LOOKBACKS),
        reference_lookback=REFERENCE_LOOKBACK,
        train=TRAIN, test=TEST, warmup=WARM, overlap=OVERLAP,
        window=WINDOW, n_blocks=N_BLOCKS, min_segment_bars=MIN_SEGMENT_BARS,
        cost_model=dict(
            commission_per_trade=REALISTIC_COST.commission_per_trade,
            commission_per_share=REALISTIC_COST.commission_per_share,
            slippage_cents=REALISTIC_COST.slippage_cents,
            slippage_proportional=REALISTIC_COST.slippage_proportional,
            initial_capital=REALISTIC_COST.initial_capital,
        ),
        zero_cost_reference=str(ZERO_COST_ARTIFACT.name),
        per_asset=per_asset,
        universe=dict(
            ticker_order=ticker_order,
            cell_class_counts=cell_class_counts,
            survives_at_reference=survives_ref,
            survives_at_reference_all=survives_all,
            zero_cost_positive_assets=ZERO_COST_POSITIVE,
            headline=headline,
        ),
    )
    with open(ARTIFACT_PATH, "w") as f:
        json.dump(artifact, f, indent=2, sort_keys=True)
    print("artifact written to: {}".format(ARTIFACT_PATH))
    print("NOTE: research/simulation only. No live trading or production "
          "execution. Momentum cost-sensitivity across the collected universe: "
          "exploratory simulation.")
    return 0


def _derive_verdict(medians, null_medians, tol=0.05):
    """Framework verdict rule, re-derived from medians/nulls (independent of
    the check's own verdict computation)."""
    cand = np.array(medians, dtype=np.float64)
    null = np.array(null_medians, dtype=np.float64)
    cand_disp = float(np.std(cand))
    null_disp = float(np.std(null))
    if all(abs(m) <= tol for m in medians):
        return "CONSISTENT_WITH_NOISE"
    if cand_disp > 2.0 * null_disp:
        return "REGIME_DEPENDENT"
    if all(m < 0 for m in medians):
        return "REGIME_STABLE_LOSS"
    return "REGIME_STABLE"


if __name__ == "__main__":
    sys.exit(main())