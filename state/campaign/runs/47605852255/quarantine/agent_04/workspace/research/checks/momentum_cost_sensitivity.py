"""Real-data transaction-cost sensitivity of the short-horizon momentum edge.

Objective (bounded, a-priori, not tuned to results): decide whether the
short-horizon momentum edge admitted as candidate positive evidence
(`research/checks/momentum.py`, activation 37318950814; lookback sweep
`research/checks/momentum_lookback_sweep.py`, activation 37361000967) survives
conservative transaction-cost stress on the collected 10-asset universe.

Design (fixed a-priori, not tuned to OOS):
  * Lookbacks 3, 5, 10 (the same grid as the lookback sweep).
  * Two cost regimes evaluated on identical walk-forward segments:
      - ``zero``      : the framework default (no commission, no slippage),
                        matching the existing momentum artifacts.
      - ``realistic`` : the repository's existing realistic cost model, taken
                        verbatim from `examples/ma_crossover_real_data.py`
                        (commission_per_trade=2.0, commission_per_share=0.003,
                        slippage_cents=2.0, slippage_proportional=0.0005).
  * The matched coin-flip null (``noise_benchmark``) is run under the SAME cost
    config as the candidate, using the SAME random position sequence (the null
    seed depends only on the lookback, not on the cost config). The
    candidate-minus-null gap is therefore a cost-matched edge measure.

A-priori cost-model validity gate (the crux of this check):
  A cost stress test is only meaningful if the cost model is CONSERVATIVE,
  i.e. costs can only reduce returns. A zero-information coin-flip null must
  not GAIN from costs. We therefore flag the run as
  ``BLOCKED_NON_CONSERVATIVE_COST_MODEL`` if, in any segment, the realistic
  null median exceeds the zero-cost null median by more than
  NULL_INFLATION_TOL. When that gate trips, the matched-null cost comparison is
  invalid and cost robustness is reported as UNVERIFIED rather than forcing a
  positive or negative verdict. The candidate's own cost drag is still reported
  for transparency, but it is not a clean pass because the same model inflates
  the candidate.

This is the decision-relevant qualification of the sole SUPPORTED positive
candidate. It does not tune the signal, expand the universe, or add leverage.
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

# A-priori validity threshold: a zero-information null gaining more than this
# (log-return units) from costs in any segment is non-physical -> the cost model
# is non-conservative and the matched-null comparison is invalid for that asset.
NULL_INFLATION_TOL = 0.10

# A-priori cost-sensitivity threshold: a candidate whose own median log return
# falls by more than this from costs is genuinely cost-sensitive.
COST_DRAG_TOL = 0.05

# Repository's existing realistic cost model (examples/ma_crossover_real_data.py).
REALISTIC_COST = dict(
    commission_per_trade=2.0,
    commission_per_share=0.003,
    slippage_cents=2.0,
    slippage_proportional=0.0005,
)

COST_MODELS = {
    "zero": bt.BacktestConfig(initial_capital=1e6),
    "realistic": bt.BacktestConfig(initial_capital=1e6, **REALISTIC_COST),
}

ARTIFACT_DIR = Path.cwd() / "state" / "check_artifacts"
ARTIFACT_PATH = ARTIFACT_DIR / "momentum_cost_sensitivity_results.json"


def segment_result(ticker, bars, lookback, cfg):
    """Walk-forward regime-stability result for one ticker/lookback under `cfg`.

    Mirrors `momentum_lookback_sweep.segment_result` but parametrised by the
    backtest cost config so the candidate and the matched coin-flip null are
    both evaluated under the same costs (stress_segments forwards `cfg` to both
    parameter_sweep and noise_benchmark).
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


def _median(values):
    return float(np.median(values)) if values else 0.0


def candidate_cost_drag(zero_medians, real_medians):
    """Median across segments of (zero-cost candidate median - realistic).

    Positive = the candidate LOST return from costs (conservative direction).
    """
    return _median([z - r for z, r in zip(zero_medians, real_medians)])


def null_cost_inflation(zero_null, real_null):
    """Median across segments of (realistic null median - zero-cost null).

    Positive = the zero-information null GAINED from costs (non-physical).
    """
    return _median([r - z for z, r in zip(zero_null, real_null)])


def max_segment_null_inflation(zero_null, real_null):
    """Largest per-segment (realistic - zero) null median difference."""
    diffs = [r - z for z, r in zip(zero_null, real_null)]
    return max(diffs) if diffs else 0.0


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

    print("\n=== 3. Leakage + cost-accounting audit (realistic cost model) ===")
    target = ["AMZN", "JPM"]
    tickers = {}
    for ticker in target:
        bars, dates = bt.load_ticker(ticker)
        tickers[ticker] = bars
        closes = bars.closes_array()
        signals = bt.momentum_signals(closes, lookback=5)
        bt.check_signal_integrity(signals, [b.date for b in bars], warmup=0)
        res = bt.run_bars(list(bars), signals, COST_MODELS["realistic"])
        bt.check_equity_matches_fills(res.equity_curve, res.trades, closes, 1e6)
        total_return = (res.equity_curve[-1] - 1e6) / 1e6
        print(f"  {ticker}: {bars.n_bars} bars, momentum signals {len(signals)}, "
              f"leakage [PASS], equity-fill audit [PASS], "
              f"net total_return(realistic) {total_return:+.3f}")
    print("  no-look-ahead: momentum sign at bar t uses closes[:t] only; "
          "cost model applies commission + slippage to every round trip.")

    print("\n=== 4. Cost sensitivity: lookback 3 / 5 / 10, zero vs realistic cost ===")
    print("  Realistic cost model: {}".format(REALISTIC_COST))
    print("  Walk-forward per segment train={}d / test={}d / warmup={}d / "
          "overlap={}d, min {} bars/segment, {} volatility blocks; candidate "
          "vs matched coin-flip null under the SAME cost config\n".format(
              TRAIN, TEST, WARM, OVERLAP, MIN_SEGMENT_BARS, N_BLOCKS))

    all_tickers = {}
    for entry in manifest["entries"]:
        ticker = entry["ticker"]
        all_tickers[ticker] = bt.load_ticker(ticker)[0]
    ticker_order = list(all_tickers.keys())

    per_asset = {}
    max_inflation_overall = 0.0
    n_null_anomaly_cells = 0
    candidate_drag_counts = {"COST_DRAG": 0, "NO_COST_DRAG": 0}

    for ticker in ticker_order:
        bars = all_tickers[ticker]
        profile = {}
        for lb in LOOKBACKS:
            zr = segment_result(ticker, bars, lb, COST_MODELS["zero"])
            rr = segment_result(ticker, bars, lb, COST_MODELS["realistic"])
            if zr["segments"] != rr["segments"]:
                raise ValueError(f"{ticker} lb={lb}: segment mismatch across cost regimes")
            c_drag = candidate_cost_drag(zr["medians"], rr["medians"])
            n_infl = null_cost_inflation(zr["null_medians"], rr["null_medians"])
            seg_infl = max_segment_null_inflation(zr["null_medians"], rr["null_medians"])
            anomaly = seg_infl > NULL_INFLATION_TOL
            if anomaly:
                n_null_anomaly_cells += 1
            max_inflation_overall = max(max_inflation_overall, seg_infl)
            if c_drag > 0:
                candidate_drag_counts["COST_DRAG"] += 1
            else:
                candidate_drag_counts["NO_COST_DRAG"] += 1
            profile[str(lb)] = dict(
                zero=zr,
                realistic=rr,
                candidate_cost_drag=round(c_drag, 3),
                null_cost_inflation=round(n_infl, 3),
                max_segment_null_inflation=round(seg_infl, 3),
                null_cost_anomaly=anomaly,
            )
        per_asset[ticker] = profile

    cost_model_conservative = max_inflation_overall <= NULL_INFLATION_TOL
    if cost_model_conservative:
        status = "CLASSIFIED"
        status_reason = "cost model conservative; matched-null comparison valid"
    else:
        status = "BLOCKED_NON_CONSERVATIVE_COST_MODEL"
        status_reason = (
            "a zero-information coin-flip null gains up to {:+.3f} log return from "
            "costs (> {:.2f} tol); the realistic cost model is non-conservative for "
            "high-turnover signals, so the matched-null cost comparison is invalid"
        ).format(max_inflation_overall, NULL_INFLATION_TOL)

    print("  Per-asset cost diagnostics (candidate cost drag = zero - realistic "
          "candidate median; null inflation = realistic - zero null median):")
    for ticker in ticker_order:
        p = per_asset[ticker]
        cells = []
        for lb in LOOKBACKS:
            c = p[str(lb)]
            cells.append("lb{}: cdrag{:+.3f} nInfl{:+.3f}{}".format(
                lb, c["candidate_cost_drag"], c["null_cost_inflation"],
                "!" if c["null_cost_anomaly"] else ""))
        print("    {:6s} {}".format(ticker, "  ".join(cells)))
    print("")
    print("  Max per-segment null inflation across universe: {:+.3f} (tol {:.2f})".format(
        max_inflation_overall, NULL_INFLATION_TOL))
    print("  Cells with null cost anomaly: {} of {}".format(
        n_null_anomaly_cells, len(ticker_order) * len(LOOKBACKS)))
    print("  Candidate cost-drag cells: {} (drag>0) / {} (drag<=0)".format(
        candidate_drag_counts["COST_DRAG"], candidate_drag_counts["NO_COST_DRAG"]))
    print("  COST-ROBUSTNESS STATUS: {} -- {}".format(status, status_reason))
    print("")

    # Determinism: rerun the target subset under both cost models and compare.
    res2 = {lb: {t: (segment_result(t, tickers[t], lb, COST_MODELS["zero"]),
                     segment_result(t, tickers[t], lb, COST_MODELS["realistic"]))
                 for t in target}
            for lb in LOOKBACKS}
    out1 = json.dumps({lb: {t: {"zero": per_asset[t][str(lb)]["zero"],
                                "realistic": per_asset[t][str(lb)]["realistic"]}
                            for t in target}
                       for lb in LOOKBACKS}, sort_keys=True)
    out2 = json.dumps({lb: {t: {"zero": res2[lb][t][0],
                                "realistic": res2[lb][t][1]}
                            for t in target}
                       for lb in LOOKBACKS}, sort_keys=True)
    determinism_ok = out1 == out2
    print("determinism: r1 == r2 (AMZN, JPM, all lookbacks, both cost models): "
          "{}".format(determinism_ok))
    assert determinism_ok, "non-deterministic output"

    artifact = dict(
        dataset_id=DATASET_ID,
        seed=SEED,
        lookbacks=list(LOOKBACKS),
        train=TRAIN, test=TEST, warmup=WARM, overlap=OVERLAP,
        window=WINDOW, n_blocks=N_BLOCKS, min_segment_bars=MIN_SEGMENT_BARS,
        null_inflation_tol=NULL_INFLATION_TOL,
        realistic_cost=REALISTIC_COST,
        cost_robustness_status=status,
        cost_robustness_reason=status_reason,
        max_null_inflation=round(max_inflation_overall, 3),
        n_null_anomaly_cells=n_null_anomaly_cells,
        per_asset=per_asset,
        universe=dict(
            ticker_order=ticker_order,
            candidate_cost_drag_counts=candidate_drag_counts,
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