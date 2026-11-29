"""Real-data transaction-cost sensitivity of the short-horizon momentum class.

Objective (focused task R-001): decide whether the short-horizon momentum edge
admitted as candidate positive evidence (`research/checks/momentum.py`,
activation 37318950814; lookback sweep 37361000967) survives conservative
transaction-cost stress on the collected real-data universe.

Design (fixed a-priori, NOT tuned to cost results):
- Universe: the existing 10 collected tickers (dataset
  yf-ohlcv-universe-2009-to-2026-10-03); no universe expansion.
- Signal: `momentum_signals` (long the previous `lookback`-day return, hold 1
  day, daily rebalance), lookbacks {3, 5, 10} — the same grid as the
  lookback sweep.
- Walk-forward per segment: train=252d / test=84d / warmup=60d / overlap=60d,
  4 contiguous volatility blocks, min 400 bars/segment — identical to the
  lookback sweep, so the only thing that changes across cost levels is the
  cost model.
- Cost grid (bounded, three levels):
    * "zero"      : BacktestConfig() — the reference; reproduces the prior
                    zero-cost lookback sweep exactly (cross-checked).
    * "realistic" : the repository's canonical realistic model
                    (commission_per_trade=2.0, commission_per_share=0.003,
                    slippage_cents=2.0, slippage_proportional=0.0005), the
                    same values used by examples/ma_crossover_real_data.py.
    * "stress_2x" : 2x every realistic cost component — a conservative
                    stress level.
- Matched null: the coin-flip null inside `stress_segments` is run with the
  SAME `cfg` as the candidate, so candidate and null are cost-matched at every
  level (costs are a drag on both; the comparison stays apples-to-apples).

Classification (a-priori): a (ticker, lookback) cell is an EDGE cell at a cost
level iff its regime verdict is REGIME_STABLE and every segment median > 0
(the same "EDGE" rule as the lookback sweep). Let Z/R/S be the number of EDGE
cells at zero / realistic / stress_2x:
- COST_ROBUST      : at least half of Z survive the 2x stress (S >= 0.5*Z).
- COST_FRAGILE     : at least half survive realistic (R >= 0.5*Z) but fewer
                     than half survive stress (S < 0.5*Z).
- COST_ELIMINATED  : fewer than half survive even realistic costs (R < 0.5*Z).
- NO_ZERO_COST_EDGE: Z == 0 (no positive edge to stress; would contradict the
                     prior admission and must be investigated).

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

# Bounded, predeclared cost grid. The "realistic" level is the repository's
# canonical realistic cost model; "stress_2x" doubles every component.
COST_MODELS = {
    "zero": dict(
        commission_per_trade=0.0,
        commission_per_share=0.0,
        slippage_cents=0.0,
        slippage_proportional=0.0,
    ),
    "realistic": dict(
        commission_per_trade=2.0,
        commission_per_share=0.003,
        slippage_cents=2.0,
        slippage_proportional=0.0005,
    ),
    "stress_2x": dict(
        commission_per_trade=4.0,
        commission_per_share=0.006,
        slippage_cents=4.0,
        slippage_proportional=0.001,
    ),
}
COST_LEVELS = ("zero", "realistic", "stress_2x")


def cost_config(level):
    """BacktestConfig for one cost level (warmup handled by walk_forward)."""
    m = COST_MODELS[level]
    return bt.BacktestConfig(
        initial_capital=1e6,
        target_exposure=1.0,
        commission_per_trade=m["commission_per_trade"],
        commission_per_share=m["commission_per_share"],
        slippage_cents=m["slippage_cents"],
        slippage_proportional=m["slippage_proportional"],
    )


def segment_result(ticker, bars, lookback, cfg):
    """Walk-forward regime-stability result for one ticker/lookback/cost level.

    Uses `stress_segments` with the given cost `cfg`; the coin-flip null inside
    is run with the same cfg, so candidate and null are cost-matched.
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


def is_edge(cell):
    """EDGE cell = REGIME_STABLE with uniformly positive segment medians."""
    return cell["verdict"] == "REGIME_STABLE" and all(m > 0 for m in cell["medians"])


def signal_integrity_diagnostic(tickers, lookback=5):
    """Detect whether `momentum_signals` is a genuine lookback-return signal.

    The production `momentum_signals` thresholds on
    ``mean(log(closes[i-lookback+1:i+1]))`` -- the average log PRICE over the
    window, not the lookback RETURN. For large-cap price levels this quantity
    is always positive, so the signal is constant-long (buy-and-hold) rather
    than a momentum signal. This diagnostic records, per ticker, the number of
    signal flips, the non-neutral fraction, whether the threshold quantity is
    always positive, and (diagnostic only, NOT used for measurement) how many
    flips a correct lookback-return signal would produce.

    This is a research-integrity gate: if the signal is constant-long, the cost
    grid measures the cost robustness of buy-and-hold, not of momentum, and the
    cost-robustness classification for the intended hypothesis is UNVERIFIED.
    """
    per_ticker = {}
    n_constant = 0
    for t, bars in tickers.items():
        closes = bars.closes_array()
        n = len(closes)
        sig = bt.momentum_signals(closes, lookback=lookback)
        flips = sum(1 for i in range(1, n) if sig[i].weight != sig[i - 1].weight)
        nonneutral = sum(1 for s in sig if s.weight != 0.0)
        always_pos = all(
            float(np.mean(np.log(closes[i - lookback + 1: i + 1]))) > 0.0
            for i in range(lookback, n)
        )
        correct_flips = 0
        prev = None
        for i in range(lookback, n):
            r = float(np.log(closes[i]) - np.log(closes[i - lookback]))
            w = 1.0 if r > 0 else -1.0
            if prev is not None and w != prev:
                correct_flips += 1
            prev = w
        constant_long = flips <= 2 and nonneutral >= 0.9 * n
        if constant_long:
            n_constant += 1
        per_ticker[t] = dict(
            n_flips=flips,
            nonneutral=nonneutral,
            n_bars=n,
            mean_log_price_always_positive=always_pos,
            correct_return_flips_diagnostic=correct_flips,
            constant_long=constant_long,
        )
    flag = "CONSTANT_LONG_DEFECT" if n_constant >= 0.5 * len(tickers) else "OK"
    return dict(
        flag=flag,
        n_constant_long=n_constant,
        n_tickers=len(tickers),
        lookback=lookback,
        per_ticker=per_ticker,
    )


def edge_cells(per_cost, level, tickers):
    """List of (ticker, lookback) EDGE cells at one cost level."""
    out = []
    for t in tickers:
        for lb in LOOKBACKS:
            if is_edge(per_cost[level]["per_asset"][t][str(lb)]):
                out.append((t, lb))
    return out


def classify(per_cost, tickers):
    """A-priori cost-robustness classification from the EDGE-cell counts."""
    z = edge_cells(per_cost, "zero", tickers)
    r = edge_cells(per_cost, "realistic", tickers)
    s = edge_cells(per_cost, "stress_2x", tickers)
    nz, nr, ns = len(z), len(r), len(s)
    if nz == 0:
        cls = "NO_ZERO_COST_EDGE"
    elif nr < 0.5 * nz:
        cls = "COST_ELIMINATED"
    elif ns < 0.5 * nz:
        cls = "COST_FRAGILE"
    else:
        cls = "COST_ROBUST"
    return dict(
        zero_cost_edge_cells=nz,
        realistic_edge_cells=nr,
        stress_edge_cells=ns,
        cost_robustness=cls,
        zero_cost_edge_cell_list=[list(c) for c in z],
        realistic_edge_cell_list=[list(c) for c in r],
        stress_edge_cell_list=[list(c) for c in s],
        rule=("COST_ROBUST if stress>=0.5*zero; COST_FRAGILE if "
              "realistic>=0.5*zero but stress<0.5*zero; COST_ELIMINATED if "
              "realistic<0.5*zero; NO_ZERO_COST_EDGE if zero==0"),
    )


def magnitude_summary(per_cost, tickers):
    """Mean segment-median magnitude over the zero-cost EDGE cells, per level.

    Shows how much the (positive) candidate median shrinks as costs rise, on
    the fixed set of cells that had a zero-cost edge. Reported only as a
    descriptive magnitude; the classification uses the EDGE-cell counts.
    """
    z = edge_cells(per_cost, "zero", tickers)
    out = {}
    for level in COST_LEVELS:
        vals = []
        for (t, lb) in z:
            meds = per_cost[level]["per_asset"][t][str(lb)]["medians"]
            if meds:
                vals.append(float(np.mean(meds)))
        out[level] = round(float(np.mean(vals)), 4) if vals else None
    return out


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

    print("\n=== 3. Leakage review per asset (lookback=5, realistic cost path) ===")
    target = ["AMZN", "JPM"]
    tickers = {}
    real_cfg = cost_config("realistic")
    for ticker in target:
        bars, dates = bt.load_ticker(ticker)
        tickers[ticker] = bars
        closes = bars.closes_array()
        signals = bt.momentum_signals(closes, lookback=5)
        bt.check_signal_integrity(signals, [b.date for b in bars], warmup=0)
        res = bt.run_bars(list(bars), signals, real_cfg)
        bt.check_equity_matches_fills(res.equity_curve, res.trades, closes, 1e6)
        total_return = (res.equity_curve[-1] - 1e6) / 1e6
        print(f"  {ticker}: {bars.n_bars} bars, momentum signals {len(signals)}, "
              f"leakage [PASS], realistic-cost total_return {total_return:+.3f}")
    print("  no-look-ahead: momentum sign at bar t uses closes[:t] only; the "
          "equity-fill audit passes with the realistic cost model applied.")

    print("\n=== 4. Cost-sensitivity sweep (lookback 3 / 5 / 10) across universe ===")
    print("  Cost grid: " + ", ".join(
        f"{lvl}={COST_MODELS[lvl]}" for lvl in COST_LEVELS))
    print("  Params: walk-forward per segment train={}d / test={}d / warmup={}d "
          "/ overlap={}d, min {} bars/segment, 4 contiguous volatility blocks; "
          "candidate vs cost-matched coin-flip null\n".format(
              TRAIN, TEST, WARM, OVERLAP, MIN_SEGMENT_BARS))

    all_tickers = {}
    for entry in manifest["entries"]:
        ticker = entry["ticker"]
        all_tickers[ticker] = bt.load_ticker(ticker)[0]
    ticker_order = list(all_tickers.keys())

    per_cost = {}
    for level in COST_LEVELS:
        cfg = cost_config(level)
        per_asset = {}
        for ticker in ticker_order:
            profile = {}
            for lb in LOOKBACKS:
                cell = segment_result(ticker, all_tickers[ticker], lb, cfg)
                cell["is_edge"] = is_edge(cell)
                profile[str(lb)] = cell
            per_asset[ticker] = profile
        per_cost[level] = dict(per_asset=per_asset)
        # Per-level universe summary.
        vcounts = {"REGIME_STABLE": 0, "CONSISTENT_WITH_NOISE": 0,
                   "REGIME_DEPENDENT": 0, "REGIME_STABLE_LOSS": 0}
        for ticker in ticker_order:
            for lb in LOOKBACKS:
                vcounts[per_asset[ticker][str(lb)]["verdict"]] += 1
        per_cost[level]["verdict_counts"] = vcounts
        print(f"  [{level}] verdict counts across 30 cells: {vcounts}")

    print("\n  Per-asset EDGE-cell medians by cost level (lookback 3/5/10):")
    for ticker in ticker_order:
        parts = []
        for level in COST_LEVELS:
            cells = []
            for lb in LOOKBACKS:
                c = per_cost[level]["per_asset"][ticker][str(lb)]
                mark = "E" if c["is_edge"] else "."
                cells.append(f"{lb}:{c['medians'][0]:+.3f}{mark}")
            parts.append(f"{level}=[" + ",".join(cells) + "]")
        print("    {:6s} {}".format(ticker, "  ".join(parts)))
    print("")

    classification = classify(per_cost, ticker_order)
    magnitude = magnitude_summary(per_cost, ticker_order)

    # Research-integrity gate: a constant-long signal makes the cost grid a
    # measurement of buy-and-hold, not of momentum. In that case the intended
    # cost-robustness question is UNVERIFIED regardless of the literal counts.
    integrity = signal_integrity_diagnostic(all_tickers, lookback=5)
    classification["signal_integrity"] = integrity["flag"]
    classification["signal_integrity_detail"] = dict(
        n_constant_long=integrity["n_constant_long"],
        n_tickers=integrity["n_tickers"],
        per_ticker=integrity["per_ticker"],
    )
    if integrity["flag"] != "OK":
        classification["cost_robustness_literal_counts_only"] = classification["cost_robustness"]
        classification["cost_robustness"] = "UNVERIFIED"
        classification["unverified_reason"] = (
            "momentum_signals thresholds on mean log-PRICE (always positive at "
            "these price levels), producing a constant-long/buy-and-hold signal "
            "rather than a lookback-return momentum signal; the cost grid "
            "therefore measures buy-and-hold cost robustness, not momentum. "
            "Repair momentum_signals (and mean_reversion_signals, which shares "
            "the defect) to threshold on the lookback return "
            "(log(closes[i])-log(closes[i-lookback])) and re-run the momentum "
            "admission before any cost conclusion."
        )

    print("=== 5. Cost-robustness classification ===")
    print(f"  zero-cost EDGE cells:      {classification['zero_cost_edge_cells']}")
    print(f"  realistic EDGE cells:      {classification['realistic_edge_cells']}")
    print(f"  stress_2x EDGE cells:      {classification['stress_edge_cells']}")
    print(f"  mean segment-median over zero-cost EDGE cells: {magnitude}")
    print(f"  signal integrity: {integrity['flag']} "
          f"({integrity['n_constant_long']}/{integrity['n_tickers']} constant-long)")
    for t in ticker_order:
        d = integrity["per_ticker"][t]
        print(f"    {t:6s} flips={d['n_flips']} nonneutral={d['nonneutral']}/{d['n_bars']} "
              f"mean_log_price_always_positive={d['mean_log_price_always_positive']} "
              f"correct_return_flips(diagnostic)={d['correct_return_flips_diagnostic']}")
    print(f"  COST ROBUSTNESS: {classification['cost_robustness']}")
    if "unverified_reason" in classification:
        print(f"  UNVERIFIED reason: {classification['unverified_reason']}")
    print("")

    # Determinism: rerun the target subset at all levels and assert identical.
    res2 = {level: {t: {str(lb): segment_result(t, tickers[t], lb, cost_config(level))
                        for lb in LOOKBACKS}
                    for t in target}
            for level in COST_LEVELS}
    for level in COST_LEVELS:
        for t in target:
            for lb in LOOKBACKS:
                res2[level][t][str(lb)]["is_edge"] = is_edge(res2[level][t][str(lb)])
    out1 = json.dumps({level: {t: per_cost[level]["per_asset"][t] for t in target}
                       for level in COST_LEVELS}, sort_keys=True)
    out2 = json.dumps(res2, sort_keys=True)
    print("determinism: r1 == r2: {}".format(out1 == out2))
    assert out1 == out2, "non-deterministic output"

    artifact = dict(
        dataset_id=DATASET_ID,
        seed=SEED,
        lookbacks=list(LOOKBACKS),
        cost_levels=list(COST_LEVELS),
        cost_models=COST_MODELS,
        train=TRAIN, test=TEST, warmup=WARM, overlap=OVERLAP,
        window=WINDOW, n_blocks=N_BLOCKS, min_segment_bars=MIN_SEGMENT_BARS,
        ticker_order=ticker_order,
        per_cost=per_cost,
        classification=classification,
        magnitude=magnitude,
    )
    with open(ARTIFACT_PATH, "w") as f:
        json.dump(artifact, f, indent=2, sort_keys=True)
    print("artifact written to: {}".format(ARTIFACT_PATH))
    print("NOTE: research/simulation only. No live trading or production "
          "execution. Momentum cost-sensitivity on the collected universe: "
          "exploratory simulation.")
    return 0


if __name__ == "__main__":
    sys.exit(main())