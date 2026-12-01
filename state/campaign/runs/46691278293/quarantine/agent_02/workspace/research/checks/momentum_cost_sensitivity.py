"""Real-data momentum transaction-cost sensitivity across the collected universe.

Objective (focused task R-001): decide whether the short-horizon momentum edge
admitted as candidate positive evidence (`research/checks/momentum.py`,
activation 37318950814; lookback sweep 37361000967) survives conservative
transaction-cost stress, or whether it is an artifact of the zero-cost
assumption used by every prior momentum cell.

This is a bounded qualification of an existing result, not a new signal search.
It reuses the repository's existing pieces unchanged:
  - the collected 10-asset universe and its audited manifest;
  - `bt.momentum_signals` (long the previous N-day return, hold 1 day, daily
    rebalance; lookbacks 3 / 5 / 10);
  - `bt.stress_segments` with its matched coin-flip null (`noise_benchmark`),
    which is run with the SAME cost config as the candidate, so the null is
    cost-matched to the signal;
  - the 4 contiguous past-only volatility blocks and walk-forward windows
    (train=252 / test=84 / warmup=60 / overlap=60, min 400 bars/segment).

A-priori cost grid (PREDECLARED here, before any run; not tuned to results).
The repository's "realistic cost model" is the `BacktestConfig` cost fields
(commission + slippage). No numeric calibration exists in-repo, so this grid is
fixed a-priori as a conservative stress ladder for liquid large-cap US equities.
Each fill pays `slippage_proportional` of notional plus `commission_per_share`
per share; a daily-rebalanced sign flip is a full round trip (two fills), so the
ladder spans an economically meaningful range of round-trip drag.

  level        slippage_proportional  commission_per_share   approx round-trip
  zero         0.0                    0.0                    0 bps   (baseline)
  low_5bps     0.0005                 0.005                  10 bps
  mid_10bps    0.001                  0.01                   20 bps
  high_20bps   0.002                  0.02                   40 bps

A-priori classification rule (PREDECLARED, monotone in cost). For one
(ticker, lookback), let `edge_at(level)` be EDGE when the framework verdict is
REGIME_STABLE with all segment medians > 0 (a positive, regime-stable edge),
LOSS when REGIME_STABLE_LOSS, else NO_EDGE. The cost-robustness class is the
highest cost level at which the positive edge still holds:
  COST_ROBUST    : EDGE at high_20bps
  COST_MODERATE  : EDGE at mid_10bps but not high_20bps
  COST_SENSITIVE : EDGE at low_5bps but not mid_10bps
  COST_FRAGILE   : EDGE at zero only
  NO_EDGE        : no EDGE at any level
A secondary, cost-independent signal-persistence flag is recorded at high_20bps:
`signal_persists_high` is True when the candidate-minus-null gap is positive in a
majority of segments, distinguishing "real signal, not harvestable net of costs"
from "signal was within noise".

Falsification prediction (a-priori): if the momentum edge is a genuine
short-horizon autocorrelation, the candidate-minus-null gap should persist
(signal_persists_high True) even as the harvestable verdict degrades with cost;
if the edge is noise, the gap collapses at high cost. Either outcome is a
decision-relevant negative-or-qualified conclusion and closes the cell.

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
REFERENCE_LOOKBACK = 5

# A-priori cost ladder (see module docstring). Fixed before any run.
COST_LEVELS = (
    {"name": "zero", "slippage_proportional": 0.0, "commission_per_share": 0.0},
    {"name": "low_5bps", "slippage_proportional": 0.0005, "commission_per_share": 0.005},
    {"name": "mid_10bps", "slippage_proportional": 0.001, "commission_per_share": 0.01},
    {"name": "high_20bps", "slippage_proportional": 0.002, "commission_per_share": 0.02},
)
COST_NAMES = tuple(c["name"] for c in COST_LEVELS)

ARTIFACT_DIR = Path.cwd() / "state" / "check_artifacts"
ARTIFACT_PATH = ARTIFACT_DIR / "momentum_cost_sensitivity_results.json"


def cost_cfg(level):
    """BacktestConfig for one a-priori cost level (costs only; warmup set by walk_forward)."""
    return bt.BacktestConfig(
        initial_capital=1e6,
        slippage_proportional=level["slippage_proportional"],
        commission_per_share=level["commission_per_share"],
    )


def segment_result(ticker, bars, lookback, level):
    """Walk-forward regime-stability result for one ticker, lookback and cost level.

    Uses bt.stress_segments with a cost `cfg`; the matched coin-flip null inside
    stress_segments is run with the same cfg, so candidate and null face the same
    costs.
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
        cfg=cost_cfg(level),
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


def edge_at(sr):
    """EDGE / LOSS / NO_EDGE for one (ticker, lookback, cost level) result."""
    if sr["verdict"] == "REGIME_STABLE" and all(m > 0 for m in sr["medians"]):
        return "EDGE"
    if sr["verdict"] == "REGIME_STABLE_LOSS":
        return "LOSS"
    return "NO_EDGE"


def cost_robustness(level_results):
    """Highest cost level at which the positive edge holds (a-priori rule)."""
    order = {name: i for i, name in enumerate(COST_NAMES)}
    best = -1
    for name in COST_NAMES:
        if edge_at(level_results[name]) == "EDGE":
            best = max(best, order[name])
    if best < 0:
        return "NO_EDGE"
    return {
        0: "COST_FRAGILE",
        1: "COST_SENSITIVE",
        2: "COST_MODERATE",
        3: "COST_ROBUST",
    }[best]


def signal_persists_high(level_results):
    """True when candidate-minus-null gap is positive in a majority of segments
    at the high_20bps level (cost-independent signal-persistence flag)."""
    sr = level_results["high_20bps"]
    gaps = [m - n for m, n in zip(sr["medians"], sr["null_medians"])]
    pos = sum(1 for g in gaps if g > 0)
    return pos >= (len(gaps) + 1) // 2, round(float(np.median(gaps)), 3)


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
          "costs are applied by the engine to every fill in every fold.")

    print("\n=== 4. Momentum cost ladder (lookback 3 / 5 / 10 x 4 cost levels) ===")
    print("  A-priori cost grid (fixed before run):")
    for c in COST_LEVELS:
        print("    {:10s} slippage_proportional={:.4f} commission_per_share={:.3f}".format(
            c["name"], c["slippage_proportional"], c["commission_per_share"]))
    print("  Walk-forward per segment train={}d / test={}d / warmup={}d / "
          "overlap={}d, min {} bars/segment, 4 contiguous volatility blocks, "
          "matched coin-flip null at the same cost\n".format(
              TRAIN, TEST, WARM, OVERLAP, MIN_SEGMENT_BARS))

    all_tickers = {}
    for entry in manifest["entries"]:
        ticker = entry["ticker"]
        all_tickers[ticker] = bt.load_ticker(ticker)[0]
    ticker_order = list(all_tickers.keys())

    # Results indexed [lookback][ticker][cost level].
    results = {lb: {t: {c["name"]: segment_result(t, all_tickers[t], lb, c)
                        for c in COST_LEVELS}
                    for t in ticker_order}
               for lb in LOOKBACKS}

    per_asset = {}
    class_counts = {lb: {k: 0 for k in
                         ("COST_ROBUST", "COST_MODERATE", "COST_SENSITIVE",
                          "COST_FRAGILE", "NO_EDGE")}
                    for lb in LOOKBACKS}
    for ticker in ticker_order:
        profile = {}
        for lb in LOOKBACKS:
            lr = results[lb][ticker]
            cls = cost_robustness(lr)
            persists, gap_med = signal_persists_high(lr)
            class_counts[lb][cls] += 1
            profile[str(lb)] = dict(
                cost_robustness=cls,
                signal_persists_high=persists,
                high_cost_gap_median=gap_med,
                edge_by_level={name: edge_at(lr[name]) for name in COST_NAMES},
                levels=lr,
            )
        per_asset[ticker] = profile

    print("  Cost-robustness class counts by lookback across the 10-asset universe:")
    for lb in LOOKBACKS:
        cc = class_counts[lb]
        print("    lookback {:2d}: ROBUST={} MODERATE={} SENSITIVE={} FRAGILE={} NO_EDGE={}".format(
            lb, cc["COST_ROBUST"], cc["COST_MODERATE"], cc["COST_SENSITIVE"],
            cc["COST_FRAGILE"], cc["NO_EDGE"]))
    print("")

    # Per-asset detail at the reference lookback.
    print("  Per-asset cost profile (reference lookback {}):".format(REFERENCE_LOOKBACK))
    for ticker in ticker_order:
        p = per_asset[ticker][str(REFERENCE_LOOKBACK)]
        edges = " ".join("{}={}".format(n, p["edge_by_level"][n]) for n in COST_NAMES)
        print("    {:6s} class={:14s} persists_high={} gap_med={:+.3f} | {}".format(
            ticker, p["cost_robustness"], p["signal_persists_high"],
            p["high_cost_gap_median"], edges))
    print("")

    # Determinism: rerun the target subset at every lookback/cost and compare.
    res2 = {lb: {t: {c["name"]: segment_result(t, tickers[t], lb, c) for c in COST_LEVELS}
                 for t in target}
            for lb in LOOKBACKS}
    out1 = json.dumps({lb: {t: results[lb][t] for t in target} for lb in LOOKBACKS},
                      sort_keys=True)
    out2 = json.dumps(res2, sort_keys=True)
    det = out1 == out2
    print("determinism: r1 == r2: {}".format(det))
    assert det, "non-deterministic output"

    # Universe-level zero-cost EDGE assets that stay COST_ROBUST at the reference lookback.
    ref = REFERENCE_LOOKBACK
    zero_edge = [t for t in ticker_order
                 if per_asset[t][str(ref)]["edge_by_level"]["zero"] == "EDGE"]
    robust_ref = [t for t in ticker_order
                  if per_asset[t][str(ref)]["cost_robustness"] == "COST_ROBUST"]
    persists_ref = [t for t in ticker_order
                    if per_asset[t][str(ref)]["signal_persists_high"]]

    artifact = dict(
        dataset_id=DATASET_ID,
        seed=SEED,
        lookbacks=list(LOOKBACKS),
        reference_lookback=REFERENCE_LOOKBACK,
        train=TRAIN, test=TEST, warmup=WARM, overlap=OVERLAP,
        window=WINDOW, n_blocks=N_BLOCKS, min_segment_bars=MIN_SEGMENT_BARS,
        cost_levels=[dict(c) for c in COST_LEVELS],
        cost_names=list(COST_NAMES),
        classification_rule=(
            "cost_robustness = highest cost level with EDGE (REGIME_STABLE and all "
            "medians>0): high_20bps->COST_ROBUST, mid_10bps->COST_MODERATE, "
            "low_5bps->COST_SENSITIVE, zero->COST_FRAGILE, none->NO_EDGE; "
            "signal_persists_high = candidate-minus-null gap>0 in a majority of "
            "segments at high_20bps"),
        per_asset=per_asset,
        universe=dict(
            class_counts_by_lookback=class_counts,
            reference_lookback=ref,
            zero_cost_edge_assets=zero_edge,
            cost_robust_assets_ref=robust_ref,
            signal_persists_high_assets_ref=persists_ref,
            ticker_order=ticker_order,
        ),
        determinism=det,
    )
    with open(ARTIFACT_PATH, "w") as f:
        json.dump(artifact, f, indent=2, sort_keys=True)
    print("artifact written to: {}".format(ARTIFACT_PATH))
    print("NOTE: research/simulation only. No live trading or production "
          "execution. Momentum transaction-cost sensitivity across the collected "
          "universe: exploratory simulation.")
    return 0


if __name__ == "__main__":
    sys.exit(main())