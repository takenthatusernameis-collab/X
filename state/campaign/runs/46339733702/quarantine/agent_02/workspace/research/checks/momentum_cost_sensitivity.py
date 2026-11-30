"""Real-data transaction-cost sensitivity of the short-horizon momentum cell.

Background: short-horizon momentum (long the previous N-day return, hold 1 day,
daily rebalance) is the only ADMITTED AS CANDIDATE POSITIVE EVIDENCE cell in the
frontier table (`state/LEARNING_STATE.md`). Its lookback robustness (3/5/10) and
its horizon robustness (20/60) were verified on real data with a zero-cost
engine config. The remaining decision-relevant qualification is execution cost:
a daily-rebalanced 1-day bet turns over the book on almost every bar, so the
candidate medians (0.02-0.13 log return per 84-day fold) are small relative to
a realistic round-trip cost.

A-priori prediction (declared before this run, not tuned to results):
  H1  Candidate medians decline monotonically with the cost multiplier and the
      positive REGIME_STABLE pattern is eliminated at or below the canonical
      (1.0x) realistic cost level for most of the universe.
  H1 is FALSIFIED if a positive REGIME_STABLE edge survives at >= 2x canonical
      cost for >= 4 of the 10 assets at >= 2 lookbacks.

Cost model: the repository's existing realistic configuration, used verbatim by
`examples/ma_crossover.py` and `examples/ma_crossover_real_data.py`:
commission_per_trade=2.0, commission_per_share=0.003, slippage_cents=2.0,
slippage_proportional=0.0005. The grid scales that configuration by
{0.0, 0.5, 1.0, 2.0, 4.0}; 0.0 is the zero-cost reference that must reproduce
the already-verified `momentum_lookback_sweep_results.json` medians.

Matched null: every cell is compared against the framework's coin-flip null
(`noise_benchmark`) run on the same segments with the SAME cost config, so the
comparison is candidate-vs-null at each cost level rather than candidate-vs-zero
cost. Costs are never removed from the null to flatter the candidate.

Method (fixed a-priori): lookbacks 3/5/10; walk-forward per segment
train=252d / test=84d / warmup=60d / overlap=60d; 4 contiguous past-only
volatility blocks; min 400 bars/segment; the 10 collected tickers of dataset
`yf-ohlcv-universe-2009-to-2026-10-03`. No signal rule is tuned here and the
universe is not expanded.

Research / simulation only. No live trading or production execution.
"""
from __future__ import annotations

import argparse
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

CANONICAL_COST = dict(
    commission_per_trade=2.0,
    commission_per_share=0.003,
    slippage_cents=2.0,
    slippage_proportional=0.0005,
)
COST_MULTIPLIERS = (0.0, 0.5, 1.0, 2.0, 4.0)

NULL_STABLE_MAX_DISPERSION = 1.0
"""A matched null whose cross-segment median dispersion exceeds this value is
numerically unstable rather than a usable reference: the framework's coin-flip
null takes +/-1 constant-dollar positions, and on a low-priced asset a short
leg can exceed equity, which drives the null's log returns to extreme values.
Cells with an unstable null are reported but excluded from the cost-class
aggregate, and the aggregate is reported both with and without them so the
exclusion cannot silently flatter the candidate."""
COST_LABELS = {
    0.0: "zero",
    0.5: "half",
    1.0: "canonical",
    2.0: "double",
    4.0: "quadruple",
}

A_PRIORI_PREDICTION = (
    "Candidate medians decline monotonically with the cost multiplier and the "
    "positive REGIME_STABLE pattern is eliminated at or below the canonical "
    "(1.0x) realistic cost level for most of the universe; H1 is FALSIFIED if a "
    "positive REGIME_STABLE edge survives at >= 2x canonical cost for >= 4 of "
    "the 10 assets at >= 2 lookbacks."
)

ARTIFACT_DIR = Path.cwd() / "state" / "check_artifacts"
ARTIFACT_PATH = ARTIFACT_DIR / "momentum_cost_sensitivity_results.json"


def cost_config(multiplier):
    """BacktestConfig with the canonical realistic cost model scaled by a factor."""
    return bt.BacktestConfig(
        initial_capital=1e6,
        target_exposure=1.0,
        commission_per_trade=CANONICAL_COST["commission_per_trade"] * multiplier,
        commission_per_share=CANONICAL_COST["commission_per_share"] * multiplier,
        slippage_cents=CANONICAL_COST["slippage_cents"] * multiplier,
        slippage_proportional=(
            CANONICAL_COST["slippage_proportional"] * multiplier
        ),
    )


def round_trip_cost_bps(multiplier, price):
    """Analytic round-trip cost in basis points for a full position flip.

    A daily-rebalanced +/-1 signal that changes sign pays two sides. Per side:
    proportional slippage twice (buy fills up, sell fills down), fixed slippage
    per share, per-trade commission, and per-share commission.
    """
    notional = 1e6
    per_side = (
        2.0 * CANONICAL_COST["slippage_proportional"] * multiplier
        + (CANONICAL_COST["slippage_cents"] * multiplier / 100.0) / price
        + (CANONICAL_COST["commission_per_trade"] * multiplier) / notional
        + (CANONICAL_COST["commission_per_share"] * multiplier) / price
    )
    return round(1e4 * 2.0 * per_side, 4)


def cell_result(ticker, bars, lookback, multiplier, round_digits=3):
    """One (asset, lookback, cost) cell through the regime-stability gate.

    `round_digits=None` keeps unrounded medians, which the cost-drag diagnostic
    needs because the rounded medians are too coarse to resolve a ~1bp effect.
    """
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
        cfg=cost_config(multiplier),
        periods_per_year=252,
        min_segment_bars=MIN_SEGMENT_BARS,
    )

    def rnd(values):
        if round_digits is None:
            return [float(v) for v in values]
        return [round(float(v), round_digits) for v in values]

    return dict(
        segments=[s.name for s in res.scenarios],
        medians=rnd([s.baseline_median_log_return for s in res.scenarios]),
        null_medians=rnd([s.noise_median_log_return for s in res.scenarios]),
        candidate_dispersion=round(res.candidate_dispersion, 3),
        null_dispersion=round(res.null_dispersion, 3),
        null_stable=bool(res.null_dispersion <= NULL_STABLE_MAX_DISPERSION),
        n_folds=res.n_folds,
        verdict=res.overall_verdict,
    )


def turnover_diagnostic(bars, lookback):
    """Realized turnover and sign-flip rate of the momentum signal.

    The cost a strategy actually pays depends on how much of the book it
    trades, not on the per-trade cost alone. This measures, on the zero-cost
    path, the mean absolute traded notional per bar as a percentage of the
    constant-dollar book and the number of signal sign flips.
    """
    closes = bars.closes_array()
    signals = bt.momentum_signals(closes, lookback=lookback)
    res = bt.run_bars(list(bars), signals, cost_config(0.0))
    traded = [abs(f.shares) * f.price for f in res.trades]
    mean_traded_pct = 100.0 * float(np.mean(traded)) / 1e6 if traded else 0.0
    weights = [s.weight for s in signals[lookback:]]
    flips = sum(1 for a, b in zip(weights, weights[1:]) if a != b)
    return dict(
        mean_traded_notional_pct=round(mean_traded_pct, 4),
        n_fills=len(res.trades),
        n_sign_flips=flips,
        n_bars=len(closes),
    )


def edge_flag(cell):
    """EDGE only for a uniformly positive REGIME_STABLE cell.

    REGIME_STABLE with uniformly negative medians is a stable loss, and
    REGIME_DEPENDENT / CONSISTENT_WITH_NOISE are not positive evidence.
    """
    if cell["verdict"] == "REGIME_STABLE" and all(m > 0 for m in cell["medians"]):
        return "EDGE"
    if cell["verdict"] == "REGIME_STABLE_LOSS":
        return "LOSS"
    return "NO_EDGE"


def classify_asset(cells):
    """Cost-robustness class for one asset across lookbacks and cost levels.

    ROBUST_TO_2X        : EDGE at >= 2 lookbacks at multiplier >= 2.0.
    SURVIVES_CANONICAL  : EDGE at >= 2 lookbacks at 1.0 but not at 2.0.
    ELIMINATED_BY_COST  : zero-cost EDGE at >= 2 lookbacks, none at 1.0.
    NO_EDGE             : no zero-cost EDGE at >= 2 lookbacks.
    """
    def edges_at(multiplier):
        key = f"{multiplier:.1f}"
        return sum(
            1 for lb in LOOKBACKS
            if key in cells[str(lb)] and edge_flag(cells[str(lb)][key]) == "EDGE"
        )

    zero_edges = edges_at(0.0)
    canon_edges = edges_at(1.0)
    double_edges = edges_at(2.0)
    if double_edges >= 2:
        return "ROBUST_TO_2X"
    if canon_edges >= 2:
        return "SURVIVES_CANONICAL"
    if zero_edges >= 2:
        return "ELIMINATED_BY_COST"
    return "NO_EDGE"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", nargs="*", default=None)
    parser.add_argument("--multipliers", nargs="*", type=float, default=None)
    args = parser.parse_args()

    multipliers = tuple(args.multipliers) if args.multipliers else COST_MULTIPLIERS
    for m in multipliers:
        if m not in COST_LABELS:
            raise SystemExit(f"unsupported multiplier {m}; grid is {COST_MULTIPLIERS}")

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

    print("\n=== 3. Leakage review (lookback=5, zero cost) ===")
    target = ["AMZN", "JPM"]
    tickers = {}
    for ticker in target:
        bars, _dates = bt.load_ticker(ticker)
        tickers[ticker] = bars
        closes = bars.closes_array()
        signals = bt.momentum_signals(closes, lookback=5)
        bt.check_signal_integrity(signals, [b.date for b in bars], warmup=0)
        res = bt.run_bars(list(bars), signals, cost_config(0.0))
        bt.check_equity_matches_fills(res.equity_curve, res.trades, closes, 1e6)
        total_return = (res.equity_curve[-1] - 1e6) / 1e6
        print(f"  {ticker}: {bars.n_bars} bars, signals {len(signals)}, "
              f"leakage [PASS], total_return {total_return:+.3f}")
    print("  no-look-ahead: the momentum sign at bar t uses closes[:t] only; the "
          "cost model touches fills, never the signal.")

    print("\n=== 4. Cost grid definition (a-priori, fixed before this run) ===")
    print(f"  canonical realistic cost model: {CANONICAL_COST}")
    print(f"  multipliers: {list(multipliers)} -> "
          f"{[COST_LABELS[m] for m in multipliers]}")
    print(f"  a-priori prediction: {A_PRIORI_PREDICTION}\n")

    all_tickers = {}
    for entry in manifest["entries"]:
        ticker = entry["ticker"]
        if args.assets and ticker not in args.assets:
            continue
        all_tickers[ticker] = bt.load_ticker(ticker)[0]
    ticker_order = list(all_tickers.keys())
    if not ticker_order:
        raise SystemExit("no tickers selected")

    print("=== 5. Cost sensitivity across the collected universe ===")
    print("  cell = (asset, lookback, cost multiplier) through the regime gate; "
          "null = coin-flip benchmark at the same cost level\n")

    per_asset = {}
    for ticker in ticker_order:
        bars = all_tickers[ticker]
        closes = bars.closes_array()
        median_close = float(np.median(closes))
        cells = {}
        for lb in LOOKBACKS:
            cells[str(lb)] = {}
            for m in multipliers:
                cells[str(lb)][f"{m:.1f}"] = cell_result(ticker, bars, lb, m)
        profile = dict(
            cells=cells,
            median_close=round(median_close, 4),
            round_trip_cost_bps={
                f"{m:.1f}": round_trip_cost_bps(m, median_close) for m in multipliers
            },
        )
        profile["cost_class"] = classify_asset(cells)
        profile["null_unstable_cells"] = [
            f"lb{lb}@{m:.1f}"
            for lb in LOOKBACKS
            for m in multipliers
            if not cells[str(lb)][f"{m:.1f}"]["null_stable"]
        ]
        raw_zero = cell_result(ticker, bars, 5, 0.0, round_digits=None)
        raw_high = cell_result(ticker, bars, 5, max(multipliers), round_digits=None)
        drag_bps = 1e4 * (
            float(np.median(raw_zero["medians"]))
            - float(np.median(raw_high["medians"]))
        )
        profile["cost_diagnostic"] = dict(
            lookback=5,
            zero_median_log_return=round(float(np.median(raw_zero["medians"])), 6),
            high_median_log_return=round(float(np.median(raw_high["medians"])), 6),
            high_multiplier=max(multipliers),
            cost_drag_bps=round(drag_bps, 4),
            turnover=turnover_diagnostic(bars, 5),
        )
        per_asset[ticker] = profile
        line = []
        for lb in LOOKBACKS:
            flags = "".join(
                {"EDGE": "E", "LOSS": "L", "NO_EDGE": "."}[edge_flag(cells[str(lb)][f"{m:.1f}"])]
                for m in multipliers
            )
            line.append(f"lb{lb}:{flags}")
        print(f"  {ticker:6s} {' '.join(line)}  class={profile['cost_class']}  "
              f"rt_cost_bps@1x={profile['round_trip_cost_bps']['1.0']}  "
              f"drag@4x={profile['cost_diagnostic']['cost_drag_bps']}bps  "
              f"turnover/bar={profile['cost_diagnostic']['turnover']['mean_traded_notional_pct']}%")

    print("\n  legend: order of flags follows the multiplier grid "
          f"{[COST_LABELS[m] for m in multipliers]}; E=edge, L=stable loss, .=no edge")

    universe = dict(
        ticker_order=ticker_order,
        cost_class_counts={k: 0 for k in
                           ("ROBUST_TO_2X", "SURVIVES_CANONICAL",
                            "ELIMINATED_BY_COST", "NO_EDGE")},
        edge_cell_counts={f"{m:.1f}": 0 for m in multipliers},
        median_candidate_log_return_l5={f"{m:.1f}": [] for m in multipliers},
        median_null_log_return_l5={f"{m:.1f}": [] for m in multipliers},
        cost_drag_bps_l5=[],
        mean_traded_notional_pct_l5=[],
        null_unstable_assets=[],
    )
    for ticker in ticker_order:
        universe["cost_class_counts"][per_asset[ticker]["cost_class"]] += 1
        for lb in LOOKBACKS:
            for m in multipliers:
                if edge_flag(per_asset[ticker]["cells"][str(lb)][f"{m:.1f}"]) == "EDGE":
                    universe["edge_cell_counts"][f"{m:.1f}"] += 1
        for m in multipliers:
            cell = per_asset[ticker]["cells"]["5"][f"{m:.1f}"]
            universe["median_candidate_log_return_l5"][f"{m:.1f}"].append(
                float(np.median(cell["medians"]))
            )
            universe["median_null_log_return_l5"][f"{m:.1f}"].append(
                float(np.median(cell["null_medians"]))
            )
    for key in ("median_candidate_log_return_l5", "median_null_log_return_l5"):
        universe[key] = {
            m: round(float(np.median(v)), 4) if v else None
            for m, v in universe[key].items()
        }
    for ticker in ticker_order:
        diag = per_asset[ticker]["cost_diagnostic"]
        universe["cost_drag_bps_l5"].append(diag["cost_drag_bps"])
        universe["mean_traded_notional_pct_l5"].append(
            diag["turnover"]["mean_traded_notional_pct"]
        )
    universe["median_cost_drag_bps_l5"] = (
        round(float(np.median(universe["cost_drag_bps_l5"])), 4)
        if universe["cost_drag_bps_l5"] else None
    )
    universe["median_mean_traded_notional_pct_l5"] = (
        round(float(np.median(universe["mean_traded_notional_pct_l5"])), 4)
        if universe["mean_traded_notional_pct_l5"] else None
    )
    universe["null_unstable_assets"] = [
        t for t in ticker_order if per_asset[t]["null_unstable_cells"]
    ]
    stable = [t for t in ticker_order if not per_asset[t]["null_unstable_cells"]]
    universe["cost_class_counts_excluding_null_unstable"] = {
        k: sum(1 for t in stable if per_asset[t]["cost_class"] == k)
        for k in ("ROBUST_TO_2X", "SURVIVES_CANONICAL",
                  "ELIMINATED_BY_COST", "NO_EDGE")
    }
    universe["n_assets_excluded_null_unstable"] = len(universe["null_unstable_assets"])
    universe["cost_class_counts_all_assets"] = dict(universe["cost_class_counts"])

    print("\n=== 6. Universe summary ===")
    print(f"  cost classes: {universe['cost_class_counts']}")
    print(f"  EDGE cells (of {len(ticker_order) * len(LOOKBACKS)} per level): "
          f"{universe['edge_cell_counts']}")
    print("  lookback-5 median candidate log return by cost level: "
          f"{universe['median_candidate_log_return_l5']}")
    print("  lookback-5 median null log return by cost level:     "
          f"{universe['median_null_log_return_l5']}")
    print(f"  median cost drag (zero -> {max(multipliers):.1f}x) at lookback 5: "
          f"{universe['median_cost_drag_bps_l5']} bps")
    print(f"  median realized turnover per bar at lookback 5:      "
          f"{universe['median_mean_traded_notional_pct_l5']}% of the book")
    print(f"  null-unstable assets (|null dispersion| > "
          f"{NULL_STABLE_MAX_DISPERSION}): {universe['null_unstable_assets']}")
    print(f"  cost classes excluding null-unstable assets: "
          f"{universe['cost_class_counts_excluding_null_unstable']}")

    h1_falsified = (
        universe["cost_class_counts"]["ROBUST_TO_2X"] >= 4
    )
    h1_falsified_null_stable = (
        universe["cost_class_counts_excluding_null_unstable"]["ROBUST_TO_2X"] >= 4
    )
    print(f"\n  H1 falsification condition (>=4 assets ROBUST_TO_2X): "
          f"{'MET' if h1_falsified else 'NOT MET'}")
    print(f"  H1 falsification on the null-stable subset: "
          f"{'MET' if h1_falsified_null_stable else 'NOT MET'}")

    print("\n=== 7. Determinism (independent recomputation of the target subset) ===")
    subset = {}
    for ticker in target:
        if ticker not in all_tickers:
            continue
        bars = all_tickers[ticker]
        subset[ticker] = {
            str(lb): {f"{m:.1f}": cell_result(ticker, bars, lb, m) for m in multipliers}
            for lb in LOOKBACKS
        }
    out1 = json.dumps(
        {t: {lb: per_asset[t][ "cells"][lb] for lb in subset[t]} for t in subset},
        sort_keys=True,
    )
    out2 = json.dumps(subset, sort_keys=True)
    deterministic = out1 == out2
    print(f"  determinism: r1 == r2: {deterministic}")
    assert deterministic, "non-deterministic output"

    artifact = dict(
        dataset_id=DATASET_ID,
        seed=SEED,
        lookbacks=list(LOOKBACKS),
        cost_multipliers=list(multipliers),
        cost_labels={f"{m:.1f}": COST_LABELS[m] for m in multipliers},
        canonical_cost=CANONICAL_COST,
        a_priori_prediction=A_PRIORI_PREDICTION,
        h1_falsification_condition=(
            ">= 4 of 10 assets classified ROBUST_TO_2X (positive REGIME_STABLE "
            "edge at >= 2 lookbacks at >= 2x canonical cost)"
        ),
        h1_falsified=h1_falsified,
        h1_falsified_null_stable_only=h1_falsified_null_stable,
        cost_robustness_classification=(
            "COST_ROBUST_UNDER_REPOSITORY_MODEL"
            if (h1_falsified and h1_falsified_null_stable)
            else "COST_FRAGILE_UNDER_REPOSITORY_MODEL"
        ),
        power_caveat=(
            "The repository cost model is applied to realized fills, and the "
            "constant-dollar sizing policy trades only the price-drift delta on "
            "most bars, so the measured cost drag over the 0->4x grid is small "
            "relative to the candidate medians. The verdict is therefore a "
            "bounded statement about this cost model and this sizing policy, not "
            "a claim that the edge survives an arbitrary cost level; the "
            "measured drag and turnover are reported so the reader can rescale."
        ),
        null_stability_caveat=(
            "Cells whose matched coin-flip null has a cross-segment median "
            f"dispersion above {NULL_STABLE_MAX_DISPERSION} are flagged "
            "null_stable=false: the null takes +/-1 constant-dollar positions, "
            "so on a low-priced asset a short leg can exceed equity and the "
            "null's log returns become extreme. Those assets are listed in "
            "universe.null_unstable_assets and excluded from "
            "universe.cost_class_counts_excluding_null_unstable; the full-universe "
            "counts are reported alongside so the exclusion is auditable."
        ),
        train=TRAIN, test=TEST, warmup=WARM, overlap=OVERLAP,
        window=WINDOW, n_blocks=N_BLOCKS, min_segment_bars=MIN_SEGMENT_BARS,
        per_asset=per_asset,
        universe=universe,
        determinism=deterministic,
    )
    with open(ARTIFACT_PATH, "w") as f:
        json.dump(artifact, f, indent=2, sort_keys=True)
    print(f"\nartifact written to: {ARTIFACT_PATH}")
    print("NOTE: research/simulation only. No live trading or production "
          "execution. Cost-sensitivity check: exploratory simulation.")
    return 0


if __name__ == "__main__":
    sys.exit(main())