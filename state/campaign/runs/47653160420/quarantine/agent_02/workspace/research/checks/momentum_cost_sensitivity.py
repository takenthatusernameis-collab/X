"""Real-data transaction-cost sensitivity of the short-horizon momentum edge.

Objective (focused task R-001): decide whether the candidate positive momentum
evidence (lookback 3 / 5 / 10; `research/checks/momentum.py` and
`research/checks/momentum_lookback_sweep.py`) survives conservative
transaction-cost stress on the collected 10-asset universe.

Why this is decision-relevant: every prior momentum artifact was produced at
ZERO cost (the default `BacktestConfig`). Momentum here is a 1-day-ahead bet on
the previous N-day return, rebalanced DAILY, so it is a high-turnover strategy.
A positive zero-cost edge that is fully consumed by realistic costs would be a
backtest artifact, not a tradable edge. This check quantifies that.

Design (fixed a-priori, NOT tuned to any cost outcome):

* Universe: the existing 10 collected tickers (unchanged).
* Signal: `bt.momentum_signals` (long previous N-day return, hold 1 day, daily
  rebalance) for lookback in {3, 5, 10} (unchanged).
* Windows: walk-forward per segment train=252 / test=84 / warmup=60 /
  overlap=60, 4 contiguous volatility blocks, min 400 bars/segment (identical
  to the lookback sweep, so the zero-cost column is cross-checkable).
* Predeclared cost grid (3 levels, ordered):
    - "zero"        : BacktestConfig()  (reference; must reproduce the prior
                       zero-cost artifacts exactly).
    - "realistic"   : commission_per_trade=2.0, commission_per_share=0.003,
                       slippage_cents=2.0, slippage_proportional=0.0005.
                       This is the repository's EXISTING realistic cost model
                       (examples/ma_crossover.py, examples/volatility_regime_filter.py,
                       examples/ma_crossover_real_data.py).
    - "conservative": exactly 2x the realistic model (commission_per_trade=4.0,
                       commission_per_share=0.006, slippage_cents=4.0,
                       slippage_proportional=0.001) -- a bounded stress for
                       liquid large-caps.
* Matched null: the coin-flip null inside `stress_segments` is run with the
  SAME `cfg` as the candidate, so candidate and null face identical costs. The
  question is whether the candidate's edge exceeds random trading under the
  same cost model.

Per-asset cost classification (documented rule, re-derived by the verifier):
    has_edge(level) := at least one lookback shows a positive REGIME_STABLE edge
                       (verdict REGIME_STABLE with all segment medians > 0).
    NO_EDGE         : no positive edge even at zero cost.
    COST_ELIMINATED : positive edge at zero cost but none at realistic cost.
    COST_FRAGILE    : edge survives realistic cost but is lost at conservative.
    COST_ROBUST     : edge survives BOTH realistic and conservative cost.

Null-independent cross-check (reported alongside, because the framework's
coin-flip null is a SINGLE fixed random sequence whose fold dispersion can
swing under costs via the engine's negative-cash / initial-capital sizing):
    candidate_median_drag[level] := max over lookbacks/segments of
        |zero-cost segment median - level segment median|.
    cost_drag_class := COST_INSENSITIVE if the conservative drag < DRAG_TOL
        (0.01 = 1 percentage point per fold) else COST_SENSITIVE.
This measures cost erosion of the CANDIDATE medians directly, without relying
on the null.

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
DRAG_TOL = 0.01
ARTIFACT_DIR = Path.cwd() / "state" / "check_artifacts"
ARTIFACT_PATH = ARTIFACT_DIR / "momentum_cost_sensitivity_results.json"

# Predeclared cost grid (ordered). The "realistic" entry is the repository's
# existing realistic cost model; "conservative" is exactly 2x that model.
COST_GRID = [
    ("zero", bt.BacktestConfig()),
    ("realistic", bt.BacktestConfig(
        commission_per_trade=2.0,
        commission_per_share=0.003,
        slippage_cents=2.0,
        slippage_proportional=0.0005,
    )),
    ("conservative", bt.BacktestConfig(
        commission_per_trade=4.0,
        commission_per_share=0.006,
        slippage_cents=4.0,
        slippage_proportional=0.001,
    )),
]
COST_LABELS = [label for label, _ in COST_GRID]


def _cost_params(cfg: bt.BacktestConfig) -> dict:
    return dict(
        commission_per_trade=cfg.commission_per_trade,
        commission_per_share=cfg.commission_per_share,
        slippage_cents=cfg.slippage_cents,
        slippage_proportional=cfg.slippage_proportional,
    )


def segment_result(ticker, bars, lookback, cfg):
    """Walk-forward regime-stability result for one ticker/lookback/cost level.

    Uses `stress_segments` with the given cost config; the matched coin-flip
    null is produced inside `stress_segments` under the SAME cfg.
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


def lookback_verdict(sr):
    """EDGE / LOSS / NO_EDGE for one lookback's scenario result."""
    if sr["verdict"] == "REGIME_STABLE" and all(m > 0 for m in sr["medians"]):
        return "EDGE"
    if sr["verdict"] == "REGIME_STABLE_LOSS":
        return "LOSS"
    return "NO_EDGE"


def classify_cost(edge_by_cost):
    """Per-asset cost-robustness class from {cost_label: {lookback: verdict}}."""
    def has_edge(level):
        return any(v == "EDGE" for v in edge_by_cost[level].values())

    if not has_edge("zero"):
        return "NO_EDGE"
    if has_edge("realistic") and has_edge("conservative"):
        return "COST_ROBUST"
    if has_edge("realistic") and not has_edge("conservative"):
        return "COST_FRAGILE"
    return "COST_ELIMINATED"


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

    print("\n=== 3. Leakage review per asset (lookback=5, realistic cost) ===")
    target = ["AMZN", "JPM"]
    tickers = {}
    realistic_cfg = dict(COST_GRID)["realistic"]
    for ticker in target:
        bars, dates = bt.load_ticker(ticker)
        tickers[ticker] = bars
        closes = bars.closes_array()
        signals = bt.momentum_signals(closes, lookback=5)
        bt.check_signal_integrity(signals, [b.date for b in bars], warmup=0)
        res = bt.run_bars(list(bars), signals, realistic_cfg)
        bt.check_equity_matches_fills(res.equity_curve, res.trades, closes, 1e6)
        total_return = (res.equity_curve[-1] - 1e6) / 1e6
        print(f"  {ticker}: {bars.n_bars} bars, momentum signals {len(signals)}, "
              f"leakage [PASS], net total_return(realistic) {total_return:+.3f}")
    print("  no-look-ahead: momentum sign at bar t uses closes[:t] only; "
          "costs applied to every round trip via the engine fill model.")

    print("\n=== 4. Cost grid (predeclared, ordered) ===")
    for label, cfg in COST_GRID:
        print(f"  {label:12s}: {_cost_params(cfg)}")
    print("  Matched null: the coin-flip null inside stress_segments uses the "
          "SAME cfg as the candidate.\n")

    # Full-universe sweep: [cost_label][lookback][ticker].
    all_tickers = {}
    for entry in manifest["entries"]:
        ticker = entry["ticker"]
        all_tickers[ticker] = bt.load_ticker(ticker)[0]
    ticker_order = list(all_tickers.keys())

    results = {}
    for label, cfg in COST_GRID:
        results[label] = {
            str(lb): {t: segment_result(t, all_tickers[t], lb, cfg) for t in ticker_order}
            for lb in LOOKBACKS
        }
        print(f"  computed cost level '{label}' for lookbacks {LOOKBACKS} x {len(ticker_order)} tickers")

    # Per-asset classification + per-cost edge lookbacks.
    per_asset = {}
    class_counts = {k: 0 for k in
                    ("NO_EDGE", "COST_ELIMINATED", "COST_FRAGILE", "COST_ROBUST")}
    edge_counts_by_cost = {label: {lb: 0 for lb in LOOKBACKS} for label in COST_LABELS}
    for ticker in ticker_order:
        edge_by_cost = {}
        profile = {}
        for label in COST_LABELS:
            lb_verdicts = {}
            for lb in LOOKBACKS:
                v = lookback_verdict(results[label][str(lb)][ticker])
                lb_verdicts[str(lb)] = v
                if v == "EDGE":
                    edge_counts_by_cost[label][lb] += 1
            edge_by_cost[label] = lb_verdicts
            profile[label] = dict(
                lookback_verdicts=lb_verdicts,
                lookback_medians={str(lb): results[label][str(lb)][ticker]["medians"]
                                  for lb in LOOKBACKS},
                lookback_null_medians={str(lb): results[label][str(lb)][ticker]["null_medians"]
                                       for lb in LOOKBACKS},
                verdicts={str(lb): results[label][str(lb)][ticker]["verdict"]
                          for lb in LOOKBACKS},
            )
        cls = classify_cost(edge_by_cost)
        class_counts[cls] += 1
        profile["cost_class"] = cls
        profile["edge_by_cost"] = edge_by_cost

        # Null-independent candidate-median cost drag vs the zero-cost column.
        drag = {}
        for label in ("realistic", "conservative"):
            max_change = 0.0
            for lb in LOOKBACKS:
                z = results["zero"][str(lb)][ticker]["medians"]
                lv = results[label][str(lb)][ticker]["medians"]
                for a, b in zip(z, lv):
                    max_change = max(max_change, abs(a - b))
            drag[label] = round(max_change, 3)
        profile["candidate_median_drag"] = drag
        profile["cost_drag_class"] = (
            "COST_INSENSITIVE" if drag["conservative"] < DRAG_TOL else "COST_SENSITIVE")
        per_asset[ticker] = profile

    print("\n=== 5. Per-asset cost classification ===")
    for ticker in ticker_order:
        p = per_asset[ticker]
        parts = []
        for label in COST_LABELS:
            ebs = ",".join(f"{lb}:{p['edge_by_cost'][label][lb]}"
                           for lb in map(str, LOOKBACKS))
            parts.append(f"{label}[{ebs}]")
        print(f"  {ticker:6s} {p['cost_class']:16s} drag={p['candidate_median_drag']} "
              f"{p['cost_drag_class']:16s} " + " ".join(parts))

    drag_counts = {k: 0 for k in ("COST_INSENSITIVE", "COST_SENSITIVE")}
    for ticker in ticker_order:
        drag_counts[per_asset[ticker]["cost_drag_class"]] += 1
    print("\n  cost-class counts across universe: " +
          ", ".join(f"{k}={class_counts[k]}" for k in
                    ("COST_ROBUST", "COST_FRAGILE", "COST_ELIMINATED", "NO_EDGE")))
    print("  null-independent candidate-median drag classes: " +
          ", ".join(f"{k}={drag_counts[k]}" for k in
                    ("COST_INSENSITIVE", "COST_SENSITIVE")) +
          f" (tol {DRAG_TOL})")
    print("  per-cost/lookback EDGE counts across universe:")
    for label in COST_LABELS:
        print(f"    {label:12s}: " +
              ", ".join(f"lb{lb}={edge_counts_by_cost[label][lb]}" for lb in LOOKBACKS))

    # Determinism: rerun the target subset at all lookbacks and cost levels.
    res2 = {label: {lb: {t: segment_result(t, tickers[t], lb, dict(COST_GRID)[label])
                         for t in target}
                    for lb in LOOKBACKS}
            for label, _ in COST_GRID}
    out1 = json.dumps({label: {str(lb): {t: results[label][str(lb)][t] for t in target}
                               for lb in LOOKBACKS} for label, _ in COST_GRID},
                      sort_keys=True)
    out2 = json.dumps({label: {str(lb): res2[label][lb] for lb in LOOKBACKS}
                       for label, _ in COST_GRID}, sort_keys=True)
    determ = out1 == out2
    print("\ndeterminism: r1 == r2: {}".format(determ))
    assert determ, "non-deterministic output"

    artifact = dict(
        dataset_id=DATASET_ID,
        seed=SEED,
        lookbacks=list(LOOKBACKS),
        train=TRAIN, test=TEST, warmup=WARM, overlap=OVERLAP,
        window=WINDOW, n_blocks=N_BLOCKS, min_segment_bars=MIN_SEGMENT_BARS,
        cost_grid=[dict(label=label, params=_cost_params(cfg)) for label, cfg in COST_GRID],
        cost_labels=COST_LABELS,
        drag_tol=DRAG_TOL,
        per_asset=per_asset,
        universe=dict(
            ticker_order=ticker_order,
            cost_class_counts=class_counts,
            drag_class_counts=drag_counts,
            edge_counts_by_cost=edge_counts_by_cost,
        ),
        determinism=bool(determ),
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