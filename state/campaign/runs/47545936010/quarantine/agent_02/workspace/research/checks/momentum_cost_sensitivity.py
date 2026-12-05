"""Cost-sensitivity of the short-horizon momentum edge on the collected universe.

Background: momentum (long the previous N-day return, hold 1 day, daily
rebalance) was admitted as candidate positive evidence (activation 37318950814)
and shown lookback-robust across {3, 5, 10} at ZERO cost (activation
37361000967). Every momentum run to date used ``BacktestConfig()`` (no
commission, no slippage). Because the rule rebalances daily, its turnover is
high, so the decision-relevant open question is whether the positive
REGIME_STABLE medians survive the repository's existing REALISTIC transaction
cost model and a conservative multiple of it.

This check is BOUNDED and PREDECLARED (fixed before any cost result is seen):

  * Lookbacks: 3, 5, 10 (unchanged from the admitted lookback sweep).
  * Universe: the 10 collected tickers (unchanged; no expansion, no leverage).
  * Cost grid (a-priori, not tuned):
      - zero          : BacktestConfig()  (reference; reproduces prior runs)
      - realistic     : commission_per_trade=2.0, commission_per_share=0.003,
                        slippage_cents=2.0, slippage_proportional=0.0005
                        (the repository's canonical "realistic costs" config,
                        identical to examples/ma_crossover_real_data.py)
      - conservative_2x: every realistic component doubled
                        (commission_per_trade=4.0, commission_per_share=0.006,
                        slippage_cents=4.0, slippage_proportional=0.0010)
  * Matched null: each (cost, lookback, asset) cell is judged against the
    framework's coin-flip null run under the SAME ``cfg`` (stress_segments
    threads ``cfg`` into both the candidate sweep and ``noise_benchmark``), so
    candidate and null are cost-matched.

Cost-robustness classification (predeclared rule, per asset x lookback,
computed from UNROUNDED medians so it is not a decimal-rounding artifact):

  positive_edge(cost) := verdict == "REGIME_STABLE" and all(medians > 0)
  zero_edge           := positive_edge(zero)
  classification:
      NO_ZERO_EDGE : not zero_edge (nothing to stress)
      COST_ROBUST  : zero_edge and positive_edge(realistic)
                     and positive_edge(conservative_2x)
      COST_FRAGILE : zero_edge but the positive REGIME_STABLE edge is lost at
                     realistic or conservative_2x

Turnover note: the engine sizes positions from a FIXED initial-capital notional
(target_shares = weight * target_exposure * initial_capital / close), so a
constant-weight signal only trades price drift plus sign flips. The check
reports the realized median per-fold turnover under the realistic config so the
cost-drag magnitude is explicit and not hidden by decimal rounding.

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

# Predeclared cost grid (name -> BacktestConfig). Fixed a-priori.
COST_GRID = [
    ("zero", bt.BacktestConfig()),
    ("realistic", bt.BacktestConfig(
        commission_per_trade=2.0,
        commission_per_share=0.003,
        slippage_cents=2.0,
        slippage_proportional=0.0005,
    )),
    ("conservative_2x", bt.BacktestConfig(
        commission_per_trade=4.0,
        commission_per_share=0.006,
        slippage_cents=4.0,
        slippage_proportional=0.0010,
    )),
]
COST_NAMES = [name for name, _ in COST_GRID]
COST_CFG = dict(COST_GRID)
REALISTIC = "realistic"

ARTIFACT_DIR = Path.cwd() / "state" / "check_artifacts"
ARTIFACT_PATH = ARTIFACT_DIR / "momentum_cost_sensitivity_results.json"


def segments_from_labels(labels, min_segment_bars):
    """Contiguous runs of equal labels, keeping runs >= min_segment_bars."""
    runs = []
    cur = labels[0]
    start = 0
    for i in range(1, len(labels)):
        if labels[i] != cur:
            if i - start >= min_segment_bars:
                runs.append((cur, start, i))
            cur = labels[i]
            start = i
    if len(labels) - start >= min_segment_bars:
        runs.append((cur, start, len(labels)))
    return runs


def segment_result(ticker, bars, lookback, cfg):
    """Authoritative regime-stability result for one ticker, lookback and cost.

    Uses the framework ``stress_segments`` gate (same path as the admitted
    momentum checks). Medians/nulls are kept unrounded for classification and
    rounded only for the artifact.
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
        cfg=cfg,
        periods_per_year=252,
        min_segment_bars=MIN_SEGMENT_BARS,
    )
    return dict(
        segments=[s.name for s in res.scenarios],
        medians=[float(s.baseline_median_log_return) for s in res.scenarios],
        null_medians=[float(s.noise_median_log_return) for s in res.scenarios],
        candidate_dispersion=float(res.candidate_dispersion),
        null_dispersion=float(res.null_dispersion),
        n_folds=res.n_folds,
        verdict=res.overall_verdict,
    )


def turnover_stats(bars, lookback, cfg):
    """Median per-fold turnover and mean trades/fold under ``cfg`` (mechanism)."""
    closes = bars.closes_array()
    labels = bt.volatility_blocks(closes, n_blocks=N_BLOCKS, window=WINDOW)
    runs = segments_from_labels(labels, MIN_SEGMENT_BARS)
    bars_list = list(bars)
    sig = bt.momentum_signals(closes, lookback=lookback)
    turnovers = []
    n_trades = []
    for _name, s, e in runs:
        res = bt.walk_forward(
            bars_list[s:e], sig[s:e], train_window=TRAIN, test_window=TEST,
            warmup=WARM, overlap_window=OVERLAP, cfg=cfg)
        for f in res.folds:
            turnovers.append(float(f.metrics["turnover_ratio"]))
            n_trades.append(int(f.metrics["n_trades"]))
    return dict(
        median_turnover=round(float(np.median(turnovers)), 4) if turnovers else None,
        mean_trades=round(float(np.mean(n_trades)), 2) if n_trades else None,
        n_folds=len(turnovers),
    )


def is_positive_edge(cell):
    """A positive, regime-stable edge: REGIME_STABLE with all medians > 0."""
    return cell["verdict"] == "REGIME_STABLE" and all(m > 0 for m in cell["medians"])


def classify(profile):
    """Predeclared cost-robustness classification for one asset x lookback.

    profile: {cost_name: cell}. Returns (classification, detail dict).
    """
    zero_edge = is_positive_edge(profile["zero"])
    if not zero_edge:
        return "NO_ZERO_EDGE", {"zero_edge": False}
    realistic_edge = is_positive_edge(profile["realistic"])
    cons_edge = is_positive_edge(profile["conservative_2x"])
    cls = "COST_ROBUST" if (realistic_edge and cons_edge) else "COST_FRAGILE"
    return cls, {
        "zero_edge": True,
        "realistic_edge": realistic_edge,
        "conservative_2x_edge": cons_edge,
    }


def r6(x):
    return [round(float(v), 6) for v in x]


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

    print("\n=== 4. Cost grid (predeclared) ===")
    for name, cfg in COST_GRID:
        print(f"  {name:16s} commission_per_trade={cfg.commission_per_trade} "
              f"commission_per_share={cfg.commission_per_share} "
              f"slippage_cents={cfg.slippage_cents} "
              f"slippage_proportional={cfg.slippage_proportional}")
    print(f"  lookbacks={list(LOOKBACKS)} | walk-forward train={TRAIN}d/test={TEST}d/"
          f"warmup={WARM}d/overlap={OVERLAP}d | {N_BLOCKS} volatility blocks | "
          f"min {MIN_SEGMENT_BARS} bars/segment | matched coin-flip null per cell")

    all_tickers = {}
    for entry in manifest["entries"]:
        ticker = entry["ticker"]
        all_tickers[ticker] = bt.load_ticker(ticker)[0]
    ticker_order = list(all_tickers.keys())

    print("\n=== 5. Momentum cost-sensitivity sweep (cost x lookback x universe) ===")
    results = {name: {lb: {} for lb in LOOKBACKS} for name in COST_NAMES}
    for name, cfg in COST_GRID:
        for lb in LOOKBACKS:
            for ticker in ticker_order:
                results[name][lb][ticker] = segment_result(ticker, all_tickers[ticker], lb, cfg)
        print(f"  cost={name}: completed all lookbacks x {len(ticker_order)} tickers")

    # Turnover mechanism note under the realistic config.
    turnover = {lb: {} for lb in LOOKBACKS}
    for lb in LOOKBACKS:
        for ticker in ticker_order:
            turnover[lb][ticker] = turnover_stats(all_tickers[ticker], lb, COST_CFG[REALISTIC])

    # Classify per (ticker, lookback) and aggregate.
    per_asset = {}
    class_counts = {"COST_ROBUST": 0, "COST_FRAGILE": 0, "NO_ZERO_EDGE": 0}
    class_by_lookback = {lb: {"COST_ROBUST": 0, "COST_FRAGILE": 0, "NO_ZERO_EDGE": 0}
                         for lb in LOOKBACKS}
    for ticker in ticker_order:
        per_asset[ticker] = {}
        for lb in LOOKBACKS:
            profile = {name: results[name][lb][ticker] for name in COST_NAMES}
            cls, detail = classify(profile)
            class_counts[cls] += 1
            class_by_lookback[lb][cls] += 1
            zero_med = profile["zero"]["medians"]
            real_med = profile["realistic"]["medians"]
            cons_med = profile["conservative_2x"]["medians"]
            real_erosion = [r - z for r, z in zip(real_med, zero_med)]
            cons_erosion = [c - z for c, z in zip(cons_med, zero_med)]
            per_asset[ticker][str(lb)] = {
                "profile": {name: {
                    "segments": profile[name]["segments"],
                    "medians": r6(profile[name]["medians"]),
                    "null_medians": r6(profile[name]["null_medians"]),
                    "candidate_dispersion": round(profile[name]["candidate_dispersion"], 6),
                    "null_dispersion": round(profile[name]["null_dispersion"], 6),
                    "n_folds": profile[name]["n_folds"],
                    "verdict": profile[name]["verdict"],
                } for name in COST_NAMES},
                "erosion": {
                    "realistic_minus_zero": r6(real_erosion),
                    "conservative_2x_minus_zero": r6(cons_erosion),
                },
                "max_abs_erosion": round(max([abs(x) for x in real_erosion + cons_erosion] or [0.0]), 6),
                "candidate_medians_stay_positive": {
                    "realistic": all(m > 0 for m in real_med),
                    "conservative_2x": all(m > 0 for m in cons_med),
                },
                "turnover_realistic": turnover[lb][ticker],
                "classification": cls,
                "detail": detail,
            }

    print("\n  Per-asset cost-robustness (zero -> realistic -> conservative_2x medians):")
    for ticker in ticker_order:
        for lb in LOOKBACKS:
            entry = per_asset[ticker][str(lb)]
            prof = entry["profile"]
            meds = " | ".join(
                "{}:{:+.4f}({})".format(name, prof[name]["medians"][0], prof[name]["verdict"])
                for name in COST_NAMES
            )
            print("    {:6s} lb={:<2d} {:<12s} {}".format(
                ticker, lb, entry["classification"], meds))

    print("\n  Cost-robustness counts (asset x lookback cells): {}".format(class_counts))
    for lb in LOOKBACKS:
        print("    lookback {}: {}".format(lb, class_by_lookback[lb]))

    # Determinism: rerun the AMZN/JPM subset under all costs/lookbacks.
    res2 = {name: {lb: {t: segment_result(t, tickers[t], lb, cfg) for t in target}
                   for lb in LOOKBACKS}
            for name, cfg in COST_GRID}
    out1 = json.dumps({name: {lb: {t: results[name][lb][t] for t in target}
                              for lb in LOOKBACKS}
                       for name in COST_NAMES}, sort_keys=True)
    out2 = json.dumps(res2, sort_keys=True)
    print("\n  determinism: r1 == r2: {}".format(out1 == out2))
    assert out1 == out2, "non-deterministic output"

    artifact = dict(
        dataset_id=DATASET_ID,
        seed=SEED,
        lookbacks=list(LOOKBACKS),
        train=TRAIN, test=TEST, warmup=WARM, overlap=OVERLAP,
        window=WINDOW, n_blocks=N_BLOCKS, min_segment_bars=MIN_SEGMENT_BARS,
        cost_grid=[dict(
            name=name,
            commission_per_trade=cfg.commission_per_trade,
            commission_per_share=cfg.commission_per_share,
            slippage_cents=cfg.slippage_cents,
            slippage_proportional=cfg.slippage_proportional,
        ) for name, cfg in COST_GRID],
        classification_rule=(
            "positive_edge(cost) := verdict=='REGIME_STABLE' and all(medians>0); "
            "NO_ZERO_EDGE if not positive_edge(zero); "
            "COST_ROBUST if positive_edge(zero) and positive_edge(realistic) "
            "and positive_edge(conservative_2x); else COST_FRAGILE"),
        class_counts=class_counts,
        class_by_lookback={str(lb): class_by_lookback[lb] for lb in LOOKBACKS},
        per_asset=per_asset,
        ticker_order=ticker_order,
        notes=(
            "Engine uses fixed initial-capital notional sizing, so a "
            "constant-weight momentum signal trades only price drift plus sign "
            "flips; median per-fold turnover under the realistic config is "
            "reported per cell (turnover_realistic) so the cost drag is explicit "
            "rather than hidden by rounding."),
        post_hoc_diagnostic=(
            "LABEL-CONFOUND OBSERVATION (post-hoc, does not alter the predeclared "
            "classification): the candidate medians are near-cost-insensitive "
            "(max_abs_erosion ~1e-4 for most cells) while the matched coin-flip "
            "null's dispersion changes materially with cost because the random "
            "signal trades heavily. Because the REGIME_STABLE vs REGIME_DEPENDENT "
            "verdict compares candidate dispersion to 2x the null dispersion, a "
            "cost-induced change in the NULL dispersion can flip the verdict "
            "without the candidate losing its edge. The single COST_FRAGILE cell "
            "(MSFT lookback 5) is such a null-dispersion flip: its candidate "
            "medians stay positive and essentially unchanged (erosion ~5e-5) while "
            "the null dispersion shrinks. Read the verdict alongside the medians, "
            "erosion, and dispersions; do not read COST_FRAGILE alone as a dead "
            "edge."),
    )
    with open(ARTIFACT_PATH, "w") as f:
        json.dump(artifact, f, indent=2, sort_keys=True)
    print("\n  artifact written to: {}".format(ARTIFACT_PATH))
    print("NOTE: research/simulation only. No live trading or production "
          "execution. Momentum cost-sensitivity on the collected universe: "
          "exploratory simulation.")
    return 0


if __name__ == "__main__":
    sys.exit(main())