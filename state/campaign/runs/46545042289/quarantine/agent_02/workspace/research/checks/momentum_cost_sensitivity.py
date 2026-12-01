"""Real-data transaction-cost sensitivity of the qualified momentum edge.

Objective (task R-001): decide whether the short-horizon momentum edge that was
ADMITTED AS CANDIDATE POSITIVE EVIDENCE (`research/checks/momentum.py`,
activation 37318950814; lookback sweep 37361000967) survives conservative
transaction-cost stress on the collected 10-asset universe.

Why this is the decision-relevant qualification: the momentum signal is a
mechanical 1-day-ahead bet rebalanced DAILY (long/short the previous N-day
return, hold 1 day). Daily rebalancing of a +/-1 constant-dollar position has
very high turnover, so realistic commissions + slippage can dominate the
per-fold edge. The lookback sweep and the horizon sweep established that the
edge is robust to the lookback and horizon parameters; cost robustness is the
remaining qualification that decides whether momentum is decision-grade or a
cost artifact.

Method (fixed a-priori, NOT tuned to results):
  * Universe: the existing 10 collected tickers (unchanged).
  * Signal: `bt.momentum_signals(closes, lookback=N)`, long the previous N-day
    return, hold 1 day, daily rebalance (unchanged implementation).
  * Lookbacks: {3, 5, 10} (unchanged from the lookback sweep).
  * Walk-forward per volatility segment: train=252 / test=84 / warmup=60 /
    overlap=60, min 400 bars/segment, 4 contiguous volatility blocks (unchanged).
  * Cost grid (predeclared, three levels):
      - zero        : BacktestConfig() (reproduces the existing lookback sweep;
                      used as the cross-consistency baseline).
      - realistic   : the repository's canonical realistic cost model, taken
                      verbatim from `examples/ma_crossover.py`:
                      commission_per_trade=2.0, commission_per_share=0.003,
                      slippage_cents=2.0, slippage_proportional=0.0005.
      - conservative: 2x the realistic model (commission_per_trade=4.0,
                      commission_per_share=0.006, slippage_cents=4.0,
                      slippage_proportional=0.001).
  * Matched null: each (lookback, cost) cell is judged against a coin-flip null
    run on the SAME segments with the SAME cost cfg (`stress_segments` forwards
    `cfg` to both the candidate sweep and `noise_benchmark`), so the null bears
    the same cost drag as the candidate.

A-priori falsification prediction (recorded before results):
  Because daily rebalancing produces ~100-200% notional turnover per bar, the
  realistic cost model imposes a very large annual drag that is expected to
  exceed the per-fold edge magnitude. PREDICTION: the positive REGIME_STABLE
  edge present at zero cost is ERASED at the realistic cost level for most or
  all assets (COST_ERASED dominant). Falsifier: if COST_ROBUST dominates (the
  edge survives realistic costs at >= 2 lookbacks), the prediction is REJECTED
  and momentum is a strong, cost-surviving candidate.

Cost-robustness classification (per asset, fixed rule):
  edge_present(lookback, cost) := verdict == REGIME_STABLE and all medians > 0.
  zero_edge_lookbacks / real_edge_lookbacks / cons_edge_lookbacks := counts of
  lookbacks with edge_present at the zero / realistic / conservative level.
    COST_ROBUST  : real_edge_lookbacks >= 2  (edge survives realistic costs).
    COST_ERASED  : zero_edge_lookbacks >= 2 and real_edge_lookbacks < 2.
    NO_EDGE      : zero_edge_lookbacks < 2  (no robust edge even without costs).
  conservative_robust := cons_edge_lookbacks >= 2 (stricter 2x-cost survival).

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
MOM_LOOKBACK_ARTIFACT = ARTIFACT_DIR / "momentum_lookback_sweep_results.json"

# Predeclared cost grid (a-priori). Realistic values are copied verbatim from
# examples/ma_crossover.py; conservative is exactly 2x realistic.
COST_LEVELS = {
    "zero": dict(
        commission_per_trade=0.0, commission_per_share=0.0,
        slippage_cents=0.0, slippage_proportional=0.0,
    ),
    "realistic": dict(
        commission_per_trade=2.0, commission_per_share=0.003,
        slippage_cents=2.0, slippage_proportional=0.0005,
    ),
    "conservative": dict(
        commission_per_trade=4.0, commission_per_share=0.006,
        slippage_cents=4.0, slippage_proportional=0.001,
    ),
}
COST_ORDER = ("zero", "realistic", "conservative")

A_PRIORI_PREDICTION = (
    "Daily-rebalanced +/-1 momentum has ~100-200% notional turnover per bar; "
    "the realistic cost model is expected to ERASE the zero-cost "
    "REGIME_STABLE edge for most/all assets (COST_ERASED dominant). "
    "Falsifier: COST_ROBUST dominance (edge survives realistic costs at >=2 "
    "lookbacks) would reject this prediction."
)


def cost_cfg(level):
    """BacktestConfig for a named cost level (initial_capital/target match the
    existing momentum checks: 1e6, target_exposure 1.0)."""
    c = COST_LEVELS[level]
    return bt.BacktestConfig(
        initial_capital=1e6,
        target_exposure=1.0,
        commission_per_trade=c["commission_per_trade"],
        commission_per_share=c["commission_per_share"],
        slippage_cents=c["slippage_cents"],
        slippage_proportional=c["slippage_proportional"],
    )


def segment_result(ticker, bars, lookback, cfg):
    """Walk-forward regime-stability result for one ticker/lookback/cost."""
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


def edge_present(sr):
    """A positive REGIME_STABLE edge: stable verdict with every median > 0."""
    return sr["verdict"] == "REGIME_STABLE" and all(m > 0 for m in sr["medians"])


def classify(zero_prof, real_prof, cons_prof):
    """Fixed cost-robustness classification for one asset (see module docstring)."""
    z = sum(1 for lb in LOOKBACKS if edge_present(zero_prof[str(lb)]))
    r = sum(1 for lb in LOOKBACKS if edge_present(real_prof[str(lb)]))
    c = sum(1 for lb in LOOKBACKS if edge_present(cons_prof[str(lb)]))
    if r >= 2:
        verdict = "COST_ROBUST"
    elif z >= 2 and r < 2:
        verdict = "COST_ERASED"
    else:
        verdict = "NO_EDGE"
    return dict(
        zero_edge_lookbacks=z,
        real_edge_lookbacks=r,
        cons_edge_lookbacks=c,
        cost_robustness=verdict,
        conservative_robust=(c >= 2),
    )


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
    real_cfg = cost_cfg("realistic")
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
    print("  no-look-ahead: momentum sign at bar t uses closes[:t] only; "
          "costs applied to every fill (commission + fixed + proportional slippage).")

    print("\n=== 4. Cost grid (zero / realistic / conservative) x lookback (3/5/10) ===")
    print("  Params: walk-forward per segment train={}d / test={}d / warmup={}d / "
          "overlap={}d, min {} bars/segment, {} contiguous volatility blocks, "
          "matched coin-flip null on the same segments with the same cost cfg\n".format(
              TRAIN, TEST, WARM, OVERLAP, MIN_SEGMENT_BARS, N_BLOCKS))
    for name in COST_ORDER:
        c = COST_LEVELS[name]
        print("  cost[{}] = commission ${:.2f}/trade + ${:.3f}/share, "
              "slippage {:.1f}c + {:.1%} proportional".format(
                  name, c["commission_per_trade"], c["commission_per_share"],
                  c["slippage_cents"], c["slippage_proportional"]))
    print("  a-priori prediction: {}".format(A_PRIORI_PREDICTION))
    print("")

    all_tickers = {}
    for entry in manifest["entries"]:
        ticker = entry["ticker"]
        all_tickers[ticker] = bt.load_ticker(ticker)[0]
    ticker_order = list(all_tickers.keys())

    # grid[cost][lookback][ticker] = segment result.
    grid = {}
    for name in COST_ORDER:
        cfg = cost_cfg(name)
        grid[name] = {}
        for lb in LOOKBACKS:
            grid[name][str(lb)] = {
                t: segment_result(t, all_tickers[t], lb, cfg) for t in ticker_order
            }
            counts = {}
            for t in ticker_order:
                v = grid[name][str(lb)][t]["verdict"]
                counts[v] = counts.get(v, 0) + 1
            print("  cost={:12s} lookback={:2d} verdict counts: {}".format(name, lb, counts))
    print("")

    # Per-asset cost-robustness classification.
    per_asset = {}
    rob_counts = {"COST_ROBUST": 0, "COST_ERASED": 0, "NO_EDGE": 0}
    cons_robust_count = 0
    for t in ticker_order:
        zero_prof = {str(lb): grid["zero"][str(lb)][t] for lb in LOOKBACKS}
        real_prof = {str(lb): grid["realistic"][str(lb)][t] for lb in LOOKBACKS}
        cons_prof = {str(lb): grid["conservative"][str(lb)][t] for lb in LOOKBACKS}
        cls = classify(zero_prof, real_prof, cons_prof)
        rob_counts[cls["cost_robustness"]] += 1
        if cls["conservative_robust"]:
            cons_robust_count += 1
        per_asset[t] = dict(
            zero_edge_lookbacks=cls["zero_edge_lookbacks"],
            real_edge_lookbacks=cls["real_edge_lookbacks"],
            cons_edge_lookbacks=cls["cons_edge_lookbacks"],
            cost_robustness=cls["cost_robustness"],
            conservative_robust=cls["conservative_robust"],
            zero_medians={str(lb): grid["zero"][str(lb)][t]["medians"] for lb in LOOKBACKS},
            real_medians={str(lb): grid["realistic"][str(lb)][t]["medians"] for lb in LOOKBACKS},
            cons_medians={str(lb): grid["conservative"][str(lb)][t]["medians"] for lb in LOOKBACKS},
            zero_verdicts={str(lb): grid["zero"][str(lb)][t]["verdict"] for lb in LOOKBACKS},
            real_verdicts={str(lb): grid["realistic"][str(lb)][t]["verdict"] for lb in LOOKBACKS},
            cons_verdicts={str(lb): grid["conservative"][str(lb)][t]["verdict"] for lb in LOOKBACKS},
        )

    print("=== 5. Per-asset cost-robustness classification ===")
    print("  {:6s} {:>5s} {:>5s} {:>5s}  {:<12s} cons_robust".format(
        "tkr", "z_ed", "r_ed", "c_ed", "class"))
    for t in ticker_order:
        p = per_asset[t]
        print("  {:6s} {:5d} {:5d} {:5d}  {:<12s} {}".format(
            t, p["zero_edge_lookbacks"], p["real_edge_lookbacks"],
            p["cons_edge_lookbacks"], p["cost_robustness"],
            p["conservative_robust"]))
    print("")
    print("  cost-robustness counts: {}".format(rob_counts))
    print("  conservative_robust (survives 2x cost at >=2 lookbacks): {}/10".format(
        cons_robust_count))
    print("")

    # Primary-question answer.
    if rob_counts["COST_ROBUST"] >= 6:
        primary_answer = "SURVIVES: momentum edge is cost-robust for the majority of the universe."
    elif rob_counts["COST_ROBUST"] == 0:
        primary_answer = "ERASED: no asset's momentum edge survives realistic transaction costs."
    else:
        primary_answer = (
            "PARTIAL: momentum edge survives realistic costs for {}/10 assets "
            "(COST_ROBUST); {}/10 erased; {}/10 no zero-cost edge.".format(
                rob_counts["COST_ROBUST"], rob_counts["COST_ERASED"],
                rob_counts["NO_EDGE"]))
    print("=== 6. Primary-question answer ===")
    print("  " + primary_answer)
    print("")

    # Cross-consistency gate: zero-cost lookback=5 column must reproduce the
    # existing lookback sweep artifact exactly (independent rerun consistency).
    print("=== 7. Cross-consistency: zero-cost lookback=5 vs momentum_lookback_sweep ===")
    xcheck_ok = True
    if MOM_LOOKBACK_ARTIFACT.exists():
        with open(MOM_LOOKBACK_ARTIFACT) as f:
            sweep = json.load(f)
        sw = sweep["universe"]["per_asset"]
        for t in ticker_order:
            pub = sw[t]
            mine = grid["zero"]["5"][t]
            ok = (mine["medians"] == pub["lookback_medians"]["5"]
                  and mine["null_medians"] == pub["lookback_null_medians"]["5"]
                  and mine["verdict"] == pub["verdicts_5"])
            xcheck_ok = xcheck_ok and ok
            print("  {}: {} (mine {}/{}/{} vs sweep {}/{}/{})".format(
                t, "MATCH" if ok else "MISMATCH",
                mine["medians"], mine["null_medians"], mine["verdict"],
                pub["lookback_medians"]["5"], pub["lookback_null_medians"]["5"],
                pub["verdicts_5"]))
        print("  cross-consistency: {}".format("PASS" if xcheck_ok else "FAIL"))
    else:
        xcheck_ok = None
        print("  momentum_lookback_sweep_results.json not found; cross-check SKIPPED")
    print("")

    # Determinism: rerun the target subset (AMZN/JPM, all lookbacks/costs).
    res2 = {name: {str(lb): {t: segment_result(t, tickers[t], lb, cost_cfg(name))
                             for t in target}
                   for lb in LOOKBACKS}
            for name in COST_ORDER}
    out1 = json.dumps({name: {str(lb): {t: grid[name][str(lb)][t] for t in target}
                              for lb in LOOKBACKS}
                       for name in COST_ORDER}, sort_keys=True)
    out2 = json.dumps(res2, sort_keys=True)
    det_ok = out1 == out2
    print("determinism (AMZN/JPM, all lookbacks/costs): r1 == r2: {}".format(det_ok))
    assert det_ok, "non-deterministic output"

    artifact = dict(
        dataset_id=DATASET_ID,
        seed=SEED,
        lookbacks=list(LOOKBACKS),
        cost_order=list(COST_ORDER),
        cost_levels={k: COST_LEVELS[k] for k in COST_ORDER},
        train=TRAIN, test=TEST, warmup=WARM, overlap=OVERLAP,
        window=WINDOW, n_blocks=N_BLOCKS, min_segment_bars=MIN_SEGMENT_BARS,
        a_priori_prediction=A_PRIORI_PREDICTION,
        primary_question="Does the short-horizon momentum edge survive conservative "
                         "transaction-cost stress on the collected real-data universe?",
        primary_answer=primary_answer,
        grid=grid,
        per_asset=per_asset,
        universe=dict(
            cost_robustness_counts=rob_counts,
            conservative_robust_count=cons_robust_count,
            ticker_order=ticker_order,
            cross_consistency_pass=xcheck_ok,
            determinism=det_ok,
        ),
    )
    with open(ARTIFACT_PATH, "w") as f:
        json.dump(artifact, f, indent=2, sort_keys=True)
    print("artifact written to: {}".format(ARTIFACT_PATH))
    print("NOTE: research/simulation only; no live trading or production "
          "execution. Momentum cost-sensitivity across the collected universe: "
          "exploratory simulation.")
    return 0


if __name__ == "__main__":
    sys.exit(main())