"""Holding-period cost-sensitivity check for fixed lookback-5 momentum (R-002).

Predeclared design (fixed before execution; no tuning after seeing results):

- Question: does the qualified momentum effect survive a small predeclared
  holding-period variation without becoming a single-point timing artifact?
- Signal: REPAIRED `momentum_signals` (long the previous lookback-day
  cumulative log return), lookback FIXED at 5. The published admitted
  momentum evidence (37318950814 SUPPORTED) was produced by the pre-repair
  always-long form; agents 02 and 06 established by independent audit that
  repaired lb5 momentum is NO_EDGE in all 10 cells at zero cost (hold 1 day,
  daily rebalance). This check therefore tests whether ANY holding period
  in the predeclared grid carries a zero-cost robust edge, and whether it
  survives realistic cost. It does not re-litigate the superseded admission.
- Holding periods predeclared: HOLD_PERIODS = (1, 2, 3, 5). At a rebalance
  bar the position is set to the signal and carried for `hold` bars before
  the next rebalance (signal at bar t is held during bars t..t+hold-1;
  rebalance at bars lookback + k*hold). The transform is past-only
  reindexing; each output bar depends on signals at or before that bar.
  Segment-local semantics (as in `stress_segments`): within a segment the
  signal is recomputed on the segment slice and the hold anchor
  (lookback + k*hold) is local to the slice, matching the committed
  `momentum_hold_period_sensitivity.py` and the agent_02/08 harness pattern
  where per-segment signals come from `signals_fn` on the slice.
- Same walk-forward (train=252d/test=84d/warmup=60d/overlap=60d) and 4
  volatility blocks as `momentum_cost_sensitivity.py`; same segmented
  regime-stability gate with a matched coin-flip null run under the SAME
  cost config.
- Cost levels (bounded contract: zero + realistic only):
  zero       : no commission, no slippage
  realistic  : $2.0/trade + $0.003/share + 2c/share + 5 bps proportional

Classification rule (same labels as agent_02/08 grids; applied uniformly to
every hold x cost x ticker cell, lookback fixed at 5):
  COST_ROBUST_EDGE  : robust-edge condition holds at realistic cost
                      (verdict REGIME_STABLE, all segment candidate medians
                      > 0, every candidate median > its matched null median
                      at the same cost level).
  COST_FRAGILE_EDGE : condition holds at zero cost but fails at realistic.
  NO_EDGE           : zero-cost condition fails.

Temporal profile per asset (derived, not tuned): computed from the 8
hold x cost classifications. Precedence (declared here, before any run):
  NO_EDGE          = all four zero-cost cells fail (no hold carries edge);
  SINGULAR         = COST_ROBUST_EDGE at exactly one hold (and no
                     COST_FRAGILE_EDGE at any hold);
  HOLD_FRAGILE     = COST_ROBUST_EDGE at >=1 hold and COST_FRAGILE_EDGE at
                     >=1 hold, with edge at >=2 holds at zero cost;
  HOLD_STABLE_EDGE = COST_ROBUST_EDGE at every hold.
Universe-level classification mirrors the committed hold script's scheme
with the cost-class grid substituted for the verdict grid:
  HORIZON_STABLE   = COST_ROBUST_EDGE at all 4 holds for >=7 assets, no
                     SINGULAR asset;
  HORIZON_SENSITIVE= edge at >=2 holds somewhere but not horizon-stable;
  HORIZON_SINGULAR = any asset's sole edge is confined to exactly one hold
                     (single-point timing artifact);
  HORIZON_DESTROYED= no positive edge survives at any hold.

A-priori prediction (registered before execution): the repaired lb5 cell
was NO_EDGE at hold=1 already at zero cost on all 10 tickers (agent_02,
verified MATCH). The question this grid answers is whether a different
predeclared hold rescues a zero-cost edge; this design expects NO_EDGE
throughout (median patterns at hold=1 were mixed-sign, not attenuation of
a positive edge), but any outcome is classified by the predeclared rule.

This replaces the committed exploratory `momentum_hold_period_sensitivity.py`
(never executed, pre-repair signal, no cost model) for task R-002 by adding
the cost dimension and the repaired signal; that file is left untouched.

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
LOOKBACK = 5
HOLD_PERIODS = (1, 2, 3, 5)  # predeclared; no selection after results
ARTIFACT_PATH = Path.cwd() / "state" / "check_artifacts" / "momentum_hold_cost_sensitivity_results.json"

COST_LEVELS = {
    "zero": dict(commission_per_trade=0.0, commission_per_share=0.0,
                 slippage_cents=0.0, slippage_proportional=0.0),
    "realistic": dict(commission_per_trade=2.0, commission_per_share=0.003,
                      slippage_cents=2.0, slippage_proportional=0.0005),
}


def hold_effective_signals(closes, hold, lookback=LOOKBACK):
    """Momentum signal at `lookback`, carried for `hold` bars per rebalance.

    Rebalance bars are lookback + k*hold (local to the supplied series, which
    is a segment slice inside `stress_segments`). effective[b] =
    momentum_signals[b - (b - lookback) % hold] for b >= lookback, else
    neutral. Past-only reindexing: no look-ahead.
    """
    raw = bt.momentum_signals(closes, lookback=lookback)
    n = len(raw)
    out = []
    for i in range(n):
        if i < lookback:
            out.append(bt.Signal(date=i + 1, weight=0.0))
        else:
            idx = i - (i - lookback) % hold
            out.append(bt.Signal(date=i + 1, weight=raw[idx].weight))
    return out


def held_momentum_signals(closes, hold, lookback=LOOKBACK):
    """signals_fn shim: `stress_segments` calls signals_fn(closes, **params);
    the hold is bound by closure in `segment_result` so the param_grid key
    seen by the matched null stays {"lookback": 5} (seed 42 + 5*1000),
    identical to the agent_02/08 grids and to the independent verifier."""
    return hold_effective_signals(closes, hold, lookback)


def segment_result(ticker, bars, hold, cfg):
    closes = bars.closes_array()
    labels = bt.volatility_blocks(closes, n_blocks=N_BLOCKS, window=WINDOW)
    seg_fn = bt.segment_fn_from_labels(labels)
    sig = hold_effective_signals(closes, hold)
    res = bt.stress_segments(
        signals_fn=lambda c, lookback=LOOKBACK: held_momentum_signals(c, hold, lookback),
        bars=bars, signals=sig,
        param_grid=[{"lookback": LOOKBACK}], baseline=(("lookback", LOOKBACK),),
        segment_fn=seg_fn, train_window=TRAIN, test_window=TEST,
        warmup=WARM, overlap_window=OVERLAP, cfg=cfg, periods_per_year=252,
        min_segment_bars=MIN_SEGMENT_BARS,
    )
    return dict(
        segments=[s.name for s in res.scenarios],
        medians=[round(s.baseline_median_log_return, 3) for s in res.scenarios],
        null_medians=[round(s.noise_median_log_return, 3) for s in res.scenarios],
        candidate_dispersion=round(res.candidate_dispersion, 3),
        null_dispersion=round(res.null_dispersion, 3),
        n_folds=res.n_folds, verdict=res.overall_verdict,
    )


def robust_edge(sr):
    return (sr["verdict"] == "REGIME_STABLE"
            and all(m > 0 for m in sr["medians"])
            and all(c > n for c, n in zip(sr["medians"], sr["null_medians"])))


def classify(per_cost):
    if not robust_edge(per_cost["zero"]):
        return "NO_EDGE"
    if not robust_edge(per_cost["realistic"]):
        return "COST_FRAGILE_EDGE"
    return "COST_ROBUST_EDGE"


def temporal_profile(per_hold_cls):
    """Predeclared precedence: NO_EDGE > SINGULAR > HOLD_STABLE_EDGE >
    HOLD_FRAGILE. per_hold_cls: {hold_str: class over costs}."""
    classes = list(per_hold_cls.values())
    n_robust = classes.count("COST_ROBUST_EDGE")
    n_fragile = classes.count("COST_FRAGILE_EDGE")
    if n_robust == 0 and n_fragile == 0:
        return "NO_EDGE"
    if n_robust == 1 and n_fragile == 0:
        return "SINGULAR"
    if n_robust == len(classes):
        return "HOLD_STABLE_EDGE"
    return "HOLD_FRAGILE"


def main() -> int:
    Path(ARTIFACT_PATH.parent).mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    assert manifest["dataset_id"] == DATASET_ID, manifest["dataset_id"]

    print("=== 1. Manifest integrity ===")
    for entry in manifest["entries"]:
        actual = sha256_file(Path(entry["location"]))
        print(f"  {entry['ticker']}: {'OK' if actual == entry['checksum_sha256'] else 'MISMATCH'}")

    print("\n=== 2. Data preflight ===")
    sys.path.insert(0, str(Path.cwd() / "research" / "data"))
    from importlib import import_module
    pf = import_module("preflight")
    if pf.main() != 0:
        print("PREFLIGHT FAILED; aborting.")
        sys.exit(1)

    print("\n=== 3. Signal audit + leakage review (AMZN/JPM) ===")
    tickers = {}
    for ticker in ["AMZN", "JPM"]:
        bars, _ = bt.load_ticker(ticker)
        tickers[ticker] = bars
        closes = bars.closes_array()
        for hold in HOLD_PERIODS:
            sig = hold_effective_signals(closes, hold)
            bt.check_signal_integrity(sig, [b.date for b in bars], warmup=0)
            res = bt.run_bars(list(bars), sig, bt.BacktestConfig(initial_capital=1e6))
            bt.check_equity_matches_fills(res.equity_curve, res.trades, closes, 1e6)
            w = np.array([s.weight for s in sig])
            turns = sum(1 for i in range(1, len(w)) if w[i] != w[i - 1])
            print(f"  {ticker} hold={hold}: +1={int((w==1).sum())} -1={int((w==-1).sum())} "
                  f"0={int((w==0).sum())} changes={turns} leakage [PASS]")
    print("  repaired momentum must contain both signs at every hold; "
          "changes must fall as hold grows.")

    print("\n=== 4. Hold grid x zero/realistic x universe (lb fixed at 5) ===")
    all_tickers = {e["ticker"]: bt.load_ticker(e["ticker"])[0] for e in manifest["entries"]}
    ticker_order = list(all_tickers.keys())
    cfgs = {name: bt.BacktestConfig(initial_capital=1e6, warmup_periods=WARM, **kw)
            for name, kw in COST_LEVELS.items()}

    results = {}
    classifications = {}
    for hold in HOLD_PERIODS:
        per_asset = {}
        for ticker in ticker_order:
            per_cost = {cname: segment_result(ticker, all_tickers[ticker], hold, cfg)
                        for cname, cfg in cfgs.items()}
            per_asset[ticker] = per_cost
        results[str(hold)] = per_asset
        counts = {}
        for ticker in ticker_order:
            cls = classify(per_asset[ticker])
            classifications.setdefault(str(hold), {})[ticker] = cls
            counts[cls] = counts.get(cls, 0) + 1
        print(f"  hold={hold}: {counts}")

    print("\n=== 5. Temporal profiles + universe classification ===")
    profiles = {}
    for ticker in ticker_order:
        per_hold = {str(h): classifications[str(h)][ticker] for h in HOLD_PERIODS}
        profiles[ticker] = temporal_profile(per_hold)
        print(f"  {ticker}: {per_hold} -> {profiles[ticker]}")

    n_edge_at_h1 = sum(1 for t in ticker_order
                       if classifications["1"][t] != "NO_EDGE")
    n_robust_all = sum(1 for t in ticker_order if profiles[t] == "HOLD_STABLE_EDGE")
    sing = [t for t in ticker_order if profiles[t] == "SINGULAR"]
    any_edge = any(c != "NO_EDGE" for h in classifications.values() for c in h.values())
    if n_robust_all >= 7 and not sing:
        effect_class = "HORIZON_STABLE"
    elif sing:
        effect_class = "HORIZON_SINGULAR"
    elif not any_edge:
        effect_class = "HORIZON_DESTROYED"
    else:
        effect_class = "HORIZON_SENSITIVE"
    print(f"  edge-at-H1={n_edge_at_h1} stable-all-holds={n_robust_all} "
          f"singular={sing} -> {effect_class}")

    print("\n=== 6. Determinism (AMZN/JPM subset rerun) ===")
    det_ok = True
    for hold in HOLD_PERIODS:
        for cname in COST_LEVELS:
            for ticker in ["AMZN", "JPM"]:
                r1 = results[str(hold)][ticker][cname]
                r2 = segment_result(ticker, tickers[ticker], hold, cfgs[cname])
                if r1 != r2:
                    det_ok = False
                    print(f"  MISMATCH hold={hold} {cname}/{ticker}")
    print(f"  determinism r1 == r2: {det_ok}")
    assert det_ok

    summary = {}
    for hold in HOLD_PERIODS:
        cnt = {}
        for cls in classifications[str(hold)].values():
            cnt[cls] = cnt.get(cls, 0) + 1
        summary[str(hold)] = cnt
    profile_counts = {}
    for p in profiles.values():
        profile_counts[p] = profile_counts.get(p, 0) + 1

    artifact = dict(
        dataset_id=DATASET_ID, seed=SEED, lookback=LOOKBACK,
        hold_periods=list(HOLD_PERIODS),
        train=TRAIN, test=TEST, warmup=WARM, overlap=OVERLAP,
        window=WINDOW, n_blocks=N_BLOCKS, min_segment_bars=MIN_SEGMENT_BARS,
        cost_levels=COST_LEVELS, ticker_order=ticker_order,
        classification_rule=(
            "COST_ROBUST_EDGE: REGIME_STABLE + all medians>0 + all candidate>null "
            "at realistic cost; COST_FRAGILE_EDGE: condition holds at zero, fails "
            "at realistic; NO_EDGE: zero-cost condition fails. Applied per "
            "hold x ticker cell with lookback fixed at 5."),
        temporal_profile_rule=(
            "NO_EDGE: no COST_ROBUST_EDGE/COST_FRAGILE_EDGE at any hold; "
            "SINGULAR: COST_ROBUST_EDGE at exactly one hold, none fragile; "
            "HOLD_STABLE_EDGE: COST_ROBUST_EDGE at every hold; "
            "HOLD_FRAGILE: otherwise (edge at >=1 hold but not stable)."),
        signal="momentum_signals (repaired: long previous 5-day cumulative log "
               "return), hold-carried per predeclared grid",
        results=results, classifications=classifications, summary=summary,
        profiles=profiles, profile_counts=profile_counts,
        effect_classification=effect_class,
        n_edge_at_h1=n_edge_at_h1, n_stable_all_holds=n_robust_all,
        singular_assets=sing,
    )
    with open(ARTIFACT_PATH, "w") as f:
        json.dump(artifact, f, indent=2, sort_keys=True)
    print(f"\nartifact written to: {ARTIFACT_PATH}")
    print("summary:", json.dumps(summary, indent=1))
    print("profiles:", json.dumps(profile_counts, indent=1))
    print("NOTE: research/simulation only. Holding-period (fixed lb5) bounded check.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
