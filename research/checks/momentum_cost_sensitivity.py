"""Cost-sensitivity audit for short-horizon momentum (lookbacks 3/5/10).

Predeclared design (fixed before execution; no tuning after seeing results):

- Question: does the short-horizon momentum edge survive conservative
  transaction-cost stress on the collected real-data universe?
- Signal variants: (a) REPAIRED `momentum_signals` (sign of the lookback
  cumulative log return); (b) AS-PUBLISHED `momentum_signals_aspublished`
  (mean of log closes), kept only to reproduce the previously published
  momentum artifact and label what it actually measured.
- Lookbacks 3 / 5 / 10, hold 1 day, daily rebalance, same walk-forward
  (train=252d/test=84d/warmup=60d/overlap=60d) and 4 volatility blocks as
  `momentum_lookback_sweep.py`, same segmented regime-stability gate with
  a matched coin-flip null run under the SAME cost config.
- EXECUTION-IMPACT FINDING (pre-cost audit in this activation): the
  pre-repair `momentum_signals` weighted by mean(log(closes)), which is
  positive for every price above 1, so the published "momentum" was
  always-long buy-and-hold (medians identical across lookbacks) and the
  published "reversal" was always-short. This check therefore reports the
  repaired signal as primary and the as-published signal as an audit
  reproduction, not as momentum evidence.

Cost grid (repository realistic cost model, from `examples/*`):
  zero       : no commission, no slippage (reproduction anchor)
  realistic  : $2.0/trade + $0.003/share + 2c/share + 5 bps proportional
  stress2x   : every cost parameter doubled
  stress5x   : every cost parameter x5

Classification rule (predeclared, applied uniformly to every cell:
variant x lookback x cost x ticker):
  COST_ROBUST_EDGE  : verdict REGIME_STABLE, all segment candidate medians
                      > 0, and every candidate median > its matched null
                      median at the same cost level.
  COST_FRAGILE_EDGE : COST_ROBUST_EDGE holds at zero cost but fails at the
                      realistic level.
  NO_EDGE           : zero-cost candidate does not satisfy the robust-edge
                      condition.
  COST_STRESS_EDGE  : COST_ROBUST_EDGE holds at realistic and at stress2x
                      (diagnostic beyond the primary anchor).
Universe-level verdicts are counts of these per-asset classifications.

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
ARTIFACT_PATH = Path.cwd() / "state" / "check_artifacts" / "momentum_cost_sensitivity_results.json"

COST_LEVELS = {
    "zero": dict(commission_per_trade=0.0, commission_per_share=0.0,
                 slippage_cents=0.0, slippage_proportional=0.0),
    "realistic": dict(commission_per_trade=2.0, commission_per_share=0.003,
                      slippage_cents=2.0, slippage_proportional=0.0005),
    "stress2x": dict(commission_per_trade=4.0, commission_per_share=0.006,
                     slippage_cents=4.0, slippage_proportional=0.001),
    "stress5x": dict(commission_per_trade=10.0, commission_per_share=0.015,
                     slippage_cents=10.0, slippage_proportional=0.0025),
}
SIGNALS = {
    "repaired": bt.momentum_signals,
    "aspublished": bt.momentum_signals_aspublished,
}


def segment_result(ticker, bars, lookback, sig_fn, cfg):
    closes = bars.closes_array() if isinstance(bars, bt.BarSequence) else np.array(
        [float(b.close) for b in bars], dtype=np.float64)
    labels = bt.volatility_blocks(closes, n_blocks=N_BLOCKS, window=WINDOW)
    seg_fn = bt.segment_fn_from_labels(labels)
    sig = sig_fn(closes, lookback=lookback)
    res = bt.stress_segments(
        signals_fn=sig_fn, bars=bars, signals=sig,
        param_grid=[{"lookback": lookback}], baseline=(("lookback", lookback),),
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
    if robust_edge(per_cost["stress2x"]):
        return "COST_STRESS2X_EDGE"
    return "COST_ROBUST_EDGE"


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
        for vname, fn in SIGNALS.items():
            sig = fn(closes, lookback=5)
            bt.check_signal_integrity(sig, [b.date for b in bars], warmup=0)
            res = bt.run_bars(list(bars), sig, bt.BacktestConfig(initial_capital=1e6))
            bt.check_equity_matches_fills(res.equity_curve, res.trades, closes, 1e6)
            w = np.array([s.weight for s in sig])
            print(f"  {ticker} {vname}: +1={int((w==1).sum())} -1={int((w==-1).sum())} "
                  f"0={int((w==0).sum())} leakage [PASS]")
    print("  repaired momentum must contain both signs; as-published is constant-sign.")

    print("\n=== 4. Cost grid x lookback sweep across collected universe ===")
    all_tickers = {e["ticker"]: bt.load_ticker(e["ticker"])[0] for e in manifest["entries"]}
    ticker_order = list(all_tickers.keys())
    cfgs = {name: bt.BacktestConfig(initial_capital=1e6, warmup_periods=WARM, **kw)
            for name, kw in COST_LEVELS.items()}

    results = {"repaired": {}, "aspublished": {}}
    classifications = {"repaired": {}, "aspublished": {}}
    for vname, fn in SIGNALS.items():
        for lb in LOOKBACKS:
            per_asset = {}
            for ticker in ticker_order:
                per_cost = {cname: segment_result(ticker, all_tickers[ticker], lb, fn, cfg)
                            for cname, cfg in cfgs.items()}
                per_asset[ticker] = per_cost
            results[vname][str(lb)] = per_asset
            counts = {}
            for ticker in ticker_order:
                cls = classify(per_asset[ticker])
                classifications[vname].setdefault(str(lb), {})[ticker] = cls
                counts[cls] = counts.get(cls, 0) + 1
            print(f"  {vname} lookback={lb}: {counts}")

    print("\n=== 5. Determinism (AMZN/JPM subset rerun) ===")
    det_ok = True
    for vname, fn in SIGNALS.items():
        for lb in LOOKBACKS:
            for cname in ("zero", "realistic", "stress5x"):
                for ticker in ["AMZN", "JPM"]:
                    r1 = results[vname][str(lb)][ticker][cname]
                    r2 = segment_result(ticker, tickers[ticker], lb, fn, cfgs[cname])
                    if r1 != r2:
                        det_ok = False
                        print(f"  MISMATCH {vname} lb={lb} {cname}/{ticker}")
    print(f"  determinism r1 == r2: {det_ok}")
    assert det_ok

    summary = {}
    for vname in SIGNALS:
        summary[vname] = {}
        for lb in LOOKBACKS:
            cnt = {}
            for cls in classifications[vname][str(lb)].values():
                cnt[cls] = cnt.get(cls, 0) + 1
            summary[vname][str(lb)] = cnt

    artifact = dict(
        dataset_id=DATASET_ID, seed=SEED, lookbacks=list(LOOKBACKS),
        train=TRAIN, test=TEST, warmup=WARM, overlap=OVERLAP,
        window=WINDOW, n_blocks=N_BLOCKS, min_segment_bars=MIN_SEGMENT_BARS,
        cost_levels=COST_LEVELS, ticker_order=ticker_order,
        classification_rule=(
            "COST_ROBUST_EDGE: REGIME_STABLE + all medians>0 + all candidate>null "
            "at realistic cost; COST_FRAGILE_EDGE: robust at zero, fails at "
            "realistic; COST_STRESS2X_EDGE: robust at realistic and stress2x; "
            "NO_EDGE: zero-cost robust condition fails."),
        results=results, classifications=classifications, summary=summary,
    )
    with open(ARTIFACT_PATH, "w") as f:
        json.dump(artifact, f, indent=2, sort_keys=True)
    print(f"\nartifact written to: {ARTIFACT_PATH}")
    print("summary:", json.dumps(summary, indent=1))
    print("NOTE: research/simulation only. Momentum cost-sensitivity audit.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
