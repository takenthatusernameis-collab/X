"""Real-data transaction-cost sensitivity of the qualified momentum edge.

Objective (campaign task R-001): decide whether the short-horizon momentum
edge that was ADMITTED AS CANDIDATE POSITIVE EVIDENCE at lookback 5
(`research/checks/momentum.py`, activation 37318950814) and shown to be
lookback-robust across 3/5/10 (`research/checks/momentum_lookback_sweep.py`,
activation 37361000967) survives conservative transaction-cost stress on the
collected 10-asset adjusted-close universe.

Design (fixed a-priori, NOT tuned to cost results):

* Signal: the existing `bt.momentum_signals` (long the previous ``lookback``-day
  return, hold 1 day, daily rebalance). Lookbacks {3, 5, 10} exactly as the
  admitted lookback sweep.
* Gate: the existing walk-forward regime-stability gate
  (`bt.stress_segments`) over the 4 contiguous past-only volatility blocks,
  train=252d / test=84d / warmup=60d / overlap=60d, min 400 bars/segment.
* Cost grid (predeclared, three levels, applied identically to candidate AND
  null so the null is COST-MATCHED):
    - zero        : BacktestConfig() (reproduces the prior zero-cost evidence)
    - realistic   : the repository's existing realistic model
                    (commission $2/trade + $0.003/share, 2c fixed slippage,
                    5 bps proportional) -- see examples/ma_crossover.py
    - conservative: 2x stress (commission $5/trade + $0.005/share, 5c fixed
                    slippage, 10 bps proportional)
* Matched null: `bt.stress_segments` threads the same ``cfg`` into both the
  candidate `parameter_sweep` and the `noise_benchmark`, so at each cost level
  the coin-flip null pays the same costs as the candidate. The decision
  statistic is therefore the candidate's edge over a cost-matched coin-flip
  null, not the candidate's raw P&L.

A-priori cost-robustness classification (per asset), with
``edge(lb, cl)`` = (verdict == REGIME_STABLE and all segment medians > 0) and
``n_edge(cl)`` = number of lookbacks with an edge at cost level ``cl``:

* COST_ROBUST  : n_edge(conservative) >= 2  (edge survives 2x conservative
                 costs and is lookback-robust)
* COST_DEGRADED: n_edge(conservative) <  2 and n_edge(realistic) >= 2
                 (edge survives realistic costs but not conservative stress)
* COST_ERASED  : n_edge(realistic)   <  2 and n_edge(zero)      >= 2
                 (edge exists only with zero cost)
* NO_EDGE      : n_edge(zero)        <  2  (no lookback-robust edge even at
                 zero cost -- inconsistent with the prior admission)

A-priori prediction (recorded before execution): because the signal rebalances
daily (high turnover) and the reported medians are per-fold (84-day) log
returns, realistic costs are a material per-fold drag; the edge over the
cost-matched null is expected to shrink but may remain positive for the
strongest momentum assets (MSFT/GOOGL/AMZN/META/TSLA). The test is decisive
either way: a COST_ROBUST majority RETAINS the admission with a cost qualifier;
a COST_ERASED/COST_DEGRADED majority REVERTS the admission to gross-only.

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

# Predeclared cost grid (fixed before execution; not tuned to results).
COST_LEVELS = {
    "zero": {},
    "realistic": dict(
        commission_per_trade=2.0,
        commission_per_share=0.003,
        slippage_cents=2.0,
        slippage_proportional=0.0005,
    ),
    "conservative": dict(
        commission_per_trade=5.0,
        commission_per_share=0.005,
        slippage_cents=5.0,
        slippage_proportional=0.0010,
    ),
}
COST_ORDER = ("zero", "realistic", "conservative")


def cost_config(level):
    """BacktestConfig for a predeclared cost level (initial_capital default 1e6)."""
    return bt.BacktestConfig(**COST_LEVELS[level])


def segment_result(ticker, bars, lookback, cfg):
    """Walk-forward regime-stability result for one ticker/lookback/cost level.

    Identical to `momentum_lookback_sweep.segment_result` except the cost
    ``cfg`` is threaded into ``stress_segments`` (and therefore into both the
    candidate sweep and the matched coin-flip null).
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


def is_edge(sr):
    """A positive REGIME_STABLE edge: stable verdict with all medians > 0."""
    return sr["verdict"] == "REGIME_STABLE" and all(m > 0 for m in sr["medians"])


def signal_composition(bars, lookback):
    """Weight composition of ``bt.momentum_signals`` for one ticker/lookback.

    Records the fraction of +1 / -1 / 0 weights and the number of sign flips.
    This is the diagnostic that explains the cost result: a genuine long/short
    momentum signal takes both signs and flips often (high turnover, so costs
    bind); a degenerate always-long (or always-short) signal has ~0 flips and
    near-zero turnover, so transaction costs are nearly inert. Recorded as
    evidence for interpreting the cost-robustness classification; it does NOT
    alter the predeclared classification rule.
    """
    closes = bars.closes_array() if isinstance(bars, bt.BarSequence) else np.array(
        [float(b.close) for b in bars], dtype=np.float64)
    sig = bt.momentum_signals(closes, lookback=lookback)
    w = np.array([s.weight for s in sig], dtype=np.float64)
    flips = int(np.sum(np.abs(np.diff(w)) > 0)) if len(w) > 1 else 0
    return dict(
        frac_long=round(float(np.mean(w > 0)), 4),
        frac_short=round(float(np.mean(w < 0)), 4),
        frac_neutral=round(float(np.mean(w == 0)), 4),
        flips=flips,
    )


def n_edges(profile, cost_level):
    """Number of lookbacks with a positive edge at one cost level for one asset."""
    return sum(1 for lb in LOOKBACKS if is_edge(profile[cost_level][str(lb)]))


def classify_cost_robustness(profile):
    """A-priori per-asset cost-robustness classification (see module docstring)."""
    n_zero = n_edges(profile, "zero")
    n_real = n_edges(profile, "realistic")
    n_cons = n_edges(profile, "conservative")
    if n_cons >= 2:
        return "COST_ROBUST", dict(n_zero=n_zero, n_realistic=n_real, n_conservative=n_cons)
    if n_real >= 2:
        return "COST_DEGRADED", dict(n_zero=n_zero, n_realistic=n_real, n_conservative=n_cons)
    if n_zero >= 2:
        return "COST_ERASED", dict(n_zero=n_zero, n_realistic=n_real, n_conservative=n_cons)
    return "NO_EDGE", dict(n_zero=n_zero, n_realistic=n_real, n_conservative=n_cons)


def main() -> int:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest()
    assert manifest["dataset_id"] == DATASET_ID, manifest["dataset_id"]

    print("=== 1. Manifest integrity ===")
    for entry in manifest["entries"]:
        actual = sha256_file(Path(entry["location"]))
        print(f"  {entry['ticker']}: {'OK' if actual == entry['checksum_sha256'] else 'MISMATCH'}")
    print(f"  dataset: {manifest['dataset_id']}")
    print(f"  universe: {len(manifest['universe'])}")

    print("\n=== 2. Data preflight (research/data/preflight.py) ===")
    sys.path.insert(0, str(Path.cwd() / "research" / "data"))
    from importlib import import_module
    pf = import_module("preflight")
    rc = pf.main()
    if rc != 0:
        print("PREFLIGHT FAILED; aborting real-data run.")
        sys.exit(1)

    print("\n=== 3. Leakage review (realistic cost path, AMZN/JPM) ===")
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
        n_trades = len(res.trades)
        print(f"  {ticker}: {bars.n_bars} bars, signals {len(signals)}, "
              f"leakage [PASS], realistic-cost total_return {total_return:+.3f}, "
              f"fills {n_trades}")
    print("  no-look-ahead: momentum sign at bar t uses closes[:t] only; "
          "cost model applied identically to candidate and matched null.")

    print("\n=== 4. Cost-sensitivity grid (lookback 3/5/10 x cost zero/realistic/conservative) ===")
    print("  Predeclared cost grid (not tuned to results):")
    for lvl in COST_ORDER:
        print(f"    {lvl:12s}: {COST_LEVELS[lvl]}")
    print("  Walk-forward per segment train={}d / test={}d / warmup={}d / "
          "overlap={}d, min {} bars/segment, 4 volatility blocks, "
          "candidate vs cost-matched coin-flip null\n".format(
              TRAIN, TEST, WARM, OVERLAP, MIN_SEGMENT_BARS))

    all_tickers = {}
    for entry in manifest["entries"]:
        ticker = entry["ticker"]
        all_tickers[ticker] = bt.load_ticker(ticker)[0]
    ticker_order = list(all_tickers.keys())

    # results[cost][lookback][ticker]
    results = {
        lvl: {lb: {t: segment_result(t, all_tickers[t], lb, cost_config(lvl))
                   for t in ticker_order}
              for lb in LOOKBACKS}
        for lvl in COST_ORDER
    }

    per_asset = {}
    class_counts = {"COST_ROBUST": 0, "COST_DEGRADED": 0, "COST_ERASED": 0, "NO_EDGE": 0}
    for ticker in ticker_order:
        profile = {
            lvl: {str(lb): results[lvl][lb][ticker] for lb in LOOKBACKS}
            for lvl in COST_ORDER
        }
        cls, counts = classify_cost_robustness(profile)
        class_counts[cls] += 1
        profile["cost_robustness"] = cls
        profile["edge_counts"] = counts
        profile["signal_composition"] = {
            str(lb): signal_composition(all_tickers[ticker], lb) for lb in LOOKBACKS
        }
        per_asset[ticker] = profile

    # Per-asset degeneracy: is the 'momentum' signal effectively always-long (or
    # always-short) at lookback 5, i.e. one sign ~100% and near-zero flips?
    # (Composition is lookback-dependent only through the warmup length, so lb5
    # is representative; all lookbacks are stored in the artifact.)
    for t in ticker_order:
        c5 = per_asset[t]["signal_composition"]["5"]
        per_asset[t]["signal_degenerate_lb5"] = bool(
            max(c5["frac_long"], c5["frac_short"]) >= 0.99 and c5["flips"] <= 2
        )
    n_degenerate = sum(1 for t in ticker_order if per_asset[t]["signal_degenerate_lb5"])
    degen_assets = [t for t in ticker_order if per_asset[t]["signal_degenerate_lb5"]]

    print("  Cost-robustness classification counts across universe: "
          f"COST_ROBUST={class_counts['COST_ROBUST']} "
          f"COST_DEGRADED={class_counts['COST_DEGRADED']} "
          f"COST_ERASED={class_counts['COST_ERASED']} "
          f"NO_EDGE={class_counts['NO_EDGE']}\n")
    print("  Per-asset edge counts (n lookbacks with positive edge at each cost):")
    for ticker in ticker_order:
        p = per_asset[ticker]
        ec = p["edge_counts"]
        # show lookback-5 medians across cost levels for a compact view
        med = " | ".join(
            "{}:{:6.3f} {:4s}".format(
                lvl[:4], p[lvl]["5"]["medians"][0], p[lvl]["5"]["verdict"][:4])
            for lvl in COST_ORDER
        )
        comp = p["signal_composition"]["5"]
        print("    {:6s} {:<13s} n[z/r/c]={}/{}/{}  lb5 med[zero|real|cons]={}  "
              "lb5 comp[long/short/neutral]={:.2f}/{:.2f}/{:.2f} flips={}".format(
                  ticker, p["cost_robustness"], ec["n_zero"], ec["n_realistic"],
                  ec["n_conservative"], med, comp["frac_long"], comp["frac_short"],
                  comp["frac_neutral"], comp["flips"]))
    print("")
    print("  SIGNAL-DEGENERACY (lb5: one sign >=99% and <=2 flips): "
          "{}/10 assets degenerate {}".format(n_degenerate, degen_assets))
    if n_degenerate > 0:
        print("  INTERPRETATION: the near-zero cost sensitivity is explained by a "
              "degenerate signal -- bt.momentum_signals thresholds mean log PRICE "
              "(always > 0 for prices > $1), so for {} assets it is effectively "
              "always-long and barely trades. The COST_ROBUST labels therefore "
              "reflect low-turnover long-only beta, NOT a robust long/short "
              "momentum edge. See artifact 'signal_composition' / "
              "'signal_degenerate_lb5' and the activation record.".format(n_degenerate))
    print("")

    # Determinism: rerun the target subset across all cost levels/lookbacks.
    res2 = {
        lvl: {lb: {t: segment_result(t, tickers[t], lb, cost_config(lvl))
                   for t in target}
              for lb in LOOKBACKS}
        for lvl in COST_ORDER
    }
    out1 = json.dumps({lvl: {lb: {t: results[lvl][lb][t] for t in target}
                             for lb in LOOKBACKS} for lvl in COST_ORDER}, sort_keys=True)
    out2 = json.dumps(res2, sort_keys=True)
    print("determinism: r1 == r2: {}".format(out1 == out2))
    assert out1 == out2, "non-deterministic output"

    artifact = dict(
        dataset_id=DATASET_ID,
        seed=SEED,
        lookbacks=list(LOOKBACKS),
        train=TRAIN, test=TEST, warmup=WARM, overlap=OVERLAP,
        window=WINDOW, n_blocks=N_BLOCKS, min_segment_bars=MIN_SEGMENT_BARS,
        cost_levels={lvl: COST_LEVELS[lvl] for lvl in COST_ORDER},
        cost_order=list(COST_ORDER),
        classification_rule=(
            "COST_ROBUST: n_edge(conservative)>=2; "
            "COST_DEGRADED: n_edge(conservative)<2 and n_edge(realistic)>=2; "
            "COST_ERASED: n_edge(realistic)<2 and n_edge(zero)>=2; "
            "NO_EDGE: n_edge(zero)<2; edge=REGIME_STABLE with all medians>0"
        ),
        universe=dict(
            classification_counts=class_counts,
            n_degenerate_assets_lb5=n_degenerate,
            degenerate_assets_lb5=degen_assets,
            ticker_order=ticker_order,
            per_asset=dict(
                (t, dict(
                    cost_robustness=per_asset[t]["cost_robustness"],
                    edge_counts=per_asset[t]["edge_counts"],
                    medians={lvl: {str(lb): per_asset[t][lvl][str(lb)]["medians"]
                                   for lb in LOOKBACKS} for lvl in COST_ORDER},
                    null_medians={lvl: {str(lb): per_asset[t][lvl][str(lb)]["null_medians"]
                                        for lb in LOOKBACKS} for lvl in COST_ORDER},
                    verdicts={lvl: {str(lb): per_asset[t][lvl][str(lb)]["verdict"]
                                    for lb in LOOKBACKS} for lvl in COST_ORDER},
                    n_folds={lvl: {str(lb): per_asset[t][lvl][str(lb)]["n_folds"]
                                   for lb in LOOKBACKS} for lvl in COST_ORDER},
                    signal_composition=per_asset[t]["signal_composition"],
                    signal_degenerate_lb5=per_asset[t]["signal_degenerate_lb5"],
                ))
                for t in ticker_order
            ),
        ),
        per_asset_full=per_asset,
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