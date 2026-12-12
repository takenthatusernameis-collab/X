"""Volatility-normalized sizing check for qualified momentum on the universe.

Primary question (R-005): does a conservative volatility-normalized sizing
variant preserve a positive momentum signal without creating
leverage-dependent evidence?

Predeclared design (fixed BEFORE first execution; no parameter search):
- Signal: `bt.vol_sized_momentum_signals` -- lookback-5 momentum (long/short
  the previous 5-day return, hold 1 day, daily rebalance) sized by
  ``min(1.0, 0.15 / rv60)``, where rv60 is the annualized std of the trailing
  60 daily log returns ending strictly before bar i (closes[i-60:i] only,
  past-only). Target 0.15 is the repository's canonical calm boundary
  (`volatility_segments` default vol_calm=0.15); window 60 matches the
  framework regime classifier (`volatility_blocks`). The 1.0 cap with the
  engine's target_exposure=1.0 guarantees |weight| <= 1: no leverage.
- Baseline (existing qualified signal): ungated lookback-5 momentum at 1x
  repository realistic cost (agent_06 R-001 qualification level; commission
  drag only under the repo engine -- see agent_06 Gate 4). Baseline EDGE set
  is derived mechanically from momentum_cost_sensitivity_results.json
  (1.0x, lookback 5) and stored in the artifact.
- Cost: 1x repository realistic model from examples/ma_crossover_real_data.py
  cfg1 (commission_per_trade=2.0, commission_per_share=0.003,
  slippage_cents=2.0, slippage_proportional=0.0005, initial_capital=1e6),
  applied identically to sized candidate and to the existing matched
  coin-flip null (noise_benchmark inherits cfg).
- Gate stack (same as momentum.py / momentum_cost_sensitivity.py /
  momentum_vol_gate.py): manifest integrity -> preflight -> leakage
  (AMZN/JPM) -> no-leverage assertion -> stress_segments walk-forward
  regime-stability gate (train=252d/test=84d/warmup=60d/overlap=60d, 4
  volatility blocks, min_segment_bars=400) with matched null ->
  determinism (AMZN/JPM rerun).

Classification rule (predeclared before execution, applied mechanically):
- Per asset: EDGE if verdict REGIME_STABLE with uniformly positive medians;
  LOSS if REGIME_STABLE_LOSS; else NO_EDGE.
- SIZING_PRESERVED only if (a) sized EDGE count >= baseline EDGE count, AND
  (b) every baseline EDGE asset remains EDGE under sizing. Otherwise
  SIZING_NOT_PRESERVED, regardless of secondary patterns.
- Sizing statistics (active share, mean |weight|) are reported descriptively
  to distinguish signal evidence from sizing magnitude effects.

No tuning after seeing results; the only new dimension is the single
predeclared sizing rule. Research/simulation only.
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
LOOKBACK = 5
VOL_WINDOW = 60
VOL_TARGET = 0.15
TRAIN, TEST, WARM, OVERLAP = 252, 84, 60, 60
WINDOW = 60
N_BLOCKS = 4
MIN_SEGMENT_BARS = 400
BASE_COST = dict(
    commission_per_trade=2.0,
    commission_per_share=0.003,
    slippage_cents=2.0,
    slippage_proportional=0.0005,
)
COST_MULTIPLIER = 1.0
ARTIFACT_DIR = Path.cwd() / "state" / "check_artifacts"
ARTIFACT_PATH = ARTIFACT_DIR / "momentum_vol_sizing_results.json"
BASELINE_ARTIFACT = ARTIFACT_DIR / "momentum_cost_sensitivity_results.json"


def cost_cfg(warm):
    """BacktestConfig at 1x the repository realistic cost model."""
    m = float(COST_MULTIPLIER)
    return bt.BacktestConfig(
        initial_capital=1e6,
        warmup_periods=warm,
        commission_per_trade=BASE_COST["commission_per_trade"] * m,
        commission_per_share=BASE_COST["commission_per_share"] * m,
        slippage_cents=BASE_COST["slippage_cents"] * m,
        slippage_proportional=BASE_COST["slippage_proportional"] * m,
    )


def sized_signals(closes):
    return bt.vol_sized_momentum_signals(
        closes, lookback=LOOKBACK, vol_window=VOL_WINDOW,
        vol_target=VOL_TARGET)


def sizing_stats(sig):
    weights = np.array([s.weight for s in sig], dtype=np.float64)
    active = weights[weights != 0.0]
    return dict(
        n_active_bars=int(len(active)),
        active_share=round(float(len(active)) / float(len(weights)), 4)
        if len(weights) else 0.0,
        mean_abs_weight=round(float(np.mean(np.abs(active))), 4)
        if len(active) else 0.0,
        max_abs_weight=round(float(np.max(np.abs(weights))), 6)
        if len(weights) else 0.0,
    )


def segment_result(ticker, bars):
    """Walk-forward regime-stability result for one ticker (sized signal)."""
    closes = bars.closes_array() if isinstance(bars, bt.BarSequence) else np.array(
        [float(b.close) for b in bars], dtype=np.float64)
    labels = bt.volatility_blocks(closes, n_blocks=N_BLOCKS, window=WINDOW)
    seg_fn = bt.segment_fn_from_labels(labels)
    sig = sized_signals(closes)
    if len(sig) != len(closes):
        raise ValueError(f"{ticker}: signals {len(sig)} != bars {len(closes)}")
    if any(abs(s.weight) > 1.0 for s in sig):
        raise ValueError(f"{ticker}: leverage detected (|weight| > 1)")
    res = bt.stress_segments(
        signals_fn=bt.vol_sized_momentum_signals,
        bars=bars,
        signals=sig,
        param_grid=[{"lookback": LOOKBACK, "vol_window": VOL_WINDOW,
                     "vol_target": VOL_TARGET}],
        baseline=(("lookback", LOOKBACK), ("vol_window", VOL_WINDOW),
                  ("vol_target", VOL_TARGET)),
        segment_fn=seg_fn,
        train_window=TRAIN,
        test_window=TEST,
        warmup=WARM,
        overlap_window=OVERLAP,
        cfg=cost_cfg(WARM),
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
        sizing=sizing_stats(sig),
        verdict=res.overall_verdict,
    )


def asset_class(sr):
    """EDGE if uniformly positive REGIME_STABLE; LOSS if stable loss."""
    if sr["verdict"] == "REGIME_STABLE" and all(m > 0 for m in sr["medians"]):
        return "EDGE"
    if sr["verdict"] == "REGIME_STABLE_LOSS":
        return "LOSS"
    return "NO_EDGE"


def baseline_edge_assets():
    """EDGE assets of ungated lookback-5 momentum at 1x cost (R-001 anchor)."""
    with open(BASELINE_ARTIFACT) as f:
        art = json.load(f)
    edge = []
    for ticker, per_mult in art["per_asset"].items():
        cell = per_mult[str(COST_MULTIPLIER)][str(LOOKBACK)]
        if cell["verdict"] == "REGIME_STABLE" and all(
                m > 0 for m in cell["medians"]):
            edge.append(ticker)
    return sorted(edge), art


def sizing_verdict(sized_edge, base_edge):
    """Predeclared preservation rule (see module docstring)."""
    if len(sized_edge) >= len(base_edge) and all(
            t in sized_edge for t in base_edge):
        return "SIZING_PRESERVED"
    return "SIZING_NOT_PRESERVED"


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

    print("\n=== 3. Leakage + no-leverage review per asset (AMZN/JPM, 1x cost) ===")
    target = ["AMZN", "JPM"]
    tickers = {}
    for ticker in target:
        bars, dates = bt.load_ticker(ticker)
        tickers[ticker] = bars
        closes = bars.closes_array()
        signals = sized_signals(closes)
        bt.check_signal_integrity(signals, [b.date for b in bars], warmup=0)
        res = bt.run_bars(list(bars), signals, cost_cfg(0))
        bt.check_equity_matches_fills(res.equity_curve, res.trades, closes, 1e6)
        total_return = (res.equity_curve[-1] - 1e6) / 1e6
        stats = sizing_stats(signals)
        assert stats["max_abs_weight"] <= 1.0, f"{ticker}: leverage"
        print(f"  {ticker}: {bars.n_bars} bars, sized signals {len(signals)}, "
              f"leakage [PASS], no-leverage [PASS], "
              f"total_return {total_return:+.3f}, trades {len(res.trades)}, "
              f"active_bars {stats['n_active_bars']}, "
              f"mean|w| {stats['mean_abs_weight']:.4f}, "
              f"max|w| {stats['max_abs_weight']:.4f}")
    print("  no-look-ahead: momentum sign at bar t uses closes[:t] only; sizing "
          "vol uses closes[t-60:t] only (strictly past).")

    print("\n=== 4. Baseline ungated anchor (R-001 1x cost, lookback=5) ===")
    base_edge, base_art = baseline_edge_assets()
    print(f"  baseline EDGE ({len(base_edge)}): {base_edge}")

    print("\n=== 5. Vol-sized momentum regime-stability gate (10 assets, 1x cost) ===")
    print(f"  sizing: weight = direction x min(1.0, {VOL_TARGET}/rv{VOL_WINDOW}), "
          f"lookback={LOOKBACK}, no leverage\n")

    all_tickers = {}
    for entry in manifest["entries"]:
        ticker = entry["ticker"]
        all_tickers[ticker] = bt.load_ticker(ticker)[0]
    ticker_order = list(all_tickers.keys())

    per_asset = {}
    classes = {}
    for ticker in ticker_order:
        sr = segment_result(ticker, all_tickers[ticker])
        cls = asset_class(sr)
        sr["class"] = cls
        per_asset[ticker] = sr
        classes[ticker] = cls
        print(f"  {ticker:6s} verdict={sr['verdict']:22s} class={cls:8s} "
              f"medians={sr['medians']} nulls={sr['null_medians']} "
              f"active_share={sr['sizing']['active_share']} "
              f"mean|w|={sr['sizing']['mean_abs_weight']}")

    sized_edge = sorted(t for t, c in classes.items() if c == "EDGE")
    verdict_counts = {}
    for sr in per_asset.values():
        verdict_counts[sr["verdict"]] = verdict_counts.get(sr["verdict"], 0) + 1
    gained = sorted(set(sized_edge) - set(base_edge))
    lost = sorted(set(base_edge) - set(sized_edge))
    classification = sizing_verdict(sized_edge, base_edge)

    print(f"\n  sized EDGE ({len(sized_edge)}): {sized_edge}")
    print(f"  gained vs baseline: {gained}; lost vs baseline: {lost}")
    print(f"  sized verdict counts: {verdict_counts}")
    print(f"  sizing classification (predeclared): {classification}\n")

    # Determinism: rerun AMZN/JPM and assert identical output.
    res2 = {t: segment_result(t, tickers[t]) for t in target}
    out1 = json.dumps({t: {k: v for k, v in per_asset[t].items() if k != "class"}
                       for t in target}, sort_keys=True)
    out2 = json.dumps(res2, sort_keys=True)
    print("determinism: r1 == r2: {}".format(out1 == out2))
    assert out1 == out2, "non-deterministic output"

    artifact = dict(
        dataset_id=DATASET_ID,
        seed=SEED,
        lookback=LOOKBACK,
        vol_window=VOL_WINDOW,
        vol_target=VOL_TARGET,
        max_abs_weight=1.0,
        base_cost=BASE_COST,
        cost_multiplier=COST_MULTIPLIER,
        train=TRAIN, test=TEST, warmup=WARM, overlap=OVERLAP,
        window=WINDOW, n_blocks=N_BLOCKS, min_segment_bars=MIN_SEGMENT_BARS,
        baseline_ref="state/check_artifacts/momentum_cost_sensitivity_results.json",
        baseline_edge_assets=base_edge,
        per_asset=per_asset,
        universe=dict(
            ticker_order=ticker_order,
            verdict_counts=verdict_counts,
            edge_assets=sized_edge,
            edge_count=len(sized_edge),
            baseline_edge_count=len(base_edge),
            gained_assets=gained,
            lost_assets=lost,
            baseline_retained=all(t in sized_edge for t in base_edge),
            sizing_classification=classification,
            per_asset_class=classes,
        ),
    )
    with open(ARTIFACT_PATH, "w") as f:
        json.dump(artifact, f, indent=2, sort_keys=True)
    print("artifact written to: {}".format(ARTIFACT_PATH))
    print("NOTE: research/simulation only. No live trading or production "
          "execution. Volatility-sized momentum across the collected "
          "universe: exploratory simulation.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
