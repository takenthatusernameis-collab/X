"""Past-only volatility-gated momentum check on the collected universe.

Primary question (R-003): does a single past-only volatility gate create a
predeclared robustness improvement for the qualified momentum effect?

Predeclared design (fixed BEFORE first execution; no threshold search):
- Signal: `bt.vol_gated_momentum_signals` -- lookback-5 momentum (long/short
  the previous 5-day return, hold 1 day, daily rebalance) emitted ONLY when
  trailing-60d realized volatility (annualized) is < 0.25; neutral otherwise
  and before the 60-bar vol window. Threshold 0.25 is the repository's
  canonical turbulent boundary (`active_when_turbulent` in
  regime_stability.py); window 60 matches the framework regime classifier
  (`volatility_blocks`). The gate uses closes[i-60:i] only -- past-only.
- Cost: zero cost (`BacktestConfig()` default, same as momentum.py), so the
  gated zero-cost column anchors against momentum_results.json lookback-5.
- Gate stack (same as momentum.py / momentum_cost_sensitivity.py):
  manifest integrity -> preflight -> leakage (AMZN/JPM) ->
  stress_segments walk-forward regime-stability gate (train=252d/test=84d/
  warmup=60d/overlap=60d, 4 volatility blocks, min_segment_bars=400) with a
  matched coin-flip null at the same settings -> determinism (AMZN/JPM rerun).

Classification rule (predeclared before execution, applied mechanically):
- Per asset: EDGE if verdict REGIME_STABLE with uniformly positive medians;
  LOSS if REGIME_STABLE_LOSS; else NO_EDGE.
- Improvement rule: the gate is RETAINED as a robustness improvement ONLY IF
  (a) gated EDGE count >= 7/10 (baseline ungated lookback-5 = 6/10 uniformly
  positive REGIME_STABLE; NVDA is REGIME_STABLE but one median is negative),
  AND (b) all 6 baseline EDGE assets (AAPL, MSFT, GOOGL, AMZN, META, TSLA)
  remain EDGE under the gate. Otherwise the gate is UNSUPPORTED (falsified
  as a robustness improvement), regardless of secondary patterns.
- Baseline anchor: ungated lookback-5 medians from
  state/check_artifacts/momentum_results.json are loaded and compared;
  gated medians are reported alongside them.

No tuning after seeing results; the only new dimension is the single
predeclared gate. Research/simulation only.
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
VOL_THRESHOLD = 0.25
TRAIN, TEST, WARM, OVERLAP = 252, 84, 60, 60
WINDOW = 60
N_BLOCKS = 4
MIN_SEGMENT_BARS = 400
BASELINE_EDGE_ASSETS = ("AAPL", "MSFT", "GOOGL", "AMZN", "META", "TSLA")
ARTIFACT_DIR = Path.cwd() / "state" / "check_artifacts"
ARTIFACT_PATH = ARTIFACT_DIR / "momentum_vol_gate_results.json"
BASELINE_ARTIFACT = ARTIFACT_DIR / "momentum_results.json"


def gated_signals(closes):
    return bt.vol_gated_momentum_signals(
        closes, lookback=LOOKBACK, vol_window=VOL_WINDOW,
        vol_threshold=VOL_THRESHOLD)


def segment_result(ticker, bars):
    """Walk-forward regime-stability result for one ticker (gated signal)."""
    closes = bars.closes_array() if isinstance(bars, bt.BarSequence) else np.array(
        [float(b.close) for b in bars], dtype=np.float64)
    labels = bt.volatility_blocks(closes, n_blocks=N_BLOCKS, window=WINDOW)
    seg_fn = bt.segment_fn_from_labels(labels)
    sig = gated_signals(closes)
    if len(sig) != len(closes):
        raise ValueError(f"{ticker}: signals {len(sig)} != bars {len(closes)}")
    active = sum(1 for s in sig if abs(s.weight) > 0.0) / float(len(sig))
    res = bt.stress_segments(
        signals_fn=bt.vol_gated_momentum_signals,
        bars=bars,
        signals=sig,
        param_grid=[{"lookback": LOOKBACK, "vol_window": VOL_WINDOW,
                     "vol_threshold": VOL_THRESHOLD}],
        baseline=(("lookback", LOOKBACK), ("vol_window", VOL_WINDOW),
                  ("vol_threshold", VOL_THRESHOLD)),
        segment_fn=seg_fn,
        train_window=TRAIN,
        test_window=TEST,
        warmup=WARM,
        overlap_window=OVERLAP,
        cfg=bt.BacktestConfig(),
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
        n_active_bars=sum(1 for s in sig if abs(s.weight) > 0.0),
        active_share=round(active, 4),
        verdict=res.overall_verdict,
    )


def asset_class(sr):
    """EDGE if uniformly positive REGIME_STABLE; LOSS if stable loss."""
    if sr["verdict"] == "REGIME_STABLE" and all(m > 0 for m in sr["medians"]):
        return "EDGE"
    if sr["verdict"] == "REGIME_STABLE_LOSS":
        return "LOSS"
    return "NO_EDGE"


def gate_verdict(classes):
    """Predeclared improvement rule (see module docstring)."""
    edge = [t for t, c in classes.items() if c == "EDGE"]
    retained = all(t in edge for t in BASELINE_EDGE_ASSETS)
    if len(edge) >= 7 and retained:
        return "GATE_RETAINED"
    return "GATE_UNSUPPORTED"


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

    print("\n=== 3. Leakage review per asset (AMZN/JPM gated momentum) ===")
    target = ["AMZN", "JPM"]
    tickers = {}
    for ticker in target:
        bars, dates = bt.load_ticker(ticker)
        tickers[ticker] = bars
        closes = bars.closes_array()
        signals = gated_signals(closes)
        bt.check_signal_integrity(signals, [b.date for b in bars], warmup=0)
        res = bt.run_bars(list(bars), signals, bt.BacktestConfig())
        bt.check_equity_matches_fills(res.equity_curve, res.trades, closes, 1e6)
        total_return = (res.equity_curve[-1] - 1e6) / 1e6
        n_active = sum(1 for s in signals if abs(s.weight) > 0.0)
        print(f"  {ticker}: {bars.n_bars} bars, gated signals {len(signals)}, "
              f"leakage [PASS], total_return {total_return:+.3f}, "
              f"trades {len(res.trades)}, active_bars {n_active}")
    print("  no-look-ahead: momentum sign at bar t uses closes[:t] only; gate "
          "vol uses closes[t-60:t] only (strictly past).")

    print("\n=== 4. Baseline ungated anchor (momentum_results.json lookback=5) ===")
    with open(BASELINE_ARTIFACT) as f:
        baseline_art = json.load(f)
    baseline_per_asset = baseline_art["universe"]["per_asset"]
    baseline_classes = {t: asset_class(baseline_per_asset[t])
                        for t in baseline_per_asset}
    baseline_edge = sorted(t for t, c in baseline_classes.items() if c == "EDGE")
    print(f"  baseline EDGE ({len(baseline_edge)}): {baseline_edge}")
    print(f"  baseline verdict counts: {baseline_art['universe']['verdict_counts']}")

    print("\n=== 5. Gated momentum regime-stability gate (10 assets) ===")
    print(f"  gate: vol_{VOL_WINDOW}d < {VOL_THRESHOLD} (canonical turbulent "
          f"boundary), lookback={LOOKBACK}, zero cost\n")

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
              f"active_share={sr['active_share']}")

    edge_assets = sorted(t for t, c in classes.items() if c == "EDGE")
    verdict_counts = {}
    for sr in per_asset.values():
        verdict_counts[sr["verdict"]] = verdict_counts.get(sr["verdict"], 0) + 1
    improved_assets = sorted(set(edge_assets) - set(baseline_edge))
    lost_assets = sorted(set(baseline_edge) - set(edge_assets))
    gate_class = gate_verdict(classes)

    print(f"\n  gated EDGE ({len(edge_assets)}): {edge_assets}")
    print(f"  gained vs baseline: {improved_assets}; lost vs baseline: {lost_assets}")
    print(f"  gated verdict counts: {verdict_counts}")
    print(f"  gate classification (predeclared): {gate_class}\n")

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
        vol_threshold=VOL_THRESHOLD,
        train=TRAIN, test=TEST, warmup=WARM, overlap=OVERLAP,
        window=WINDOW, n_blocks=N_BLOCKS, min_segment_bars=MIN_SEGMENT_BARS,
        baseline_ref="state/check_artifacts/momentum_results.json",
        baseline_edge_assets=baseline_edge,
        per_asset=per_asset,
        universe=dict(
            ticker_order=ticker_order,
            verdict_counts=verdict_counts,
            edge_assets=edge_assets,
            edge_count=len(edge_assets),
            baseline_edge_count=len(baseline_edge),
            gained_assets=improved_assets,
            lost_assets=lost_assets,
            baseline_retained=all(t in edge_assets for t in baseline_edge),
            gate_classification=gate_class,
            per_asset_class=classes,
        ),
    )
    with open(ARTIFACT_PATH, "w") as f:
        json.dump(artifact, f, indent=2, sort_keys=True)
    print("artifact written to: {}".format(ARTIFACT_PATH))
    print("NOTE: research/simulation only. No live trading or production "
          "execution. Volatility-gated momentum across the collected "
          "universe: exploratory simulation.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
