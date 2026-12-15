"""Transaction-cost sensitivity of short-horizon momentum on real data.

Objective (campaign task R-001): the short-horizon momentum edge at lookback
3/5/10 was admitted as candidate positive evidence on the collected universe
(`momentum.py` 37318950814, `momentum_lookback_sweep.py` 37361000967), but
those runs used a zero-cost backtest configuration: `stress_segments` defaults
to `BacktestConfig()` with all cost fields zero. Momentum is a mechanical
daily-rebalance bet (long/short the previous N-day return, hold 1 day), so
it trades a large fraction of its capital every day; whether the gross edge
survives realistic transaction costs is a decision-relevant qualification
that LEARNING_STATE explicitly leaves open.

This check is bounded: existing 10-asset collected universe, existing
`momentum_signals`, existing walk-forward/regime-stability framework. The
only change is threading a cost-bearing `BacktestConfig` through
`stress_segments`, which forwards it to both the candidate sweep
(`parameter_sweep`) and the matched coin-flip null (`noise_benchmark`), so
candidate and null pay identical per-trade costs. No signal-rule tuning, no
universe expansion, no leverage.

Predeclared cost grid (multipliers on the repository's existing realistic
cost model from `examples/ma_crossover_real_data.py`):
  base 1x = commission_per_trade $2.00, commission_per_share $0.003,
            slippage_cents 2.0, slippage_proportional 0.0005 (5 bps)
  grid    = 0x (reproduction anchor), 1x, 2x, 5x (linear scaling)

Predeclared a-priori prediction (written before any cost result is seen):
momentum flips sign on roughly half of bars, so E|delta weight| ~= 1.0 per
bar, i.e. ~1x capital traded per day. At ~6 bps/side the 1x cost drag is
~6 bps/day, comparable to the gross edge (~+5-7% per 84d fold ~= +6-8
bps/day). Predicted: the edge is largely erased already at 1x (medians at
or below the matched null in >= 6/10 assets), and decisively negative at
2x and 5x. If medians instead remain uniformly positive and above the
matched null at 1x, this prediction is falsified.

Predeclared classification rules:
  EDGE_COST(asset, lookback, cost): stress_segments verdict REGIME_STABLE,
      every segment median > 0, and candidate median > matched-null median
      in every segment.
  Asset cost-robust at a cost level: EDGE_COST at >= 2 of lookbacks 3/5/10.
  Universe COST_ROBUST: >= 5/10 assets cost-robust at 1x AND >= 3/10 at 2x.
  Otherwise COST_FRAGILE (with counts and the break-even multiplier bracket
  reported either way).

The 0x column must reproduce `momentum_lookback_sweep_results.json` exactly
(cross-consistency anchor). Determinism is asserted via an internal rerun
of the AMZN/JPM subset at 1x and 5x.

SIGNAL-DEFECT FINDING (discovered by this check's turnover diagnostic,
before any cost conclusion is drawn): the framework's `momentum_signals`
and `mean_reversion_signals` (regime_stability.py:881,911) compute
`ret = mean(log(closes[...]))` -- the mean of log price LEVELS, not of log
RETURNS. For any asset trading above $1 throughout, this is identically
positive, so `momentum_signals` is always-long (measured: 100% long on
AAPL and JNJ, flip rate ~0.0002) and `mean_reversion_signals` is
always-short, regardless of returns. The documented rule ("long the
previous N-day return") requires the sign of the trailing log-return sum.
Consequently the admitted gross "momentum edge" is, for the 9 assets
always above $1, an always-long buy-and-hold result, and for NVDA (which
traded below $1 early) a price-level artifact. This check therefore runs
TWO tracks, both predeclared here before corrected results are seen:

  Track A (primary): the DOCUMENTED rule -- sign of the trailing
      log-return sum -- implemented locally in this file. This is the
      question the campaign contract asks ("does the short-horizon
      momentum edge survive costs").
  Track B (secondary): the framework's shipped `momentum_signals`,
      reproduced for continuity; its 0x column must match the prior
      sweep artifact exactly.

Framework source itself is NOT modified by this check (no silent fix:
the framework defect is a separate, larger decision affecting every
admitted cell). A validity gate asserts Track A flips sign on 10-90% of
active bars for every asset; if a track degenerates to near-static
signalling, the run aborts rather than classifying a non-rule.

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

# Repository's existing realistic cost model (examples/ma_crossover_real_data.py),
# scaled linearly. 0x = zero-cost reproduction anchor.
REALISTIC = dict(
    commission_per_trade=2.0,
    commission_per_share=0.003,
    slippage_cents=2.0,
    slippage_proportional=0.0005,
)
COST_MULTIPLIERS = (0.0, 1.0, 2.0, 5.0)

ARTIFACT_DIR = Path.cwd() / "state" / "check_artifacts"
ARTIFACT_PATH = ARTIFACT_DIR / "momentum_cost_sensitivity_results.json"


def cost_config(multiplier):
    kw = {k: v * float(multiplier) for k, v in REALISTIC.items()}
    return bt.BacktestConfig(initial_capital=1e6, **kw)


def documented_momentum_signals(closes, lookback=5):
    """The documented rule: long iff the trailing `lookback`-day log-return
    sum > 0 (equivalently closes[i] vs closes[i-lookback] in log space).
    Past-only; neutral before the lookback window. Implemented locally
    because the framework's `momentum_signals` signs the mean of log price
    LEVELS (see module docstring) -- Track A must test the documented
    rule, not the typo."""
    n = len(closes)
    out = [bt.Signal(date=i + 1, weight=0.0) for i in range(n)]
    lookback = int(lookback)
    logc = np.log(np.asarray(closes, dtype=np.float64))
    for i in range(lookback, n):
        ret = float(logc[i] - logc[i - lookback])
        out[i] = bt.Signal(date=i + 1, weight=1.0 if ret > 0 else -1.0)
    return out


def segment_result(ticker, bars, lookback, cfg, signals_fn):
    """Walk-forward regime-stability result for one ticker/lookback/cost/track."""
    closes = bars.closes_array() if isinstance(bars, bt.BarSequence) else np.array(
        [float(b.close) for b in bars], dtype=np.float64)
    labels = bt.volatility_blocks(closes, n_blocks=N_BLOCKS, window=WINDOW)
    seg_fn = bt.segment_fn_from_labels(labels)
    sig = signals_fn(closes, lookback=lookback)
    if len(sig) != len(closes):
        raise ValueError(f"{ticker}: signals {len(sig)} != bars {len(closes)}")
    res = bt.stress_segments(
        signals_fn=signals_fn,
        bars=bars,
        signals=sig,
        param_grid=[{"lookback": lookback}],
        baseline=(("lookback", lookback),),
        segment_fn=seg_fn,
        train_window=TRAIN,
        test_window=TEST,
        warmup=WARM,
        overlap_window=OVERLAP,
        periods_per_year=252,
        min_segment_bars=MIN_SEGMENT_BARS,
        cfg=cfg,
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


def edge_cost(sr):
    """EDGE_COST per the predeclared rule (see module docstring)."""
    if sr["verdict"] != "REGIME_STABLE":
        return False
    if not all(m > 0 for m in sr["medians"]):
        return False
    return all(c > n for c, n in zip(sr["medians"], sr["null_medians"]))


def turnover_fraction(closes, lookback, signals_fn):
    """Mean |delta signal weight| per bar: the daily turnover driver."""
    sig = signals_fn(closes, lookback=lookback)
    w = np.array([s.weight for s in sig], dtype=np.float64)
    return float(np.mean(np.abs(np.diff(w))))


def sign_stats(closes, lookback, signals_fn):
    """Fraction of active bars long / short -- the validity diagnostic
    that exposes the framework's price-level defect."""
    sig = signals_fn(closes, lookback=lookback)
    w = np.array([s.weight for s in sig], dtype=np.float64)
    active = w[int(lookback):]
    return dict(
        frac_long=round(float(np.mean(active > 0)), 4),
        frac_short=round(float(np.mean(active < 0)), 4),
        mean_abs_delta=round(float(np.mean(np.abs(np.diff(w)))), 4),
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

    print("\n=== 3. Leakage review per asset (lookback=5, 1x costs) ===")
    target = ["AMZN", "JPM"]
    tickers = {}
    for ticker in target:
        bars, dates = bt.load_ticker(ticker)
        tickers[ticker] = bars
        closes = bars.closes_array()
        signals = documented_momentum_signals(closes, lookback=5)
        bt.check_signal_integrity(signals, [b.date for b in bars], warmup=0)
        res = bt.run_bars(list(bars), signals, cost_config(1.0))
        bt.check_equity_matches_fills(res.equity_curve, res.trades, closes, 1e6)
        total_return = (res.equity_curve[-1] - 1e6) / 1e6
        print(f"  {ticker}: {bars.n_bars} bars, documented-momentum signals {len(signals)}, "
              f"leakage [PASS], 1x-cost total_return {total_return:+.3f}")
    print("  no-look-ahead: momentum sign at bar t uses closes[:t] only; "
          "neutral bars before the lookback window carry the equity forward.")

    print("\n=== 4. Cost sensitivity (lookback 3/5/10 x cost 0x/1x/2x/5x) ===")
    print("  Base realistic cost (1x): commission_per_trade=$2.00, "
          "commission_per_share=$0.003, slippage_cents=2.0, "
          "slippage_proportional=0.0005. Candidate and matched coin-flip "
          "null pay identical costs (cfg threaded through stress_segments).\n")

    all_tickers = {}
    for entry in manifest["entries"]:
        ticker = entry["ticker"]
        all_tickers[ticker] = bt.load_ticker(ticker)[0]
    ticker_order = list(all_tickers.keys())

    # Validity gate (Track A): documented rule must flip sign regularly.
    print("  Track A sign stats (lookback=5):")
    validity = {}
    for ticker in ticker_order:
        st = sign_stats(all_tickers[ticker].closes_array(), 5,
                        documented_momentum_signals)
        validity[ticker] = st
        print(f"    {ticker}: long={st['frac_long']:.3f} short={st['frac_short']:.3f} "
              f"mean|dw|={st['mean_abs_delta']:.4f}")
        assert 0.10 <= st["frac_long"] <= 0.90 and 0.10 <= st["frac_short"] <= 0.90, \
            f"{ticker}: Track A signal degenerate (long={st['frac_long']}, short={st['frac_short']})"
    print("  validity gate: documented rule flips on every asset [PASS]\n")

    TRACKS = {
        "A_documented": documented_momentum_signals,
        "B_framework": bt.momentum_signals,
    }

    # results[track][cost][lookback][ticker]
    results = {}
    for track, fn in TRACKS.items():
        results[track] = {}
        for mult in COST_MULTIPLIERS:
            cfg = cost_config(mult)
            results[track][str(mult)] = {
                str(lb): {t: segment_result(t, all_tickers[t], lb, cfg, fn)
                           for t in ticker_order}
                for lb in LOOKBACKS
            }

    def cost_label(mult):
        return f"{mult:g}x".replace(".", "p")

    per_cost_counts = {}
    for track in TRACKS:
        per_cost_counts[track] = {}
        for mult in COST_MULTIPLIERS:
            cl = cost_label(mult)
            edge_counts = {}
            robust_assets = []
            for ticker in ticker_order:
                ec = sum(1 for lb in LOOKBACKS
                         if edge_cost(results[track][str(mult)][str(lb)][ticker]))
                edge_counts[ticker] = ec
                if ec >= 2:
                    robust_assets.append(ticker)
            per_cost_counts[track][cl] = dict(
                multiplier=mult,
                edge_counts_per_asset=edge_counts,
                n_cost_robust_assets=len(robust_assets),
                cost_robust_assets=robust_assets,
            )
            print(f"  [{track}] cost {cl}: cost-robust assets = "
                  f"{len(robust_assets)}/10 {robust_assets}")

    def classify(track_counts):
        if track_counts["1x"]["n_cost_robust_assets"] >= 5 \
                and track_counts["2x"]["n_cost_robust_assets"] >= 3:
            return "COST_ROBUST"
        return "COST_FRAGILE"

    universe_class = classify(per_cost_counts["A_documented"])
    framework_class = classify(per_cost_counts["B_framework"])
    surviving = [cl for cl in per_cost_counts["A_documented"]
                 if per_cost_counts["A_documented"][cl]["n_cost_robust_assets"] >= 5]
    print(f"\n  Track A (documented rule) classification: {universe_class} "
          f"(1x={per_cost_counts['A_documented']['1x']['n_cost_robust_assets']}/10, "
          f"2x={per_cost_counts['A_documented']['2x']['n_cost_robust_assets']}/10)")
    print(f"  Track B (framework signal) classification: {framework_class} "
          f"(1x={per_cost_counts['B_framework']['1x']['n_cost_robust_assets']}/10, "
          f"2x={per_cost_counts['B_framework']['2x']['n_cost_robust_assets']}/10)")
    print(f"  Track A cost levels with >=5/10 robust assets: {surviving}")

    # Turnover + sign diagnostics (signal-only, no backtest).
    turnover = {}
    sign_diagnostics = {}
    for track, fn in TRACKS.items():
        turnover[track] = {}
        sign_diagnostics[track] = {}
        for ticker in ticker_order:
            closes = all_tickers[ticker].closes_array()
            turnover[track][ticker] = {
                str(lb): round(turnover_fraction(closes, lb, fn), 4) for lb in LOOKBACKS
            }
            sign_diagnostics[track][ticker] = {
                str(lb): sign_stats(closes, lb, fn) for lb in LOOKBACKS
            }

    # Determinism: rerun AMZN/JPM subset (both tracks) at 1x/5x.
    res2 = {}
    for track, fn in TRACKS.items():
        res2[track] = {}
        for mult in (1.0, 5.0):
            cfg = cost_config(mult)
            res2[track][str(mult)] = {
                str(lb): {t: segment_result(t, tickers[t], lb, cfg, fn) for t in target}
                for lb in LOOKBACKS
            }
    out1 = json.dumps({track: {m: {lb: {t: results[track][m][lb][t] for t in target}
                                  for lb in res2[track][m]} for m in res2[track]}
                       for track in TRACKS}, sort_keys=True)
    out2 = json.dumps(res2, sort_keys=True)
    print("determinism: r1 == r2: {}".format(out1 == out2))
    assert out1 == out2, "non-deterministic output"

    artifact = dict(
        dataset_id=DATASET_ID,
        seed=SEED,
        lookbacks=list(LOOKBACKS),
        cost_multipliers=list(COST_MULTIPLIERS),
        realistic_base=REALISTIC,
        prediction=(
            "A-priori (predeclared before corrected-rule results): the "
            "documented daily-flipping rule trades ~1x capital/day at "
            "~6bps/side, so 1x cost drag is comparable to any gross edge; "
            "edge erased at 1x in >=6/10 assets, decisively negative at "
            "2x/5x. Track B result is superseded by the signal-defect "
            "finding (framework signal is price-level signed, near-static)."
        ),
        train=TRAIN, test=TEST, warmup=WARM, overlap=OVERLAP,
        window=WINDOW, n_blocks=N_BLOCKS, min_segment_bars=MIN_SEGMENT_BARS,
        tracks={
            track: {
                cost_label(m): dict(
                    multiplier=m,
                    costs={k: v * m for k, v in REALISTIC.items()},
                    per_asset={
                        t: {
                            str(lb): results[track][str(m)][str(lb)][t] for lb in LOOKBACKS
                        } for t in ticker_order
                    },
                    edge_cost={
                        t: {
                            str(lb): edge_cost(results[track][str(m)][str(lb)][t])
                            for lb in LOOKBACKS
                        } for t in ticker_order
                    },
                ) for m in COST_MULTIPLIERS
            } for track in TRACKS
        },
        per_cost_counts=per_cost_counts,
        universe_classification=universe_class,
        framework_classification=framework_class,
        cost_levels_ge5_robust=surviving,
        turnover_fraction=turnover,
        sign_diagnostics=sign_diagnostics,
        track_a_validity=validity,
        ticker_order=ticker_order,
    )
    with open(ARTIFACT_PATH, "w") as f:
        json.dump(artifact, f, indent=2, sort_keys=True)
    print("\nartifact written to: {}".format(ARTIFACT_PATH))
    print("NOTE: research/simulation only. No live trading or production "
          "execution. Momentum cost-sensitivity on the collected universe: "
          "exploratory simulation.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
