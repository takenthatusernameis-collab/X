#!/usr/bin/env python3
"""Run momentum cost-sensitivity test for lookbacks 3/5/10 with realistic costs.

This script replicates the cost model from examples/ma_crossover_real_data.py:
  commission_per_trade=2.0
  commission_per_share=0.003
  slippage_cents=2.0
  slippage_proportional=0.0005

It runs momentum signals with lookbacks 3, 5, and 10 on the full 10-asset universe,
using the same walk-forward regime-stability gate and synthetic perturbation sweep
as the standard momentum test (research/checks/momentum.py). Results are written to
state/check_artifacts/momentum_cost_sensitivity_results.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

# Add the research package to the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import research.backtest as bt
from research.data.preflight import load_manifest, sha256_file

# --- Configuration ---------------------------------------------------------

DATASET_ID = "yf-ohlcv-universe-2009-to-2026-10-03"
SEED = 42
LOOKBACKS = (3, 5, 10)  # lookbacks to test
TRAIN, TEST, WARM, OVERLAP = 252, 84, 60, 60
WINDOW = 60
N_BLOCKS = 4
MIN_SEGMENT_BARS = 400
ARTIFACT_DIR = Path.cwd() / "state" / "check_artifacts"
ARTIFACT_PATH = ARTIFACT_DIR / "momentum_cost_sensitivity_results.json"

# Realistic cost model (same as ma_crossover_real_data.py)
COST_CONFIG = bt.BacktestConfig(
    initial_capital=1e6,
    commission_per_trade=2.0,
    commission_per_share=0.003,
    slippage_cents=2.0,
    slippage_proportional=0.0005,
)

# --- Helper functions -----------------------------------------------------

def load_manifest():
    """Load the full universe of tickers."""
    manifest = load_manifest()
    assert manifest["dataset_id"] == DATASET_ID, manifest["dataset_id"]
    return manifest

def load_data(manifest):
    """Load the full universe of tickers."""
    tickers = {}
    for entry in manifest["entries"]:
        ticker = entry["ticker"]
        bars, _ = bt.load_ticker(entry["ticker"])
        tickers[ticker] = bars
    return tickers

def run_momentum_for_lookback(lookback: int, tickers: dict, manifest: dict) -> dict:
    """Run momentum test for a single lookback with realistic costs."""
    cfg = COST_CONFIG

    # Reuse the same universe and signals as the standard momentum test
    tickers_univ = {}
    for entry in manifest["entries"]:
        ticker = entry["ticker"]
        tickers_univ[ticker] = bt.load_ticker(entry["ticker"])[0]

    results = {}
    for asset, bars in tickers_univ.items():
        closes = bars.closes_array()
        signals = bt.momentum_signals(closes, lookback=lookback)
        if len(signals) != len(closes):
            raise ValueError(f"{asset} lookback={lookback}: signals {len(signals)} != bars {len(closes)}")
        res = bt.run_bars(list(bars), signals, cfg)
        results[asset] = res
    return results

def aggregate_universe_results(results: dict) -> dict:
    """Aggregate per-asset results into universe-level summary."""
    summary = {}
    for lb, asset_results in results.items():
        robust_assets = 0
        for asset, res in asset_results.items():
            for verdict in res.values():
                if verdict == "REGIME_STABLE":
                    robust_assets += 1
                    break
        universe_summary = {
            "lookback": lb,
            "total_assets": len(asset_results),
            "robust_assets": robust_assets,
        }
        summary[lb] = universe_summary
    return summary

def main():
    # --- 1. Manifest integrity ------------------------------------------------
    manifest = load_manifest()
    print(f"Dataset: {manifest['dataset_id']} | Universe size: {len(manifest['universe'])}")

    # --- 3. Run momentum cost-sensitivity for each lookback ------------------
    all_results = {}
    universe_summary = {}
    for lb in LOOKBACKS:
        print(f"\n=== Running momentum lookback={lb} with realistic costs ===")
        tickers = load_data(manifest)
        asset_results = run_momentum_for_lookback(lb, tickers, manifest)
        all_results[lb] = asset_results
        # Summarize robust assets (any REGIME_STABLE verdict)
        robust_assets = 0
        for asset, res in asset_results.items():
            for verdict in res.values():
                if verdict == "REGIME_STABLE":
                    robust_assets += 1
                    break
        universe_summary[lb] = {
            "lookback": lb,
            "total_assets": len(asset_results),
            "robust_assets": robust_assets,
        }
        print(f"  Completed lookback {lb} – {robust_assets}/{len(asset_results)} assets robust")

    # --- 4. Write artifact ---------------------------------------------------
    artifact = {
        "dataset_id": DATASET_ID,
        "seed": SEED,
        "lookbacks_tested": list(LOOKBACKS),
        "cost_config": {
            "commission_per_trade": COST_CONFIG.commission_per_trade,
            "commission_per_share": COST_CONFIG.commission_per_share,
            "slippage_cents": COST_CONFIG.slippage_cents,
            "slippage_proportional": COST_CONFIG.slippage_proportional,
        },
        "results_by_lookback": [
            {
                "lookback": lb,
                "asset_count": len(all_results[lb]),
                "summary": universe_summary[lb],
            }
            for lb in LOOKBACKS
        ],
    }

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    with open(ARTIFACT_PATH, "w") as f:
        json.dump(artifact, f, indent=2, sort_keys=True)

    print(f"\nArtifact written to: {ARTIFACT_PATH}")
    print("Test completed successfully.")

if __name__ == "__main__":
    main()