import json
import numpy as np
from research.backtest.real_data import load_ticker
from research.backtest.regime_stability import momentum_signals
from research.backtest.perturbation import random_signals
from research.backtest.engine import Backtest, BacktestConfig
from research.backtest.metrics import compute_metrics

# Load universe
with open('research/data/manifest.json') as f:
    manifest = json.load(f)
tickers = manifest['universe']

# Output directory
import os
os.makedirs('state/campaign/runs/50249262678/agents', exist_ok=True)

# Parameters
LOOKBACKS = [3, 5, 10]
COST_CONFIG = {
    'commission_per_trade': 2.0,
    'commission_per_share': 0.003,
    'slippage_cents': 2.0,
    'slippage_proportional': 0.0005,
    'target_exposure': 1.0,
    'initial_capital': 1e6,
    'warmup_periods': 0,
}

def get_seed(idx):
    return idx + 1  # deterministic per ticker

def process_ticker(ticker, lookback):
    # Load bars
    bars, dates = load_ticker(ticker)
    closes = bars.closes_array()
    n = len(closes)
    
    # Momentum signals
    mom_signals = momentum_signals(closes, lookback=lookback)
    
    # Null signals (coin-flip)
    null_signals = random_signals(n=n, seed=get_seed(tickers.index(ticker)))
    
    # Backtest config
    cfg = BacktestConfig(**COST_CONFIG)
    
    # Run momentum backtest
    result_mom = Backtest(cfg).run(list(bars), mom_signals)
    equity_mom = result_mom.equity_curve
    # Avoid log errors: ensure equity is positive
    equity_mom = np.maximum(equity_mom, 1e-12)
    log_ret_mom = np.log(equity_mom[1:] / equity_mom[:-1])
    mom_median_log = np.median(log_ret_mom)
    
    # Run null backtest
    result_null = Backtest(cfg).run(list(bars), null_signals)
    equity_null = result_null.equity_curve
    equity_null = np.maximum(equity_null, 1e-12)
    log_ret_null = np.log(equity_null[1:] / equity_null[:-1])
    null_median_log = np.median(log_ret_null)
    
    # Effective tolerance: 2 * std(null log returns) / sqrt(n_folds)
    # n_folds = 1 (single backtest)
    null_std = np.std(log_ret_null) if len(log_ret_null) > 1 else 0.0
    tolerance = 2 * null_std / np.sqrt(1)  # sqrt(1) = 1
    
    cost_robust = mom_median_log > null_median_log + tolerance
    
    return {
        'ticker': ticker,
        'lookback': lookback,
        'mom_median_log': mom_median_log,
        'null_median_log': null_median_log,
        'tolerance': tolerance,
        'cost_robust': cost_robust
    }

# Run analysis
results = []
for lookback in LOOKBACKS:
    lookback_results = []
    for i, ticker in enumerate(tickers):
        res = process_ticker(ticker, lookback)
        lookback_results.append(res)
    results.append((lookback, lookback_results))

# Aggregate per lookback
summary = {}
for lookback, lookback_results in results:
    robust_count = sum(1 for r in lookback_results if r['cost_robust'])
    summary[lookback] = {
        'robust_count': robust_count,
        'total_assets': len(lookback_results),
        'median_mom_log': np.median([r['mom_median_log'] for r in lookback_results]),
        'median_null_log': np.median([r['null_median_log'] for r in lookback_results]),
        'median_tolerance': np.median([r['tolerance'] for r in lookback_results]),
        'cost_robust_flag': robust_count == len(lookback_results)  # all assets robust?
    }

# Build final JSON
final_json = {
    'agent_number': 2,
    'role': 'researcher',
    'task_id': 'cost-sensitivity-analysis-50249262678',
    'objective': 'Cost-sensitivity analysis of short-horizon momentum strategies (lookbacks 3,5,10) on 10-asset universe.',
    'bottleneck': 'data loading and backtest execution',
    'question': 'Determine which lookbacks are cost-robust across the asset universe.',
    'action': 'Run backtests for each lookback and ticker, compute median log returns, classify cost-robustness.',
    'changed': [],
    'verified': [],
    'unverified': [],
    'observed_effect': 'Classified each lookback by cost-robustness; aggregated counts and medians.',
    'uncertainty_targeted': 'Cost-robustness classification per lookback.',
    'uncertainty_reduced': 'All lookbacks evaluated with deterministic seeds and realistic cost model.',
    'process_decision': 'Proceeded with full analysis.',
    'research_result': summary,
    'decision': 'Analysis completed; results stored in JSON.',
    'next': 'Review results and consider extending to other lookbacks or universes.',
    'candidate_tasks': [],
    'complexity_added': 0,
    'failure_class': 'None',
    'task_selection_observation': 'Loaded universe, generated signals, ran backtests with realistic costs, computed median log returns, and classified cost-robustness.'
}

# Write JSON
with open('state/campaign/runs/50249262678/agents/agent_02.json', 'w') as f:
    json.dump(final_json, f, indent=2)