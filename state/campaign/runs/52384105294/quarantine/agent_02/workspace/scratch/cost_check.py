import sys, numpy as np
sys.path.insert(0, '.')
from research.backtest import BacktestConfig, walk_forward

manifest = {}
for entry in __import__('json').load(open('/home/runner/work/X/X/research/data/manifest.json'))['entries']:
    pass
# fallback: use preflight main output? Instead load tickers via existing artifact? 
print("skip")
