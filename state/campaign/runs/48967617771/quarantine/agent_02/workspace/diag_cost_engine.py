import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path.cwd()))
import research.backtest as bt

# Test 1: single bar buy then sell equity with proportional slippage
# bar close 100, buy 1.0 weight at bar1, sell (0.0) at bar2 close 100.
bars=[bt.Bar(date=1,open=100,high=100,low=100,close=100,volume=1),
      bt.Bar(date=2,open=100,high=100,low=100,close=100,volume=1),
      bt.Bar(date=3,open=100,high=100,low=100,close=100,volume=1)]
sigs=[bt.Signal(date=1,weight=1.0),bt.Signal(date=2,weight=0.0),bt.Signal(date=3,weight=0.0)]
for p in (0.0,0.0005,0.0025):
    cfg=bt.BacktestConfig(initial_capital=1e6,slippage_proportional=p)
    r=bt.run_bars(bars,sigs,cfg)
    print(f'prop={p}: fills={[(f.date,round(f.shares,1),round(f.price,3)) for f in r.trades]} equity={r.equity_curve}')

# Test 2: flip long->short at same close with prop slippage
sigs2=[bt.Signal(date=1,weight=1.0),bt.Signal(date=2,weight=-1.0),bt.Signal(date=3,weight=-1.0)]
bars2=[bt.Bar(date=1,open=100,high=100,low=100,close=100,volume=1),
       bt.Bar(date=2,open=100,high=100,low=100,close=100,volume=1),
       bt.Bar(date=3,open=200,high=200,low=200,close=200,volume=1)]
for p in (0.0,0.0025):
    cfg=bt.BacktestConfig(initial_capital=1e6,slippage_proportional=p)
    r=bt.run_bars(bars2,sigs2,cfg)
    print(f'flip prop={p}: fills={[(f.date,round(f.shares,1),round(f.price,2)) for f in r.trades]} equity_last={r.equity_curve[-1]:,.0f}')
