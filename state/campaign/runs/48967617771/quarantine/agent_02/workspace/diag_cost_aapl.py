import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path.cwd()))
import research.backtest as bt
from research.backtest.perturbation import noise_benchmark

TRAIN,TEST,WARM,OVERLAP=252,84,60,60
BASE=dict(commission_per_trade=2.0,commission_per_share=0.003,slippage_cents=2.0,slippage_proportional=0.0005)

def cfg(m,warm):
    return bt.BacktestConfig(initial_capital=1e6,warmup_periods=warm,
        commission_per_trade=BASE['commission_per_trade']*m,
        commission_per_share=BASE['commission_per_share']*m,
        slippage_cents=BASE['slippage_cents']*m,
        slippage_proportional=BASE['slippage_proportional']*m)

def fresh_momentum(closes,lookback):
    n=len(closes); out=[bt.Signal(date=i+1,weight=0.0) for i in range(n)]
    for i in range(int(lookback),n):
        ret=float(np.mean(np.log(closes[i-int(lookback)+1:i+1])))
        out[i]=bt.Signal(date=i+1,weight=1.0 if ret>0 else -1.0)
    return out

def vol_blocks(closes,n_blocks,window):
    n=len(closes); bs=n//n_blocks; bv=[]
    for i in range(n):
        bv.append(0.0 if i<window else float(np.std(np.log(closes[i-window:i]),ddof=1))*np.sqrt(252.0))
    act=[v for v in bv if v>0]; sm=float(np.median(act)); labels=[]
    for i in range(n):
        if i<window: labels.append('insufficient')
        else:
            b=i//bs; s,e=b*bs,(b+1)*bs
            bm=float(np.median([v for v in bv[s:e] if v>0])) if e-s>window else 0.0
            labels.append('turbulent' if bm>sm else 'calm')
    return labels

def segs_from(labels,mn=400):
    runs=[]; cur=labels[0]; st=0
    for i in range(1,len(labels)):
        if labels[i]!=cur:
            if i-st>=mn: runs.append((cur,st,i))
            cur=labels[i]; st=i
    if len(labels)-st>=mn: runs.append((cur,st,len(labels)))
    return runs

# 1) AAPL 5x lookback10 segment0 null detail: fold total returns
bars,dates=bt.load_ticker('AAPL'); closes=bars.closes_array()
labels=vol_blocks(closes,4,60); runs=segs_from(labels)
print('AAPL runs:',runs)
for si,(lab,s,e) in enumerate(runs):
    seg=list(bars)[s:e]
    for mult in (0.0,1.0,5.0):
        nb=noise_benchmark(bars=seg,param_grid=[{'lookback':10}],train_window=TRAIN,test_window=TEST,warmup=0,overlap_window=0,cfg=cfg(mult,0),periods_per_year=252)
        fr=np.array(nb.noise_fold_median_log_returns if nb.noise_fold_median_log_returns is not None else [])
        # recompute raw fold total returns for candidate baseline directly via parameter_sweep-like: use noise summary medians
        print(f'  seg{si} {lab} mult={mult} null_baseline_median={nb.baseline_median_log_return:+.3f} tol={nb.effective_tolerance if hasattr(nb,"effective_tolerance") else None}')
    break

# 2) candidate cost drag: AAPL segment0 lookback5 walk_forward at 0/1/2/5x, median + fold count + turnover-ish (trades per fold)
lab,s,e=runs[0]; seg=list(bars)[s:e]; sig_all=fresh_momentum(closes,5); segsig=sig_all[s:e]
for mult in (0.0,1.0,2.0,5.0):
    res=bt.walk_forward(seg,segsig,train_window=TRAIN,test_window=TEST,warmup=WARM,overlap_window=OVERLAP,cfg=cfg(mult,WARM))
    logs=np.array([np.log1p(np.clip(f.metrics['total_return'],-1+1e-12,None)) for f in res.folds])
    print(f'AAPL cand seg0 lb5 mult={mult}: n_folds={len(res.folds)} median_log={np.median(logs):+.4f} mean_total={res.aggregate_metrics.get("mean_log_total_return")}')
print()
# 3) JPM dispersion at 0 vs 5x lookback5: null fold medians (candidate dispersion is from segment medians; null dispersion from null segment medians)
bars2,_=bt.load_ticker('JPM'); c2=bars2.closes_array(); l2=vol_blocks(c2,4,60); r2=segs_from(l2)
print('JPM runs:',r2)
for mult in (0.0,1.0,5.0):
    nulls=[]
    for lab2,s2,e2 in r2:
        seg2=list(bars2)[s2:e2]
        nb=noise_benchmark(bars=seg2,param_grid=[{'lookback':5}],train_window=TRAIN,test_window=TEST,warmup=0,overlap_window=0,cfg=cfg(mult,0),periods_per_year=252)
        nulls.append(round(nb.baseline_median_log_return,3))
    print(f'JPM lb5 null medians mult={mult}: {nulls} null_disp={np.std(nulls):.3f}')
