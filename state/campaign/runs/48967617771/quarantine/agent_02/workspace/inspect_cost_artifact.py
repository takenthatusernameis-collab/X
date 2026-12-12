import json
a=json.load(open('state/check_artifacts/momentum_cost_sensitivity_results.json'))
print('universe classification:', a['universe']['universe_classification'])
print('robust_counts:', a['universe']['robust_counts'])
for t,pa in a['universe']['per_asset'].items():
    print(t)
    for m in ['0.0','1.0','2.0','5.0']:
        vm=pa['verdicts'][m]
        meds=pa['cost_medians'][m]
        print('  ', m+'x', 'verdicts', vm, 'cv', pa['cost_verdicts'][m])
        for lb in ['3','5','10']:
            print('     lb',lb,'cand',meds[lb],'null',pa['cost_null_medians'][m][lb])
# zero-cost cross consistency vs lookback sweep artifact
b=json.load(open('state/check_artifacts/momentum_lookback_sweep_results.json'))
print('\nZero-cost crossconsistency vs momentum_lookback_sweep_results.json:')
ok=True
for t in a['universe']['per_asset']:
    for lb in ['3','5','10']:
        m1=a['universe']['per_asset'][t]['cost_medians']['0.0'][lb]
        m2=b['universe']['per_asset'][t]['lookback_medians'][lb]
        n1=a['universe']['per_asset'][t]['cost_null_medians']['0.0'][lb]
        n2=b['universe']['per_asset'][t]['lookback_null_medians'][lb]
        print(t,lb,'cand',m1,'vs',m2,'null',n1,'vs',n2, 'MATCH' if (m1==m2 and n1==n2) else 'MISMATCH')
        if m1!=m2 or n1!=n2: ok=False
print('ALL MATCH' if ok else 'MISMATCH FOUND')
