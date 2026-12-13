import json
cost = json.load(open('state/check_artifacts/momentum_cost_sensitivity_results.json'))
sweep = json.load(open('state/check_artifacts/momentum_lookback_sweep_results.json'))
bad = 0
for t, pu in sweep['universe']['per_asset'].items():
    for lb in ('3','5','10'):
        mine = cost['per_asset'][t][lb]['0']
        ref_med = pu['lookback_medians'][lb]
        ref_null = pu['lookback_null_medians'][lb]
        ok = (mine['medians'] == ref_med and mine['null_medians'] == ref_null)
        if not ok:
            bad += 1
            print(f"MISMATCH {t} lb={lb}: mine med={mine['medians']} null={mine['null_medians']} "
                  f"ref med={ref_med} null={ref_null} verdict mine={mine['verdict']}")
print(f"anchor check: {30-bad}/30 (asset,lookback) cells MATCH prior lookback-sweep artifact at 0x")

sweep_rob = {t: pu['robustness_verdict'] for t, pu in sweep['universe']['per_asset'].items()}
print("prior ROBUST assets:", sorted(t for t,v in sweep_rob.items() if v=='ROBUST'))
for t in sorted(sweep_rob):
    z = sum(1 for lb in ('3','5','10') if cost['per_asset'][t][lb]['0']['verdict']=='REGIME_STABLE'
            and all(m>0 for m in cost['per_asset'][t][lb]['0']['medians']))
    print(f"  {t}: zero-cost edges={z}/3 prior={sweep_rob[t]} cost_verdict={cost['per_asset'][t]['cost_verdict']}")
