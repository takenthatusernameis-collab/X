import json
a=json.load(open('state/check_artifacts/momentum_cost_sensitivity_results.json'))
for t in ['AAPL','MSFT','GOOGL','AMZN','META','TSLA','JPM']:
    p=a['per_asset'][t]
    print(t, p['cost_verdict'])
    for m in ['0','1','2','5']:
        r=p['5'][m]
        print('  ',m+'x medians',r['medians'],'nulls',r['null_medians'],r['verdict'],
              'cand_disp',r['candidate_dispersion'],'null_disp',r['null_dispersion'])
