import json
p = "/home/runner/work/X/X/state/check_artifacts/momentum_cost_sensitivity_results.json"
a = json.load(open(p))
order = a["universe"]["ticker_order"]
print("verdict_counts:", a["universe"]["verdict_counts"])
for t in order:
    pa = a["universe"]["per_asset"][t]
    c5 = a["per_cost"]["conservative"][t]["5"]
    z5 = a["per_cost"]["zero"][t]["5"]
    r5 = a["per_cost"]["realistic"][t]["5"]
    ne = pa["n_edge"]; ng = pa["n_gap_edge"]
    print("{:5s} {:11s} consL5={} null={} {} | E{}/{}/{} G{}/{}/{}".format(
        t, pa["cost_robustness_verdict"], c5["medians"], c5["null_medians"],
        c5["verdict"], ne["zero"], ne["realistic"], ne["conservative"],
        ng["zero"], ng["realistic"], ng["conservative"]))
    print("      zeroL5={} {} realL5={} {}".format(
        z5["medians"], z5["verdict"], r5["medians"], r5["verdict"]))