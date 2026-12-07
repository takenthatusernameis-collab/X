import json
d = json.load(open("state/campaign/runs/47737047217/agents/agent_02.json"))
req = ["agent_number","role","task_id","objective","bottleneck","question","action","changed","verified","unverified","observed_effect","uncertainty_targeted","uncertainty_reduced","process_decision","research_result","decision","next","candidate_tasks","complexity_added","failure_class","task_selection_observation"]
missing = [k for k in req if k not in d]
print("missing:", missing)
print("agent_number:", d["agent_number"], "campaign_slot:", d.get("campaign_slot"), "global:", d.get("global_agent_number"))
print("decision:", d["decision"], "| process_decision:", d["process_decision"], "| failure_class:", d["failure_class"], "| task_selection_observation:", d["task_selection_observation"])
print("changed is list:", isinstance(d["changed"], list), "verified is list:", isinstance(d["verified"], list), "unverified is list:", isinstance(d["unverified"], list))
ct = d["candidate_tasks"]
print("candidate_tasks count:", len(ct))
creq = ["task_id","role","objective","primary_question","scope","out_of_scope","stop_condition","success_criterion","deliverable","verifiability","status"]
for i,t in enumerate(ct):
    miss = [k for k in creq if k not in t]
    print(f"  candidate {i} {t.get('task_id')} missing: {miss}")
print("VALID")