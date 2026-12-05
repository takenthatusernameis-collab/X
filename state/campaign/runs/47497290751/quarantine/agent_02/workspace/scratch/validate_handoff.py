import json
p = "state/campaign/runs/47497290751/agents/agent_02.json"
d = json.load(open(p))
req = ["agent_number","role","task_id","objective","bottleneck","question","action","changed","verified","unverified","observed_effect","uncertainty_targeted","uncertainty_reduced","process_decision","research_result","decision","next","candidate_tasks","complexity_added","failure_class","task_selection_observation"]
missing = [k for k in req if k not in d]
print("missing:", missing)
print("agent_number:", d["agent_number"], "campaign_slot:", d.get("campaign_slot"), "global:", d.get("global_agent_number"))
print("decision:", d["decision"], "| process_decision:", d["process_decision"], "| task_selection_observation:", d["task_selection_observation"], "| failure_class:", d["failure_class"])
print("changed is list:", isinstance(d["changed"], list), "| verified is list:", isinstance(d["verified"], list), "| unverified is list:", isinstance(d["unverified"], list))
print("next:", d["next"][:120])
print("candidate_tasks count:", len(d["candidate_tasks"]))