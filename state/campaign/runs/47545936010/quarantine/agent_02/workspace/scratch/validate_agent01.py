import json

p = "state/campaign/runs/47545936010/agents/agent_01.json"
d = json.load(open(p))
req = [
    "agent_number", "role", "task_id", "objective", "bottleneck", "question",
    "action", "changed", "verified", "unverified", "observed_effect",
    "uncertainty_targeted", "uncertainty_reduced", "process_decision",
    "research_result", "decision", "next", "candidate_tasks",
    "complexity_added", "failure_class", "task_selection_observation",
    "campaign_slot", "global_agent_number",
]
missing = [k for k in req if k not in d]
print("missing:", missing)
print("decision:", d["decision"], "| process_decision:", d["process_decision"],
      "| task_selection_observation:", d["task_selection_observation"],
      "| failure_class:", d["failure_class"])
print("changed list:", isinstance(d["changed"], list),
      "verified list:", isinstance(d["verified"], list),
      "unverified list:", isinstance(d["unverified"], list),
      "candidate_tasks list:", isinstance(d["candidate_tasks"], list))
print("identity:", d["agent_number"], d["campaign_slot"], d["global_agent_number"])
print("OK" if not missing else "INCOMPLETE")