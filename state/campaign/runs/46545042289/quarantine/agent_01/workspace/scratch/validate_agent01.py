import json

path = "state/campaign/runs/46545042289/agents/agent_01.json"
with open(path) as f:
    d = json.load(f)

req = ["agent_number", "role", "task_id", "objective", "bottleneck", "question",
       "action", "changed", "verified", "unverified", "observed_effect",
       "uncertainty_targeted", "uncertainty_reduced", "process_decision",
       "research_result", "decision", "next", "candidate_tasks",
       "complexity_added", "failure_class", "task_selection_observation"]
missing = [k for k in req if k not in d]
print("missing:", missing)
print("decision:", d["decision"], "| process_decision:", d["process_decision"],
      "| task_selection_observation:", d["task_selection_observation"],
      "| failure_class:", d["failure_class"])
print("arrays ok:", all(isinstance(d[k], list) for k in ["changed", "verified", "unverified", "candidate_tasks"]))
print("next is str:", isinstance(d["next"], str))
print("identity:", d["agent_number"], d["campaign_slot"], d["global_agent_number"])

valid_decision = ["NO_SUBSTANTIVE_ACTION", "REJECT", "RETAIN", "UNVERIFIED", "USEFUL_CHANGE", "VERIFIED_NEGATIVE_RESULT"]
valid_pd = ["IMPROVE", "REJECT", "RETAIN", "UNVERIFIED"]
valid_tso = ["IMPROVED", "UNCHANGED", "UNVERIFIED", "WORSENED"]
valid_fc = ["LIVENESS", "NONE", "PERSISTENCE", "RESEARCH_EXECUTION", "SCOPE_VIOLATION", "TOOL_FAILURE", "TRANSIENT_GATEWAY", "UNKNOWN", "VALIDATION_FAILURE"]
print("decision valid:", d["decision"] in valid_decision)
print("process_decision valid:", d["process_decision"] in valid_pd)
print("task_selection_observation valid:", d["task_selection_observation"] in valid_tso)
print("failure_class valid:", d["failure_class"] in valid_fc)
print("candidate task ids:", [t.get("task_id") for t in d["candidate_tasks"]])