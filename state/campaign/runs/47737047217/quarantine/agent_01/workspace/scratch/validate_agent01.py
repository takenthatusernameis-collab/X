import json

p = "state/campaign/runs/47737047217/agents/agent_01.json"
d = json.load(open(p))
req = ["agent_number", "role", "task_id", "objective", "bottleneck", "question",
       "action", "changed", "verified", "unverified", "observed_effect",
       "uncertainty_targeted", "uncertainty_reduced", "process_decision",
       "research_result", "decision", "next", "candidate_tasks",
       "complexity_added", "failure_class", "task_selection_observation"]
missing = [k for k in req if k not in d]
canon_dec = {"NO_SUBSTANTIVE_ACTION", "REJECT", "RETAIN", "UNVERIFIED", "USEFUL_CHANGE", "VERIFIED_NEGATIVE_RESULT"}
canon_pd = {"IMPROVE", "REJECT", "RETAIN", "UNVERIFIED"}
canon_tso = {"IMPROVED", "UNCHANGED", "UNVERIFIED", "WORSENED"}
canon_fc = {"LIVENESS", "NONE", "PERSISTENCE", "RESEARCH_EXECUTION", "SCOPE_VIOLATION", "TOOL_FAILURE", "TRANSIENT_GATEWAY", "UNKNOWN", "VALIDATION_FAILURE"}
print("valid JSON:", p)
print("missing fields:", missing)
print("identity:", d["agent_number"], d["campaign_slot"], d["global_agent_number"])
print("process_decision:", d["process_decision"], "canonical:", d["process_decision"] in canon_pd)
print("decision:", d["decision"], "canonical:", d["decision"] in canon_dec)
print("failure_class:", d["failure_class"], "canonical:", d["failure_class"] in canon_fc)
print("task_selection_observation:", d["task_selection_observation"], "canonical:", d["task_selection_observation"] in canon_tso)
print("arrays ok:", isinstance(d["changed"], list), isinstance(d["verified"], list), isinstance(d["unverified"], list), isinstance(d["candidate_tasks"], list))
print("candidate count:", len(d["candidate_tasks"]))
assert not missing
assert d["decision"] in canon_dec
assert d["process_decision"] in canon_pd
assert d["task_selection_observation"] in canon_tso
assert d["failure_class"] in canon_fc
assert isinstance(d["changed"], list) and isinstance(d["verified"], list) and isinstance(d["unverified"], list)
print("ALL CHECKS PASS")