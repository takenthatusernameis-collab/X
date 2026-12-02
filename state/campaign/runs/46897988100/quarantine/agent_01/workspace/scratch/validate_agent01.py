import json

p = "state/campaign/runs/46897988100/agents/agent_01.json"
d = json.load(open(p))

req = [
    "agent_number", "campaign_slot", "global_agent_number", "role", "task_id",
    "objective", "bottleneck", "question", "action", "changed", "verified",
    "unverified", "observed_effect", "uncertainty_targeted",
    "uncertainty_reduced", "process_decision", "research_result", "decision",
    "next", "candidate_tasks", "complexity_added", "failure_class",
    "task_selection_observation",
]
missing = [k for k in req if k not in d]
assert not missing, "missing keys: %s" % missing

assert d["agent_number"] == 1
assert d["campaign_slot"] == 1
assert d["global_agent_number"] == 1
assert d["decision"] in ["NO_SUBSTANTIVE_ACTION", "REJECT", "RETAIN", "UNVERIFIED", "USEFUL_CHANGE", "VERIFIED_NEGATIVE_RESULT"]
assert d["process_decision"] in ["IMPROVE", "REJECT", "RETAIN", "UNVERIFIED"]
assert d["task_selection_observation"] in ["IMPROVED", "UNCHANGED", "UNVERIFIED", "WORSENED"]
assert d["failure_class"] in ["LIVENESS", "NONE", "PERSISTENCE", "RESEARCH_EXECUTION", "SCOPE_VIOLATION", "TOOL_FAILURE", "TRANSIENT_GATEWAY", "UNKNOWN", "VALIDATION_FAILURE"]
for k in ["changed", "verified", "unverified", "candidate_tasks"]:
    assert isinstance(d[k], list), "%s must be array" % k
assert isinstance(d["next"], str) and d["next"].strip(), "next must be one bounded string"

print("VALID agent_01.json")
print("decision=%s process_decision=%s task_selection_observation=%s failure_class=%s" % (
    d["decision"], d["process_decision"], d["task_selection_observation"], d["failure_class"]))
print("changed=%d verified=%d unverified=%d candidate_tasks=%d" % (
    len(d["changed"]), len(d["verified"]), len(d["unverified"]), len(d["candidate_tasks"])))
print("next:", d["next"])