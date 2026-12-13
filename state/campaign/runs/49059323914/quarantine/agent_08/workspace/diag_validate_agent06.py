"""Validate agent_06.json against the required schema enums/fields."""
import json
import sys
from pathlib import Path

p = Path(__file__).resolve().parent / (
    "state/campaign/runs/49059323914/agents/agent_06.json")
with open(p) as f:
    rec = json.load(f)

required = [
    "agent_number", "role", "task_id", "objective", "bottleneck", "question",
    "action", "changed", "verified", "unverified", "observed_effect",
    "uncertainty_targeted", "uncertainty_reduced", "process_decision",
    "research_result", "decision", "next", "candidate_tasks",
    "complexity_added", "failure_class", "task_selection_observation",
    "campaign_slot", "global_agent_number",
]
missing = [k for k in required if k not in rec]
extra_ok = True
for k in ("changed", "verified", "unverified"):
    if not isinstance(rec[k], list):
        print("FAIL: {} is not a list".format(k))
        extra_ok = False
decisions = ["NO_SUBSTANTIVE_ACTION", "REJECT", "RETAIN", "UNVERIFIED",
             "USEFUL_CHANGE", "VERIFIED_NEGATIVE_RESULT"]
procs = ["IMPROVE", "REJECT", "RETAIN", "UNVERIFIED"]
obs = ["IMPROVED", "UNCHANGED", "UNVERIFIED", "WORSENED"]
fails = ["LIVENESS", "NONE", "PERSISTENCE", "RESEARCH_EXECUTION",
         "SCOPE_VIOLATION", "TOOL_FAILURE", "TRANSIENT_GATEWAY", "UNKNOWN",
         "VALIDATION_FAILURE"]
checks = [
    ("decision in enum", rec.get("decision") in decisions),
    ("process_decision in enum", rec.get("process_decision") in procs),
    ("task_selection_observation in enum",
     rec.get("task_selection_observation") in obs),
    ("failure_class in enum", rec.get("failure_class") in fails),
    ("agent_number == 6", rec.get("agent_number") == 6),
    ("campaign_slot == 6", rec.get("campaign_slot") == 6),
    ("global_agent_number == 6", rec.get("global_agent_number") == 6),
    ("changed/verified/unverified are lists", extra_ok),
    ("candidate_tasks is list", isinstance(rec.get("candidate_tasks"), list)),
]
for name, ok in checks:
    print("{}: {}".format(name, "OK" if ok else "FAIL"))
print("missing fields:", missing if missing else "none")
all_ok = not missing and all(ok for _, ok in checks)
print("AGENT_06 RECORD VALID" if all_ok else "AGENT_06 RECORD INVALID")
sys.exit(0 if all_ok else 1)
