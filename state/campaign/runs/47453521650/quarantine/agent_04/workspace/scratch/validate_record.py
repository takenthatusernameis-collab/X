import json
p = "/home/runner/work/X/X/state/campaign/runs/47453521650/agents/agent_02.json"
r = json.load(open(p))
req = ["agent_number", "role", "task_id", "objective", "bottleneck", "question",
       "action", "changed", "verified", "unverified", "observed_effect",
       "uncertainty_targeted", "uncertainty_reduced", "process_decision",
       "research_result", "decision", "next", "candidate_tasks",
       "complexity_added", "failure_class", "task_selection_observation"]
missing = [k for k in req if k not in r]
print("missing required:", missing)
print("identity:", r["agent_number"], r["campaign_slot"], r["global_agent_number"])
print("decision:", r["decision"], "in set:", r["decision"] in
      ['NO_SUBSTANTIVE_ACTION','REJECT','RETAIN','UNVERIFIED','USEFUL_CHANGE','VERIFIED_NEGATIVE_RESULT'])
print("process_decision:", r["process_decision"], "in set:", r["process_decision"] in
      ['IMPROVE','REJECT','RETAIN','UNVERIFIED'])
print("task_selection_observation:", r["task_selection_observation"], "in set:",
      r["task_selection_observation"] in ['IMPROVED','UNCHANGED','UNVERIFIED','WORSENED'])
print("failure_class:", r["failure_class"], "in set:", r["failure_class"] in
      ['LIVENESS','NONE','PERSISTENCE','RESEARCH_EXECUTION','SCOPE_VIOLATION','TOOL_FAILURE','TRANSIENT_GATEWAY','UNKNOWN','VALIDATION_FAILURE'])
print("arrays ok:", all(isinstance(r[k], list) for k in ["changed","verified","unverified","candidate_tasks"]))
ct_fields = ["task_id","role","objective","bottleneck","primary_question","scope",
             "out_of_scope","deliverable","evidence_basis","expected_information_gain",
             "downstream_leverage","falsification_power","verifiability","effort",
             "execution_risk","complexity","status","stop_condition","success_criterion",
             "tests_preceding_process","verification_requirement"]
for i, ct in enumerate(r["candidate_tasks"]):
    miss = [f for f in ct_fields if f not in ct]
    print("candidate_task", i, ct.get("task_id"), "missing:", miss)
print("next is single string:", isinstance(r["next"], str))
print("VALID JSON + schema check complete")