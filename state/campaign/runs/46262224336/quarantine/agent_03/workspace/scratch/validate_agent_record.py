import json
import sys

RECORD = "state/campaign/runs/46262224336/agents/agent_01.json"
CONTRACT = "state/campaign/runs/46262224336/agents/agent_01_contract.json"

DECISIONS = {"USEFUL_CHANGE", "VERIFIED_NEGATIVE_RESULT", "RETAIN", "REJECT", "UNVERIFIED", "NO_SUBSTANTIVE_ACTION"}
PROCESS_DECISIONS = {"IMPROVE", "RETAIN", "REJECT", "UNVERIFIED"}
OBS = {"IMPROVED", "UNCHANGED", "WORSENED", "UNVERIFIED"}
FAILURES = {"NONE", "LIVENESS", "PERSISTENCE", "RESEARCH_EXECUTION", "SCOPE_VIOLATION", "TOOL_FAILURE", "TRANSIENT_GATEWAY", "UNKNOWN", "VALIDATION_FAILURE"}
SEVERITIES = {"HIGH", "MEDIUM", "LOW"}
TASK_STATUSES = {"OPEN", "SELECTED", "RESOLVED", "REJECTED", "DEFERRED"}
REQUIRED_TASK = ["task_id", "role", "status", "primary_question", "bottleneck", "objective", "scope", "out_of_scope", "deliverable", "success_criterion", "stop_condition", "verification_requirement", "evidence_basis", "expected_information_gain", "downstream_leverage", "falsification_power", "verifiability", "effort", "complexity", "execution_risk", "tests_preceding_process"]
REQUIRED = ["agent_number", "global_agent_number", "campaign_slot", "role", "task_id", "objective", "bottleneck", "question", "action", "changed", "verified", "unverified", "observed_effect", "uncertainty_targeted", "uncertainty_reduced", "process_decision", "research_result", "decision", "next", "candidate_tasks", "complexity_added", "failure_class", "task_selection_observation"]


def question_is_single(q):
    q = q.strip()
    if not q or len(q) > 500:
        return False
    if q.count("?") > 1:
        return False
    banned = ("improve everything", "improve the research system", "improve the research process", "improve the repository", "continue research", "find something interesting", "advance the repository")
    return not any(x in q.lower() for x in banned)


def main():
    rec = json.load(open(RECORD))
    con = json.load(open(CONTRACT))
    errs = [f"missing:{f}" for f in REQUIRED if f not in rec]
    if rec.get("agent_number") != 1:
        errs.append("agent_number")
    if rec.get("campaign_slot") != 1:
        errs.append("campaign_slot")
    if rec.get("global_agent_number") != con.get("global_agent_number"):
        errs.append("global_agent_number")
    if rec.get("task_id") != con.get("task_id"):
        errs.append("task_id")
    if rec.get("role") != con.get("role"):
        errs.append("role")
    if rec.get("decision") not in DECISIONS:
        errs.append("decision")
    if rec.get("process_decision") not in PROCESS_DECISIONS:
        errs.append("process_decision")
    if rec.get("task_selection_observation") not in OBS:
        errs.append("task_selection_observation")
    if rec.get("failure_class") not in FAILURES:
        errs.append("failure_class")
    for k in ("changed", "verified", "unverified"):
        if not isinstance(rec.get(k), list):
            errs.append(f"{k}_not_list")
    nxt = rec.get("next")
    if not isinstance(nxt, str) or not nxt.strip():
        errs.append("next_missing")
    elif len([x for x in nxt.splitlines() if x.strip()]) != 1:
        errs.append("next_not_one_line")
    cts = rec.get("candidate_tasks")
    if not isinstance(cts, list):
        errs.append("candidate_tasks_not_list")
    else:
        for i, t in enumerate(cts):
            miss = [k for k in REQUIRED_TASK if k not in t]
            if miss:
                errs.append(f"candidate_{i}_missing:{miss}")
                continue
            if t["status"] not in TASK_STATUSES:
                errs.append(f"candidate_{i}_status")
            if not question_is_single(str(t["primary_question"])):
                errs.append(f"candidate_{i}_question")
            for k in REQUIRED_TASK[4:14]:
                if not isinstance(t[k], str) or not t[k].strip():
                    errs.append(f"candidate_{i}_{k}")
            for k in ("expected_information_gain", "downstream_leverage", "falsification_power", "verifiability", "effort", "complexity", "execution_risk"):
                if t[k] not in SEVERITIES:
                    errs.append(f"candidate_{i}_{k}")
            if not isinstance(t["tests_preceding_process"], bool):
                errs.append(f"candidate_{i}_tests_preceding_process")
    if errs:
        print("FAIL", errs)
        return 1
    print("PASS record schema valid; candidate_tasks:", len(cts), "; next lines: 1")
    return 0


if __name__ == "__main__":
    sys.exit(main())