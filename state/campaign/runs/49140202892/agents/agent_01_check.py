import json, sys
sys.path.insert(0, ".github/scripts")
import campaign_controller as controller
record = json.load(open("state/campaign/runs/49140202892/agents/agent_01.json"))
contract = json.load(open("state/campaign/runs/49140202892/agents/agent_01_contract.json"))
print("keys_ok", sorted(record.keys()))
for i, t in enumerate(record["candidate_tasks"]):
    controller.validate_task(t)
    print("candidate", i, "valid")
print("decision", record["decision"], record["process_decision"], record["task_selection_observation"], record["failure_class"])
assert record["agent_number"] == 1 and record["global_agent_number"] == 1 and record["campaign_slot"] == 1
assert isinstance(record["changed"], list) and isinstance(record["verified"], list) and isinstance(record["unverified"], list)
assert len([x for x in record["next"].splitlines() if x.strip()]) == 1
print("OK")
