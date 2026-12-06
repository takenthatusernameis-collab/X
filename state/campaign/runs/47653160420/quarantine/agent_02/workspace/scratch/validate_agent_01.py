import json
import sys

sys.path.insert(0, ".github/scripts")
import campaign_controller as controller  # noqa: E402
import validate_campaign_agent as validator  # noqa: E402

record = json.load(open("state/campaign/runs/47653160420/agents/agent_01.json", encoding="utf-8"))
contract = json.load(open("state/campaign/runs/47653160420/agents/agent_01_contract.json", encoding="utf-8"))

failures = validator.validate_record(record, 1, contract)
print("VALID_RECORD_FAILURES:", failures)
print("DECISION_OK:", record["decision"] in controller.DECISIONS)
print("PROCESS_DECISION_OK:", record["process_decision"] in controller.PROCESS_DECISIONS)
print("OBS_OK:", record["task_selection_observation"] in controller.SELECTION_OBSERVATIONS)
print("FAILURE_CLASS_OK:", record["failure_class"] in controller.FAILURE_CLASSES)
print("NEXT_SINGLE_LINE:", len([x for x in record["next"].splitlines() if x.strip()]) == 1)