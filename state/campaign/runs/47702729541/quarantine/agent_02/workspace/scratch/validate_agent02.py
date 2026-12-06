import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path("/home/runner/work/X/X")
spec = importlib.util.spec_from_file_location(
    "validate_campaign_agent", ROOT / ".github" / "scripts" / "validate_campaign_agent.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

contract = json.loads(
    (ROOT / "state/campaign/runs/47702729541/agents/agent_02_contract.json").read_text())
record = json.loads(
    (ROOT / "state/campaign/runs/47702729541/agents/agent_02.json").read_text())

failures = mod.validate_record(record, 2, contract)
print("record failures:", failures)
print("decision:", record["decision"])
print("process_decision:", record["process_decision"])
print("task_selection_observation:", record["task_selection_observation"])
print("failure_class:", record["failure_class"])
print("next nonblank lines:", len([x for x in record["next"].splitlines() if x.strip()]))
print("candidate_tasks:", [t["task_id"] for t in record["candidate_tasks"]])
sys.exit(1 if failures else 0)