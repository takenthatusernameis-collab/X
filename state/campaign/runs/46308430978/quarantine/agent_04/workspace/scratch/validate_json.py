import json
import sys
from pathlib import Path

root = Path("/home/runner/work/X/X")
sys.path.insert(0, str(root / ".github" / "scripts"))
import validate_campaign_agent as vca
import campaign_controller as cc

agent_dir = root / "state/campaign/runs/46308430978/agents"
contract = json.loads((agent_dir / "agent_02_contract.json").read_text())
record = json.loads((agent_dir / "agent_02.json").read_text())

failures = vca.validate_record(record, 2, contract)
print("validate_record failures:", failures)

# Also confirm the other JSON files parse.
for p in [
    "state/activation_status.json",
    "state/check_artifacts/momentum_cost_sensitivity_results.json",
    "state/worker_progress.md",
]:
    fp = root / p
    if p.endswith(".json"):
        json.loads(fp.read_text())
        print("JSON OK:", p)
    else:
        print("exists:", p)

# Confirm next is a single bounded line.
n = record["next"]
print("next lines:", len([x for x in n.splitlines() if x.strip()]))
print("decision:", record["decision"], "| process:", record["process_decision"],
      "| obs:", record["task_selection_observation"], "| failure:", record["failure_class"])