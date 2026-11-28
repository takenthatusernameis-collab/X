import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path.cwd()
SCRIPTS = ROOT / ".github" / "scripts"
sys.path.insert(0, str(SCRIPTS))

spec = importlib.util.spec_from_file_location(
    "validate_campaign_agent", SCRIPTS / "validate_campaign_agent.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

agent_dir = ROOT / "state" / "campaign" / "runs" / "46170483154" / "agents"
contract = json.loads((agent_dir / "agent_02_contract.json").read_text())
record = json.loads((agent_dir / "agent_02.json").read_text())

failures = mod.validate_record(record, 2, contract)
print("validate_record failures:", failures)
print("decision:", record["decision"], "| process_decision:", record["process_decision"],
      "| task_selection_observation:", record["task_selection_observation"],
      "| failure_class:", record["failure_class"])
print("next line count:", len([x for x in record["next"].splitlines() if x.strip()]))
sys.exit(0 if not failures else 1)