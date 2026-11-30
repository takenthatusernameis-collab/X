import importlib.util
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "validate_campaign_agent", root / ".github" / "scripts" / "validate_campaign_agent.py"
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

contract = json.loads(
    (root / "state/campaign/runs/46339733702/agents/agent_02_contract.json").read_text()
)
record = json.loads(
    (root / "state/campaign/runs/46339733702/agents/agent_02.json").read_text()
)
failures = mod.validate_record(record, 2, contract)
print("failures:", failures)
print("status:", "PASS" if not failures else "FAIL")
sys.exit(0 if not failures else 1)