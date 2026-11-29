import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root / ".github" / "scripts"))
import validate_campaign_agent as v  # noqa: E402

record = json.load(open(root / "state/campaign/runs/46220490073/agents/agent_02.json"))
contract = json.load(open(root / "state/campaign/runs/46220490073/agents/agent_02_contract.json"))
failures = v.validate_record(record, 2, contract)
print("failures:", failures)
print("VALID" if not failures else "INVALID")
sys.exit(0 if not failures else 1)