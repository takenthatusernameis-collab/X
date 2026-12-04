"""Scratch: validate agent_02.json against the controller's own validator."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / ".github" / "scripts"
sys_path = str(SCRIPTS)
import sys
sys.path.insert(0, sys_path)

spec = importlib.util.spec_from_file_location(
    "validate_campaign_agent", SCRIPTS / "validate_campaign_agent.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

run_id = "47302254937"
agent = 2
agent_dir = ROOT / "state" / "campaign" / "runs" / run_id / "agents"
contract = json.loads((agent_dir / f"agent_{agent:02d}_contract.json").read_text())
record = json.loads((agent_dir / f"agent_{agent:02d}.json").read_text())

record, filled = mod.bind_controller_identity(record, agent, contract)
failures = mod.validate_record(record, agent, contract)
print("identity_filled:", filled)
print("failures:", failures)
print("VALID" if not failures else "INVALID")
# also validate each candidate task explicitly
for i, t in enumerate(record.get("candidate_tasks", [])):
    try:
        mod.controller.validate_task(t)
        print(f"candidate_task_{i} ({t['task_id']}): OK")
    except SystemExit as exc:
        print(f"candidate_task_{i}: INVALID -> {exc}")