"""Scratch: validate agent_02.json against the controller's record schema.

Replicates validate_campaign_agent.validate_record + candidate validate_task
without the post-session git/quarantine side effects, so the durable record can
be checked before handoff.
"""
import json
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / ".github" / "scripts"))
import validate_campaign_agent as V  # noqa: E402
import campaign_controller as C  # noqa: E402

run_id = "47391500523"
agent = 2
agent_dir = ROOT / "state" / "campaign" / "runs" / run_id / "agents"
contract = json.loads((agent_dir / f"agent_{agent:02d}_contract.json").read_text())
record = json.loads((agent_dir / f"agent_{agent:02d}.json").read_text())

record, filled = V.bind_controller_identity(record, agent, contract)
failures = V.validate_record(record, agent, contract)

# also validate each candidate task directly
for i, t in enumerate(record.get("candidate_tasks", [])):
    try:
        C.validate_task(t)
    except SystemExit as exc:
        failures.append(f"candidate_task_{i}_invalid:{exc}")

# single-line next check already in validate_record; print a summary
print("identity_filled:", filled)
print("decision:", record["decision"], "| process_decision:", record["process_decision"],
      "| task_selection_observation:", record["task_selection_observation"],
      "| failure_class:", record["failure_class"])
print("next_lines:", len([x for x in record["next"].splitlines() if x.strip()]))
print("candidate_tasks:", len(record["candidate_tasks"]))
if failures:
    print("FAILURES:", failures)
    sys.exit(1)
print("RECORD VALID: no schema failures")