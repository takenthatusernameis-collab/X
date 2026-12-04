"""Scratch: print sha256 of the cost-sensitivity artifact for determinism checks."""
import hashlib
import sys
from pathlib import Path

p = Path.cwd() / "state" / "check_artifacts" / "momentum_cost_sensitivity_results.json"
h = hashlib.sha256(p.read_bytes()).hexdigest()
print(h)
sys.exit(0)