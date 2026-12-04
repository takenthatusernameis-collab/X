"""Scratch: print current UTC time in ISO 8601 for activation logging."""
from datetime import datetime, timezone

print(datetime.now(timezone.utc).isoformat())