"""Full-series count of base weight changes and hold-transform differences."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import research.backtest as bt
from research.checks.momentum_hold_period_sensitivity import (
    hold_effective_signals, LOOKBACK,
)

bars, dates = bt.load_ticker("AMZN")
closes = bars.closes_array()
sig = bt.momentum_signals(closes, lookback=LOOKBACK)
base = [s.weight for s in sig]
n_changes = sum(1 for i in range(1, len(base)) if base[i] != base[i - 1])
print("base changes over full series:", n_changes)

for hold in (1, 2, 3, 5):
    eff = hold_effective_signals(sig, hold)
    we = [s.weight for s in eff]
    ndiff = sum(1 for a, b in zip(we, base) if a != b)
    print(f"hold={hold}: diffs vs base = {ndiff}")

# Also verify the transform is idempotent-free: apply twice should equal once
eff2 = hold_effective_signals(sig, 2)
eff2b = hold_effective_signals(eff2, 2)
print("hold=2 applied twice == once:",
      [s.weight for s in eff2] == [s.weight for s in eff2b])