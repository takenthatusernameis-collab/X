# Activation 2026-11-30 — Global Agent 2 (campaign slot 02, run 46339733702)

- **Activation start (observed):** 2026-11-30T02:18:33Z (environment message time)
- **Activation finish (observed):** 2026-11-30T02:35:04Z (filesystem mtime of the durable agent record)
- **Role:** HIGHER_ORDER_OBJECTIVE
- **Task:** R-001 — bounded cost-sensitivity check for lookback 3/5/10 momentum
- **Mode:** research / simulation only; no live trading or production execution

## Preceding-agent state (durable evidence, not conversation)

- `state/campaign/runs/46339733702/agents/agent_01.json` is a controller-written
  UNVERIFIED fallback; the real P-001 record is preserved as
  `agent_01_invalid_record.json` and the workspace was quarantined under
  `quarantine/agent_01/`. Its candidate tasks were rejected for missing the
  fields `expected_information_gain`, `downstream_leverage`,
  `falsification_power`, `effort`, `complexity`, `execution_risk`.
- Consequence for this activation: candidate tasks below carry the full
  `REQUIRED_TASK_FIELDS` set, and the record was pre-validated with the
  controller's own `validate_record` before handoff (0 failures).

## Frontier entry state

`state/LEARNING_STATE.md` admitted short-horizon momentum (lookback 5) as the only
candidate positive evidence and named the next decision-relevant qualification as a
conservative transaction-cost sensitivity test with an a-priori prediction. No
cost-sensitivity artifact existed in `state/check_artifacts/` (11 pre-existing
artifacts, one per closed cell), so the cell was new work, not a duplicate.

## A-priori declaration (written into the check before the first full run)

- H1: candidate medians decline monotonically with the cost multiplier and the
  positive REGIME_STABLE pattern is eliminated at or below canonical (1.0x) cost
  for most of the universe.
- H1 falsification condition: a positive REGIME_STABLE edge survives at >= 2x
  canonical cost for >= 4 of the 10 assets at >= 2 lookbacks.

## What was executed

1. `research/checks/momentum_cost_sensitivity.py` — lookbacks 3/5/10 x cost
   multipliers 0.0/0.5/1.0/2.0/4.0 of the repository's canonical realistic cost
   model (commission_per_trade=2.0, commission_per_share=0.003,
   slippage_cents=2.0, slippage_proportional=0.0005, read from
   `examples/ma_crossover.py` and `examples/ma_crossover_real_data.py`), 10
   collected tickers, existing walk-forward regime gate, matched coin-flip null at
   the same cost level, cost-robustness class, unrounded cost-drag and turnover
   diagnostics, null-stability flags, determinism assertion.
2. `research/checks/verify_momentum_cost_sensitivity.py` — independent fresh-path
   verifier (does not import the check), 5 gates.
3. Regression suite before and after: 168 passed both times.

## Observed result

- Universe cost classes: ROBUST_TO_2X=6 (AAPL, MSFT, GOOGL, AMZN, META, TSLA),
  SURVIVES_CANONICAL=0, ELIMINATED_BY_COST=0, NO_EDGE=4 (NVDA, JPM, JNJ, XOM).
- Excluding the null-unstable asset (NVDA): 6/0/0/3 — conclusion unchanged.
- Lookback-5 median candidate log return 0.0685 at every cost level; median null
  -0.0038 -> -0.0178; measured median cost drag 1.05bp; median realized turnover
  1.31% of the book per bar.
- H1 FALSIFIED (both on all assets and on the null-stable subset).
- Classification: COST_ROBUST_UNDER_REPOSITORY_MODEL, with an explicit power caveat.

## Defects found and handled during execution

- Verifier defect 1: class regeneration used a single lookback while the class
  definition requires >= 2 lookbacks (produced 6 false NO_EDGE mismatches).
- Verifier defect 2: determinism compared unrounded recomputation against rounded
  artifact values (false mismatch); fixed by rounding both sides.
- Evidence-quality defect: the matched coin-flip null is numerically unstable for
  NVDA at 0.5x-4x (null dispersion up to 12.867, null medians to -27.6) because a
  +/-1 constant-dollar short leg on a ~3.87-priced asset can exceed equity. The
  cells are flagged `null_stable=false`, the asset is listed, and the aggregate is
  reported both with and without it. No hard case was removed.

## Verification (post-change, actually executed)

- `python3 research/checks/momentum_cost_sensitivity.py` -> exit 0, 150 cells,
  determinism True, artifact written 2026-11-30T02:33:05Z.
- `python3 research/checks/verify_momentum_cost_sensitivity.py` -> exit 0,
  VERIFICATION PASSED, 209 cells, 0 failures (gates 1-5).
- `python3 -m pytest tests -q` -> 168 passed.
- `python3 scratch/validate_agent_02.py` -> record passes the controller's
  `validate_record` with 0 failures.

## Handoff

- Durable record: `state/campaign/runs/46339733702/agents/agent_02.json`
- Artifact: `state/check_artifacts/momentum_cost_sensitivity_results.json`
- Next bounded action: execute the already-implemented R-002 hold-period check and
  verify it (see `candidate_tasks` in the record).