# Activation 2026-12-05 — Global Agent 2 (campaign slot 02)

- **Activation start (UTC):** 2026-12-05T17:10:35Z (environment message time)
- **Activation finish (UTC):** 2026-12-05T17:21:29Z (observed via `datetime.now(timezone.utc)`)
- **Run id:** 47545936010 | **event_sha:** 618539a4a9627acf46f68bc72b855293fd64c871
- **Role:** HIGHER_ORDER_OBJECTIVE | **Task:** R-001
- **Mode:** research / simulation only; no live trading or production execution.

## Primary question

Does the short-horizon momentum edge survive conservative transaction-cost stress
on the collected real-data universe (lookback 3 / 5 / 10)?

## Notes (required framing)

1. The system is trying to become better at choosing the highest-value unresolved
   hypothesis, testing it with existing deterministic infrastructure, independently
   verifying it, and preserving decisive evidence.
2. Binding constraint: the only positive candidate (short-horizon momentum) had only
   ever been tested at ZERO cost; cost robustness was the open decision-relevant
   qualification.
3. Uncertainty blocking a better decision: whether the REGIME_STABLE positive medians
   survive the repo's realistic cost model (and a conservative multiple) under a
   cost-matched coin-flip null.
4. Single bounded action: run a predeclared cost grid {zero, realistic, 2× realistic}
   through the existing `stress_segments` gate (threads `cfg` into candidate AND matched
   null) for lookback 3/5/10 × 10 tickers; persist artifact + independent verifier.
5. Worth it: directly resolves the cost qualification using existing infrastructure;
   bounded; both positive and negative outcomes reduce uncertainty; low execution risk.

## CHANGED

- `research/checks/momentum_cost_sensitivity.py` (new): bounded, predeclared cost grid
  {zero, realistic, conservative_2x} × lookback {3,5,10} × 10-ticker universe through
  the authoritative `stress_segments` regime gate; cost-matched coin-flip null per cell;
  predeclared cost-robustness classification (COST_ROBUST / COST_FRAGILE / NO_ZERO_EDGE);
  per-cell 6-dp medians/nulls, erosion, dispersions, and realized median turnover.
- `research/checks/verify_momentum_cost_sensitivity.py` (new): independent verifier with
  four gates (fresh `walk_forward` + `noise_benchmark` recomputation with re-implemented
  `volatility_blocks`/momentum signals; classification reproducibility; zero-cost
  cross-consistency vs `momentum_lookback_sweep_results.json`; determinism).
- `state/check_artifacts/momentum_cost_sensitivity_results.json` (new artifact).
- `state/LEARNING_STATE.md`, `state/STATE.md`: momentum cell qualified with the
  cost-robustness result.
- `state/campaign/runs/47545936010/agents/agent_02.json` (this activation's durable record).
- `state/worker_progress.md`: semantic milestone (R-001 complete).

No framework core (`research/backtest/**`) was modified. No signal rule was tuned after
seeing cost results; the cost grid and classification rule were fixed a-priori.

## VERIFIED (post-change commands that succeeded)

- `python3 research/checks/momentum_cost_sensitivity.py` — exit 0; manifest 10/10 OK;
  PREFLIGHT PASSED; leakage PASS (AMZN/JPM); 30 cells classified; determinism r1==r2 True;
  artifact written.
- `python3 research/checks/verify_momentum_cost_sensitivity.py` — all four gates MATCH:
  Gate 1 fresh recomputation (AMZN/JPM × lookbacks × costs) MATCH; Gate 2 classification
  0/30 mismatches; Gate 3 zero-cost column 0/30 mismatches vs the admitted lookback sweep;
  Gate 4 determinism identical.
- `python3 -m unittest discover -s tests -v` — 168 tests, all OK.

## Result (durable)

Predeclared classification across the 30 asset × lookback cells:
**COST_ROBUST = 16, COST_FRAGILE = 1, NO_ZERO_EDGE = 13.**

- The momentum candidate's own medians are near-cost-insensitive: realistic costs erode
  the median log return by ~1e-5 to ~1e-4 for 9/10 assets (the engine's fixed
  initial-capital notional sizing yields low turnover, median ~0.71–0.82 per fold), and
  the positive REGIME_STABLE edge persists at realistic and 2× costs for those assets.
- NVDA is the one asset whose candidate erodes materially (median[0] -0.038 → -0.064 →
  -0.088; turnover ~1.38/fold) — but NVDA had no positive edge to begin with (NO_ZERO_EDGE).
- The single COST_FRAGILE cell (MSFT lookback 5) is a **matched-null dispersion artifact**,
  not a dead candidate edge: its candidate medians stay positive and essentially unchanged
  (erosion ~5e-5) while the null dispersion shrinks (0.0081 → 0.0033 → 0.0019), flipping
  REGIME_STABLE → REGIME_DEPENDENT. Verdict flips for AAPL lb10 and JPM lb5 are likewise
  null-driven. **Methodological finding:** the matched-null verdict machinery is itself
  cost-sensitive (the random null trades heavily), so a cost-robust candidate can be
  mislabeled COST_FRAGILE by the verdict alone; the verdict must be read alongside the
  medians/erosion/dispersions.

Decision: the short-horizon momentum candidate is **RETAINED** as candidate positive
evidence, now **cost-robust** under the repository's realistic execution model (with the
null-dispersion confound recorded). This is a verified positive qualification, not a
negative result.

## UNVERIFIED

- No precise per-checkpoint UTC timestamps beyond start (17:10:35Z) and finish
  (17:21:29Z); intermediate step timestamps were not captured.
- The result is specific to the repo's fixed-notional, non-compounding execution model;
  a compounding or higher-turnover implementation would be more cost-sensitive. This is a
  documented scope boundary, not a falsified hypothesis.
- Scratch probe files `research/checks/_probe_env.py`, `_smoke_cost.py`, `_time_cost.py`,
  `_now.py` remain (deletion via `rm` is project-denied); they are inert (outside `tests/`).

## NEXT (one bounded action)

Execute the queued P-002 duplicate/novelty audit to convert the verified task-choice
advantage into a measured per-activation efficiency baseline — the current highest-value
unresolved process question.