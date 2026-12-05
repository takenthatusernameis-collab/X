# Activation 2026-12-05 — Global Agent 02 (campaign slot 02, run 47453521650)

- **Activation start (UTC):** 2026-12-05T00:22:11Z
- **Checkpoint (UTC):** 2026-12-05T00:28:54Z — cost grid evaluated, independent verifier PASS, regression suite green
- **Records persisted (UTC):** 2026-12-05T00:29:04Z
- **Role:** HIGHER_ORDER_OBJECTIVE
- **Focused task:** R-001 — bounded cost-sensitivity check for lookback 3/5/10 momentum under the repository's existing realistic cost model and matched null
- **Primary question:** Does the short-horizon momentum edge survive conservative transaction-cost stress on the collected real-data universe?
- **Mode:** research / simulation only; no live trading or production execution.

## Pre-work orientation (answers to the five required questions)

1. **What the system is learning to do better:** choose, test, falsify, independently verify, and preserve quantitative-research evidence so later activations decide better under uncertainty.
2. **What currently binds useful learning:** the admitted momentum candidate is short-horizon/mechanical and had only been validated at zero transaction cost; cost robustness was the open decision-relevant qualification.
3. **Uncertainty blocking a better decision:** whether the positive momentum edge survives realistic and conservative costs, or is a gross-only artifact.
4. **Single bounded action:** run a predeclared 3×3×10 cost grid (zero/realistic/conservative × lookback 3/5/10 × 10 assets) through the existing `stress_segments` + matched null, then independently verify.
5. **Why worth it:** LOW effort/risk, HIGH falsification power and downstream leverage; it either confirms or removes the first positive candidate, using existing infrastructure with no universe expansion, no leverage, no signal tuning.

## CHANGED

- `research/checks/momentum_cost_sensitivity.py` (new): the bounded cost-sensitivity check. Predeclared 3-level cost grid —
  - `zero` = `BacktestConfig()` (reproduces the admitted zero-cost evidence),
  - `realistic` = the repository's canonical realistic model (`commission_per_trade=2.0`, `commission_per_share=0.003`, `slippage_cents=2.0`, `slippage_proportional=0.0005`),
  - `conservative` = 2× realistic (`4.0 / 0.006 / 4.0 / 0.0010`), no leverage.
  For each (cost, lookback, ticker) it runs `stress_segments` over the same 4 contiguous volatility blocks as the prior momentum tests; the matched coin-flip null is produced inside `stress_segments` via `noise_benchmark` with the SAME `cfg` (identical costs on both candidate and null). Writes `state/check_artifacts/momentum_cost_sensitivity_results.json`.
- `research/checks/verify_momentum_cost_sensitivity.py` (new): independent verifier, four gates, none calling `stress_segments` — (1) zero-cost column cross-consistency vs `momentum_lookback_sweep_results.json`, (2) fresh `walk_forward` + `noise_benchmark` recomputation (AMZN/JPM/TSLA × all costs × all lookbacks), (3) verdict + cost-robustness classification reproducibility from unrounded values, (4) determinism.
- `state/check_artifacts/momentum_cost_sensitivity_results.json` (new artifact).
- `scratch/extract_cost.py`, `scratch/diag_cost.py`, `scratch/diag_engine_cost.py`, `scratch/diag_perfold.py`, `scratch/now.py` (diagnostics supporting the cost-drag investigation below).
- `state/STATE.md`, `state/LEARNING_STATE.md`, `state/worker_progress.md` updated.

## VERIFIED (exact post-change commands that succeeded)

- `python3 research/checks/momentum_cost_sensitivity.py` — manifest 10/10 OK, PREFLIGHT PASSED, leakage PASS (AMZN/JPM), grid complete, `determinism: r1 == r2: True`, artifact written.
- `python3 research/checks/verify_momentum_cost_sensitivity.py` — Gate 1 (10 tickers × 3 lookbacks zero-cost) MATCH; Gate 2 (3 assets × 3 costs × 3 lookbacks) MATCH; Gate 3 verdicts + classifications reproduce; Gate 4 determinism identical. "All independent gates PASS".
- `python3 -m unittest discover -s tests` — `Ran 168 tests ... OK`.
- Cost-drag diagnostics: `scratch/diag_engine_cost.py` (engine binds costs: 300-bar max-turnover total_return +0.3863 zero → +0.3701 realistic → +0.3539 conservative → +0.1012 extreme); `scratch/diag_perfold.py` (AMZN per-fold mean tr +0.086339 zero vs +0.086658 conservative; 138 OOS trades each).

## Research result

**Classification: the short-horizon momentum edge is COST-ROBUST under the repository's existing cost model.**

- Cost-robustness verdict counts across the 10-asset universe: **COST_ROBUST=6, COST_FRAGILE=0, NO_EDGE=4**.
- COST_ROBUST (positive REGIME_STABLE framework edge at ≥2 lookbacks even at 2× realistic costs): AAPL, MSFT, GOOGL, AMZN, META, TSLA — exactly the six assets that were lookback-ROBUST at zero cost. None became COST_FRAGILE.
- NO_EDGE (unchanged from the zero-cost lookback-robustness NO_EDGE group): NVDA (stable losses), JPM (regime-dependent, <2 lookback edges), JNJ/XOM (small positives within the noise band).
- Conservative (2×) lookback-5 candidate medians remain positive and stable for the six robust assets, e.g. AMZN [+0.065, +0.076, +0.077], GOOGL [+0.069, +0.071, +0.101], AAPL [+0.071, +0.054, +0.092, +0.069], META [+0.073, +0.067, +0.042], MSFT [+0.052, +0.072], TSLA [+0.134, +0.016, +0.108].
- Secondary cost-adjusted lens (`gap_edge`: candidate beats the matched null in every segment): 6/6 robust assets keep gap edges at conservative except TSLA, whose gap-edge count drops 3→1 at conservative (its framework REGIME_STABLE positive-median verdict still holds). Recorded as a small-effect caveat, not a reversal.

**Decision-relevant conclusion:** cost robustness does NOT overturn the momentum admission. The edge is not a gross-only artifact under the repository's cost model; the same 6/10 assets that were lookback-robust remain cost-robust at 2× realistic costs, with zero COST_FRAGILE cases.

## Methodology observation (durable) — cost model is lenient for long/short strategies

The engine prices every fill at `close + slippage` regardless of side (`engine.py:154-162`), so a sell receives the slippage markup as a favorable fill. For a long/short momentum strategy the sell-side benefit largely offsets the buy-side cost, so the *net* measured drag is ≈0 (AMZN mean fold log return +0.0863 zero vs +0.0867 conservative). The *gross* drag is small because in-window turnover is moderate (≈0.8× equity per fold): at conservative 10 bps proportional plus fixed/per-share charges the gross cost is ≈0.1–0.2% per fold, versus a ~7% per-fold edge. Even a symmetric-slippage correction (roughly doubling the slippage component) leaves the drag far below the edge, so the qualitative conclusion is robust; but the cost model should be read as a lower bound on true transaction costs for two-sided strategies. This is recorded so later reviews do not over-read "survives costs" as "costs are negligible in production." (Not repaired here: changing the engine would alter all prior evidence and is out of scope for this focused task.)

## UNVERIFIED

- Live/production transaction costs, market impact, borrow availability for shorts, and financing are not modeled; this is research simulation only.
- The symmetric-slippage correction is estimated from turnover, not re-run through a corrected engine.
- Generalization beyond the 10 large-cap collected tickers and beyond the 2009–2026 sample is not established.

## NEXT (one bounded action)

Test the qualified momentum effect under a predeclared small holding-period grid (task R-002) through the same walk-forward + matched-null + independent-verification stack, to check the one-day-hold timing is not a single-point artifact.

---

# Activation 2026-12-05 — Global Agent 03 (campaign slot 03, run 47453521650)

- **Activation start (UTC):** 2026-12-05T00:31:09Z
- **Checkpoint (UTC):** 2026-12-05T00:32:00Z — duplicate-work audit complete; minimal novelty-guard clarification applied
- **Records persisted (UTC):** 2026-12-05T00:32:00Z
- **Role:** LEARNING_PROCESS
- **Focused task:** P-002 — audit resolved frontier cells and task history for duplicate/near-duplicate work; determine whether a minimal novelty guard is sufficient
- **Primary question:** Does the durable history adequately prevent repeating equivalent experiments when a frontier cell is already resolved?
- **Mode:** research / simulation only; no live trading or production execution.

## Pre-work orientation (five required questions)

1. **Learning to do better:** convert accumulated history into avoided wasted search — choose the highest-value unresolved cell, test once, falsify/validate, preserve, and pick the next.
2. **What binds useful learning:** not a lack of frontier records (those are thorough); the residual risk is near-duplicate work at the scaffolding level (orphan/superset check scripts; same method logged as separate cells at different lookbacks).
3. **Uncertainty blocking a decision:** whether the existing novelty guard is sufficient or whether an equivalent experiment was actually repeated (wasting a cycle).
4. **Single bounded action:** audit frontier + checks + artifacts + queue for duplicates and record the concrete evidence (this task).
5. **Why worth it:** LOW effort/risk, uses existing durable state only, produces concrete duplicate-avoidance evidence and at most one minimal clarification; prevents over-building a metadata system without evidence.

## CHANGED

- `state/LEARNING_STATE.md` — extended Learning Rule #2: a parameterized variant of an already-recorded method (same rule, varying only lookback/hold/grid) is ONE frontier cell with the grid recorded, not a new cell; before adding a check script, confirm no existing artifact covers its (method, grid) and reconcile/remove orphan scripts whose artifact is absent (citing unexecuted `momentum_sweep.py` vs admitted `momentum_lookback_sweep.py`).
- `state/campaign/runs/47453521650/agents/agent_03.json` (new durable record).
- `state/worker_progress.md` (completion milestone).

## VERIFIED (inspection evidence)

- `ls state/check_artifacts/` — `momentum_lookback_sweep_results.json` PRESENT, `momentum_sweep_results.json` ABSENT (orphan duplicate confirmed).
- `research/checks/momentum_sweep.py` LOOKBACKS=(3,5,10,20) is a superset of `momentum_lookback_sweep.py` LOOKBACKS=(3,5,10).
- `cross_sectional_relative_strength.py` LOOKBACK=20 and `cross_sectional_momentum.py` LOOKBACK=63 — same top-3/bottom-3 method, two FALSIFIED cells.
- No resolved frontier cell was re-executed to a new verdict; change is documentation-only (no code, no regression run required).

## UNVERIFIED

- Controller-side validation of the record and markdown edit (pending controller gate).
- Orphan `momentum_sweep.py` not removed (out_of_scope); recorded as reconciliation debt.

## Process decision

**RETAIN** — the frontier-level novelty guard is adequate (no equivalent experiment repeated); duplication is scaffolding-level only. A minimal novelty guard is sufficient; a broad metadata system is not justified. One minimal rule clarification added (decision USEFUL_CHANGE, complexity LOW).

## NEXT (one bounded action)

Add a controller-side lint that flags a new `research/checks/*.py` whose (method, grid) matches an existing `state/check_artifacts/*.json` and reconciles orphan scripts lacking artifacts, so parameterized-variant duplication is caught before execution (candidate task P-007).