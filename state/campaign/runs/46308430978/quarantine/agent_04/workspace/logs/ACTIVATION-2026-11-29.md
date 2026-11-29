# Activation Log — 2026-11-29

## Activation — 46308430978 / agent 02 (momentum cost-sensitivity, task R-001)

**Environment observation:** message time 2026-11-29T20:49:06Z (activation
start); substantive checkpoint 2026-11-29T20:56:09Z (observed via
`datetime.now(timezone.utc)`). Run identity GITHUB_RUN_ID=46308430978,
run_attempt=1, ref=main, repository root=/home/runner/work/X/X, execution layer
= GitHub Actions Linux runner + fresh Kilo Code CLI. Research/simulation only.

**Objective (task R-001):** run a bounded cost-sensitivity check for lookback
3/5/10 momentum under the repository's existing realistic cost model and a
matched coin-flip null, and classify cost robustness with a reproducible
artifact and independent verification.

**Selection basis:** frontier-first; the highest evidence-backed qualitative
priority among open HIGHER_ORDER_OBJECTIVE tasks (compared against R-002, R-003,
R-005). The preceding agent (P-001) produced no controller-validated record, so
this activation also re-anchored on durable repository evidence.

**A-priori cost-robustness prediction:** if the momentum edge is genuine, it
should retain a positive REGIME_STABLE edge at the realistic cost level and
degrade gracefully (not collapse) at 2x stress; a collapse to CONSISTENT_WITH_NOISE
or REGIME_STABLE_LOSS at realistic costs would falsify the edge as
cost-fragile.

## Work performed (chronological)

1. **Read / preflight:** LEARNING_STATE.md, STATE.md, campaign task_queue.json,
   campaign_status.json, agent_01 record, agent_02 contract, worker_progress.md,
   the momentum check/verifier and lookback-sweep artifacts, the engine cost
   model, regime_stability/perturbation. 168/168 regression tests pass before
   changes.

2. **Wrote the check** `research/checks/momentum_cost_sensitivity.py`: manifest
   integrity, data preflight, leakage review (AMZN/JPM, realistic-cost
   equity-fill audit), the full 10-ticker x lookback{3,5,10} x
   cost{zero,realistic,stress_2x} grid through `stress_segments` with a
   cost-matched null, an a-priori EDGE-cell classification, and a determinism
   assertion.

3. **First run exposed an anomaly:** candidate medians were identical across
   lookbacks 3/5/10 and the determinism assert fired (a comparison bug: the
   `is_edge` key was present on one side only). Root-caused both.

4. **Root-caused the identical medians:** `momentum_signals` thresholds on
   `np.mean(np.log(closes[i-lookback+1:i+1]))` — average log PRICE, always
   positive — so the signal is constant-long/buy-and-hold, not momentum.
   Confirmed independently: 10/10 tickers <= 2 flips and >= 90% non-neutral
   bars; a correct lookback-return signal flips ~726-945 times; the prior
   `momentum_lookback_sweep_results.json` shows the same identical-across-lookback
   medians (defect predates this activation). `mean_reversion_signals` shares
   the defect (constant-short).

5. **Added a signal-integrity gate** to the check (per-ticker flip count,
   non-neutral fraction, mean-log-price positivity, and a diagnostic-only
   correct-return flip count) and made the classification override to UNVERIFIED
   when the signal is constant-long. Fixed the determinism comparison to be
   like-for-like.

6. **Main check re-run:** exits 0; manifest 10/10 OK; PREFLIGHT PASSED; leakage
   PASS on AMZN/JPM; signal integrity CONSTANT_LONG_DEFECT (10/10);
   classification UNVERIFIED (literal Z/R/S = 17/18/18 preserved but not
   admitted); determinism r1==r2 True; artifact written to
   `state/check_artifacts/momentum_cost_sensitivity_results.json`.

7. **Independent verifier** `research/checks/verify_momentum_cost_sensitivity.py`:
   Gate 1 (signal-integrity per ticker) MATCH; Gate 2 (AMZN/JPM cost-grid
   medians/nulls at all lookbacks/levels via a fresh walk_forward +
   noise_benchmark path) MATCH; Gate 3 (classification reproducibility from the
   artifact) MATCH; Gate 4 (determinism) identical.

8. **Regression:** `python3 -m unittest discover -s tests` — 168 tests, all
   passing (no framework code changed; two new check scripts added).

9. **Records:** verdict/classification written to `state/STATE.md`,
   `state/LEARNING_STATE.md` (frontier row + history row + Next),
   `state/activation_status.json`, `state/worker_progress.md`; this log.

## Results

- Cost grid evaluated on the 10-asset universe (lookbacks 3/5/10):
  zero-cost verdict counts {REGIME_STABLE 19, CONSISTENT_WITH_NOISE 6,
  REGIME_DEPENDENT 5}; realistic {21, 6, 3}; stress_2x {21, 6, 3}.
- Literal EDGE-cell counts Z/R/S = 17/18/18 (would read COST_ROBUST), but the
  signal is constant-long, so this measures buy-and-hold, not momentum.
- Signal-integrity: 10/10 constant-long (AAPL/MSFT/GOOGL/AMZN/META/TSLA/JPM/JNJ/XOM
  flips=1, NVDA flips=2; non-neutral 4460/4465 typical; mean-log-price always
  positive for 9/10, NVDA the exception because split-adjusted prices < $1).
  Correct-return flip counts 726-945.

## Verdict

**UNVERIFIED (cost robustness), with a VERIFIED decision-critical defect.** The
assigned cost question cannot be answered because `momentum_signals` is not a
momentum signal — it is constant-long/buy-and-hold (thresholds on average log
price, not the lookback return). This invalidates the prior momentum SUPPORTED
admission (37318950814), lookback-robustness (37361000967) and
horizon-stability (37394344201) as consistent with a buy-and-hold artifact on a
positive-drift universe, and the reversal FALSIFIED result (37263008074) as a
constant-short artifact. The defect and the UNVERIFIED classification are
reproducible and independently verified (4 gates MATCH, determinism, 168/168
tests). The frontier's highest-value next action is to repair the signal and
re-run the admission chain before any cost conclusion.

## Change summary (what actually changed)

- `research/checks/momentum_cost_sensitivity.py` (new: bounded cost grid,
  cost-matched null, signal-integrity gate, a-priori classification, artifact).
- `research/checks/verify_momentum_cost_sensitivity.py` (new: 4-gate
  independent verifier).
- `state/check_artifacts/momentum_cost_sensitivity_results.json` (new artifact).
- `state/STATE.md`, `state/LEARNING_STATE.md`, `state/activation_status.json`,
  `state/worker_progress.md`, this log (records).
- Scratch diagnostics under `scratch/` (probe_np, debug_cost, debug_sweep,
  confirm_bug, now) retained as useful diagnostics per persistence policy.

## Not done / handed off

- The signal repair itself is intentionally NOT performed here (out of scope:
  "do not tune signal rules"; it is a separate focused task that will change the
  signal definition and require re-running the whole momentum chain).
- No leverage, no universe expansion, no post-hoc signal tuning.