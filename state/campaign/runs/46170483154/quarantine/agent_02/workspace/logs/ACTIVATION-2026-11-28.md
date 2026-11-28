# Activation 2026-11-28 — Momentum transaction-cost sensitivity (campaign run 46170483154, global agent 02)

## Role / task

- Role: HIGHER_ORDER_OBJECTIVE; task_id R-001; campaign_slot 2; global_agent_number 2.
- Primary question: Does the short-horizon momentum edge survive conservative
  transaction-cost stress on the collected real-data universe?
- Deliverable: a reproducible artifact and independent verification result
  classifying cost robustness.

## Observed activation (UTC)

- Session start (observed, environment message): **2026-11-28T17:29:39Z**.
- Controller "before" capture: 2026-11-28T17:29:33Z (`agent_02_before.json`).
- Final checkpoint / finish (observed via `scratch/now_utc.py`):
  **2026-11-28T17:41:17Z**.
- Total wall time ≈ 12 min (research + verification + durable logging).

## CHANGED

- `research/checks/momentum_cost_sensitivity.py` (new): predeclared cost grid
  {zero, realistic, conservative=2×} × lookback {3,5,10} on the 10-asset
  universe through `stress_segments` with a matched coin-flip null (same `cfg`
  to candidate and null). Realistic = repo canonical model
  (commission_per_trade=2.0, commission_per_share=0.003, slippage_cents=2.0,
  slippage_proportional=0.0005).
- `research/checks/verify_momentum_cost_sensitivity.py` (new): independent
  verifier (fresh `walk_forward` + `noise_benchmark` with cost cfg; zero-cost
  cross-consistency vs `momentum_lookback_sweep_results.json`; independent
  classification; determinism).
- `research/checks/diag_cost_turnover.py` (new): turnover/cost diagnostic.
- `scratch/now_utc.py` (new): UTC timestamp helper.
- `state/check_artifacts/momentum_cost_sensitivity_results.json` (new artifact).
- `state/LEARNING_STATE.md`, `state/STATE.md`, `state/worker_progress.md`
  (updated with the result and next action).
- `state/campaign/runs/46170483154/agents/agent_02.json` (this activation's
  durable record).

## VERIFIED (exact commands that succeeded after the final change)

- `python3 -m unittest discover -s tests -v` → **168 tests OK** (run before and
  after the additions; no framework change).
- `python3 research/checks/momentum_cost_sensitivity.py` → exit 0; manifest
  10/10 OK; PREFLIGHT PASSED; leakage PASS (AMZN/JPM, realistic cost);
  full 3×3×10 grid; `determinism: r1 == r2: True`; artifact written.
- `python3 research/checks/verify_momentum_cost_sensitivity.py` → all four gates
  MATCH: (1) fresh `walk_forward` + `noise_benchmark` (cost cfg) reproduces
  AMZN/JPM medians/nulls/verdicts for every lookback × cost; (2) zero-cost
  columns cross-check exactly vs `momentum_lookback_sweep_results.json` for all
  10 tickers × lookbacks 3/5/10; (3) per-asset cost profiles, n_edge counts, and
  headline reproduce; (4) determinism identical.
- `python3 research/checks/diag_cost_turnover.py` → costs bite proportional to
  turnover (AAPL 2.74×, AMZN 3.37×, NVDA 102.43× over 18y; full-sample
  total_return reduced, e.g. NVDA 4.548 → 3.919).
- `python3 -m py_compile` on the four new `.py` files → success.
- `python3 scratch/validate_my_record.py` → `validate_record failures: []`
  (record passes the real controller validator; `next` is one line).

## UNVERIFIED

- The 2× "conservative" cost level is a predeclared modeling stress, not
  calibrated to a specific broker/exchange; cost-model realism is inherited from
  `examples/ma_crossover*.py` and not independently validated against live fills.
- All results are research/simulation only; no live-market or execution validity
  is claimed.
- Regime verdict labels are null-dispersion-sensitive: JPM's apparent edge
  appears only under costs (null-dispersion change), not a cost improvement, and
  is not counted (classification anchors on zero-cost edge membership).

## Result (COST_ROBUST)

- Headline COST_ROBUST at lookbacks 3, 5, and 10 (majority threshold 5/10).
- At the reference lookback 5 the 6/10 positive REGIME_STABLE edge set (AAPL,
  MSFT, GOOGL, AMZN, META, TSLA) is unchanged across zero/realistic/conservative
  costs.
- Cost impact is turnover-driven and heterogeneous: low-turnover edge assets are
  cost-insensitive; high-turnover NVDA loses its already-marginal edge. Costs
  reduce full-sample and mean/tail returns but do not overturn the positive
  stable edge of the low-turnover majority.
- Independently recomputed (4 gates MATCH) and deterministic; zero-cost columns
  reproduce the admitted lookback sweep exactly.

## NEXT (one bounded action)

Execute the predeclared holding-period sensitivity check (candidate C-001 /
queued R-002) to test whether a longer fixed hold reduces turnover-driven cost
drag while preserving the qualified momentum edge.

Research/simulation only. No live trading or production execution.