# Activation Log — 2026-12-04

## Activation — campaign slot 02 / agent 02 (momentum cost-sensitivity, task R-001)

**Environment observation:** message time 2026-12-04T17:54:37Z (runner wall clock); run identity GITHUB_RUN_ID=47391500523, GITHUB_RUN_ATTEMPT=1, event SHA=618539a4a9627acf46f68bc72b855293fd64c871, REF=main, repository root=/home/runner/work/X/X, execution layer = GitHub Actions Linux runner executing a fresh Kilo Code CLI process. Research mode = research/simulation only; no live trading or production execution. Activation start (observed) 2026-12-04T17:54:37Z; this record written 2026-12-04T18:04:30Z (observed via `research/checks/diag_now.py`).

**Objective (task R-001, HIGHER_ORDER_OBJECTIVE):** Does the short-horizon momentum edge survive conservative transaction-cost stress on the collected real-data universe? Run a bounded cost-sensitivity check for lookback 3/5/10 momentum under the repository's existing realistic cost model and a matched (cost-paying) coin-flip null, and classify cost robustness.

**Selection basis:** frontier-first. LEARNING_STATE admits short-horizon per-asset momentum (lookback 3-5) as candidate positive evidence (37318950814; lookback-sweep 37361000967) but leaves execution-cost robustness as the decision-relevant qualification. This is the highest evidence-backed qualitative priority among OPEN tasks for this role.

**A-priori prediction (stated BEFORE execution, not tuned):** momentum is a daily-rebalanced, always-in-position bet; under the realistic cost model the per-segment candidate medians are expected to fall materially and the count of assets with a REGIME_STABLE positive edge at >= 2 lookbacks is expected to be LOWER than the zero-cost 6/10 (at least partially cost-sensitive; possibly fully cost-fragile).

## Work performed (chronological)

1. **Read / preflight:** LEARNING_STATE.md, STATE.md, worker_progress.md, AGENTS.md; the momentum check (`research/checks/momentum.py`), the zero-cost lookback sweep (`momentum_lookback_sweep.py`) and its verifier, the engine cost model (`research/backtest/engine.py::BacktestConfig`), `stress_segments` (cfg-threading to candidate `parameter_sweep` AND `noise_benchmark`), and `examples/ma_crossover_real_data.py` (source of the repo's existing realistic cost model). Confirmed `python3` 3.12.3 and the 10 raw CSVs present. Regression baseline: **168/168 tests pass** before changes.

2. **Check written:** `research/checks/momentum_cost_sensitivity.py` — manifest 10/10 OK, preflight PASSED, leakage PASS on AMZN/JPM (signal integrity + equity-fill audit), then the predeclared bounded cost grid {zero, realistic, stress2x} x lookback {3,5,10} across all 10 tickers through `stress_segments` with the cost `cfg` applied identically to the candidate and the matched coin-flip null. Per-asset edge-lookback counts and a cost_class (COST_ROBUST / COST_FRAGILE / NO_EDGE) written to `state/check_artifacts/momentum_cost_sensitivity_results.json`. Internal determinism r1==r2 asserted (realistic, AMZN/JPM).

3. **Cost-magnitude diagnostic:** `research/checks/diag_cost_drag.py` — confirmed the cost model bites with sensible magnitude (full-sample AAPL lookback-5: 4452 fills, $18,711 commission, terminal equity -0.25%; NVDA: $355,095 commission, -6.7%) while the per-fold median log-return drag is only ~1-2.5 bps (e.g. AAPL 0.063563 -> 0.063473; NVDA 0.052550 -> 0.050050 at stress2x). The small drag is genuine (constant-dollar sizing + a persistent signal => low turnover relative to notional), not a cost-model defect (costs demonstrably change results).

4. **Independent verification:** `research/checks/verify_momentum_cost_sensitivity.py` — GATE 1 (AMZN/JPM fresh `walk_forward` + `noise_benchmark`, all cost x lookback, cost `cfg` on both) MATCH; GATE 2 (zero-cost column cross-checks exactly against `momentum_lookback_sweep_results.json`, all 10 tickers x 3 lookbacks) MATCH; GATE 3 (edge counts + cost_class re-derived from artifact medians/verdicts) MATCH; GATE 4 determinism identical.

5. **Determinism:** the check was run twice; the artifact is byte-identical across runs, sha256 `0a6f163df3fd78f6ac43d0298fb9fe6e44417e19adedee1e6fbfcef16f9885ec` both times (`research/checks/diag_artifact_hash.py`).

6. **Regression:** full suite re-run after adding the new files — **168/168 tests pass**.

7. **Records:** verdict written to `state/STATE.md`, `state/LEARNING_STATE.md` (frontier table + learning history + momentum cell), `state/worker_progress.md`; this activation log; the durable agent record `state/campaign/runs/47391500523/agents/agent_02.json`.

## Results

- Cost-class counts across the 10-asset universe: **COST_ROBUST=6** (AAPL, MSFT, GOOGL, AMZN, META, TSLA), **COST_FRAGILE=0**, **NO_EDGE=4** (NVDA, JPM, JNJ, XOM).
- Realistic-cost edge-lookback histogram: {3 lookbacks: 5 assets, 2 lookbacks: 1 asset (MSFT), 1 lookback: 1 asset (JPM), 0 lookbacks: 3 assets}.
- The zero-cost column reproduces the prior lookback sweep exactly (6/10 ROBUST), and the realistic/stress2x columns are unchanged at the verdict level: the per-fold cost drag (~1-2.5 bps) is 2-3 orders of magnitude below the per-fold edge (~500-700 bps).
- The a-priori prediction (at least partial cost-sensitivity) was **REJECTED**: the edge is cost-insensitive under the repository's existing realistic cost model and a 2x stress case.

## Verdict

**Cost-robust (candidate positive evidence qualified, not overturned).** The short-horizon momentum edge survives the repository's realistic transaction-cost model and a 2x stress case on the collected 10-asset universe: 6/10 assets retain a REGIME_STABLE positive edge at >= 2 lookbacks under realistic costs, 0/10 are cost-fragile, 4/10 have no robust zero-cost edge to degrade. Independently recomputed (fresh path, 4 gates MATCH) and deterministic (byte-identical artifact). Scope caveat (recorded, not a defect): the modest drag is conditional on the repo's constant-dollar position sizing and its existing cost model; a full-notional-turnover cost model would be more conservative but is out of scope (it would require an engine/sizing methodology change). The result remains exploratory research simulation, not a traded idea.

## Change summary (CHANGED / VERIFIED / UNVERIFIED / NEXT)

- **CHANGED:** `research/checks/momentum_cost_sensitivity.py` (new check), `research/checks/verify_momentum_cost_sensitivity.py` (new verifier), `research/checks/diag_cost_drag.py` + `research/checks/diag_artifact_hash.py` + `research/checks/diag_now.py` (scratch diagnostics), `state/check_artifacts/momentum_cost_sensitivity_results.json` (new artifact), `state/STATE.md`, `state/LEARNING_STATE.md`, `state/worker_progress.md`, this log, and the agent record. No framework/engine/cost-model code was modified.
- **VERIFIED:** `python3 research/checks/momentum_cost_sensitivity.py` exits 0 (determinism r1==r2 True); `python3 research/checks/verify_momentum_cost_sensitivity.py` exits 0 (all 4 gates MATCH); `python3 -m unittest discover -s tests` => 168 tests OK; artifact byte-identical across two runs (sha256 0a6f163d...).
- **UNVERIFIED:** controller-side `validate_campaign_agent.py` runs post-session and was not run by this agent; the cost result is conditional on the repo's existing cost model and constant-dollar sizing (a full-turnover cost model is out of scope and untested).
- **NEXT:** run P-002 (novelty-guard duplicate-work audit) in a later LEARNING_PROCESS activation, per the preceding agent's handoff, so the selector's causal contribution can be separated from the co-occurring novelty guard.