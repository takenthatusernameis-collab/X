# Activation Log — 2026-12-01

## Activation — run 46545042289 (campaign slot 02, task R-001: momentum cost-sensitivity)

**Environment observation:** message time 2026-12-01T00:27:52Z (runner wall clock); run_id=46545042289, run_attempt=1, event_sha=618539a4a9627acf46f68bc72b855293fd64c871, ref=main, repository root=/home/runner/work/X/X. Execution layer: GitHub Actions Linux runner, fresh Kilo Code CLI process. Research/simulation only; no live trading.

**Objective (task R-001):** Does the short-horizon momentum edge (lookback 3/5/10), ADMITTED AS CANDIDATE POSITIVE EVIDENCE in prior activations, survive conservative transaction-cost stress on the collected 10-asset universe?

**Selection basis:** frontier-first. The frontier's Next action called for "a conservative transaction-cost sensitivity test (fixed cost model, lookback 3/5/10, matched null)". The preceding agent (slot 01, P-001) produced no controller-validated record, so this activation re-ranked and executed the highest evidence-backed OPEN task.

**A-priori prediction (recorded before results):** daily-rebalanced +/-1 momentum has ~100-200% notional turnover per bar, so the realistic cost model should ERASE the zero-cost REGIME_STABLE edge for most/all assets (COST_ERASED dominant). Falsifier: COST_ROBUST dominance would reject the prediction.

## Work performed (chronological)

1. **Read / preflight:** LEARNING_STATE.md, STATE.md, campaign current_task.json / task_queue.json (R-001), activation_status.json, worker_progress.md, engine.py, regime_stability.py, perturbation.py, momentum.py, momentum_lookback_sweep.py + its verifier. Confirmed the repo's canonical realistic cost model in examples/ma_crossover.py (commission $2/trade + $0.003/share, 2c fixed + 5bps proportional slippage) and that stress_segments/noise_benchmark both accept a `cfg` (matched same-cost null). 168/168 regression tests pass before changes.

2. **Check:** `research/checks/momentum_cost_sensitivity.py` — predeclared 3-level cost grid (zero / realistic / conservative-2x) x lookback {3,5,10} across the 10-asset universe through the walk-forward regime-stability gate (train=252/test=84/warmup=60/overlap=60, 4 volatility blocks, matched coin-flip null on the same segments with the same cost cfg). Gates: manifest 10/10, preflight PASSED, leakage PASS on AMZN/JPM (signals integrity + equity-fill audit under realistic cost), zero-cost lookback-5 cross-consistency vs momentum_lookback_sweep, determinism r1==r2.

3. **Independent verifier:** `research/checks/verify_momentum_cost_sensitivity.py` — 4 gates on a fresh path that never calls stress_segments: (1) fresh walk_forward + noise_benchmark for AMZN/JPM across all lookbacks/costs; (2) cost-robustness classification reproducibility; (3) zero-cost lookback-5 cross-consistency; (4) determinism. A verifier nfolds defect (last-segment vs first-segment count) was found and repaired; all 4 gates then MATCH.

4. **Defect diagnosis (no signal-rule change):** the SURVIVES verdict was surprising, so the existing signal was inspected directly. `bt.momentum_signals` (regime_stability.py) computes `np.mean(np.log(closes[i-lookback+1:i+1]))` — the mean of log PRICES (always > 0 for price > $1) — not the lookback return. The signal is a near-constant +1 (always-long): +1 for 4460/4465 bars on AAPL/AMZN/JPM/XOM; NVDA flips only when its split-adjusted price crosses $1. A correct sign(log(c[i]/c[i-lookback])) signal is long only ~54-58% of bars. `mean_reversion_signals` has the same defect (always-short).

5. **Regression:** 168/168 tests pass after changes (no framework/test changes; two new check scripts + one artifact).

## Results

- Cost-robustness classification (10-asset universe): COST_ROBUST=6 (AAPL, MSFT, GOOGL, AMZN, META, TSLA), COST_ERASED=0, NO_EDGE=4 (NVDA, JPM, JNJ, XOM); conservative_robust (survives 2x cost at >=2 lookbacks)=6/10.
- A-priori COST_ERASED prediction: REJECTED (naive read = SURVIVES).
- **Decision-relevant finding:** the SURVIVES verdict is an artifact. The cost test is uninformative about a genuine momentum timing edge because the underlying signal is degenerate (mean-log-price -> always-long, negligible turnover). The prior SUPPORTED momentum verdict (37318950814) and FALSIFIED reversal verdict (37263008074) share this same root cause and are invalidated as decision-grade evidence. No unit test asserted the signal contract, so the defect persisted across activations.

## Verdict

**VERIFIED_NEGATIVE_RESULT** — the cost-robustness question is answered and independently verified, but the answer is that the candidate positive momentum evidence is a signal-formula artifact, not a genuine cost-surviving edge. The frontier-first process IMPROVED learning (a bounded, low-risk cost cell surfaced a latent framework defect with high downstream leverage). Reliable negative conclusion recorded; contradictory evidence preserved, not erased.

## Change summary (what actually changed)

- `research/checks/momentum_cost_sensitivity.py` — new check.
- `research/checks/verify_momentum_cost_sensitivity.py` — new independent verifier.
- `state/check_artifacts/momentum_cost_sensitivity_results.json` — new artifact.
- `state/LEARNING_STATE.md`, `state/STATE.md`, `state/activation_status.json`, `state/worker_progress.md` — records.
- `state/campaign/runs/46545042289/agents/agent_02.json` — durable agent record.
- `logs/ACTIVATION-2026-12-01.md` — this record.

## Verification (exact post-change checks)

- `python3 -m py_compile research/checks/momentum_cost_sensitivity.py research/checks/verify_momentum_cost_sensitivity.py` — both compile.
- `python3 research/checks/momentum_cost_sensitivity.py` — exits 0; manifest 10/10; preflight PASSED; leakage PASS; cross-consistency PASS; determinism r1==r2; artifact written.
- `python3 research/checks/verify_momentum_cost_sensitivity.py` — GATE 1/2/3/4 all MATCH.
- `python3 -m unittest discover -s tests` — 168 tests, all passing.

## Unverified

- No per-checkpoint UTC timestamps captured (the `date` shell form is denied); run identity anchored to run_id 46545042289, event_sha 618539a4a9627acf46f68bc72b855293fd64c871.
- Corrected-signal momentum re-test NOT executed (signal-rule change, out_of_scope for the cost task); handed off as candidate task R-006.
- The near-identical zero-vs-realistic medians were not re-derived through a second independent cost engine.

## Next

Task R-006: fix `bt.momentum_signals` / `bt.mean_reversion_signals` to use the lookback log-return sign, add a unit test asserting a mixed long/short signal, and re-run the full momentum gate stack (lookback 3/5/10 + cost grid) to re-admit or reject the momentum class on a corrected signal.