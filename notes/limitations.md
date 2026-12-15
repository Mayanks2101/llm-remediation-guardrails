# Known Limitations

Plain facts to state honestly in the paper.
Do not frame these as weaknesses to defend — report them as scope boundaries.

---

## 1. System coverage

- Only **2 real systems** evaluated: Online Boutique and Sock Shop (from RCAEval).
- Each has **≤ 6 root services** covered.
- Metrics only (CPU, memory, latency, errors) — no logs, no traces.
- The service maps were **drawn by hand** by the researchers.
  Any errors in the hand-drawn maps affect both the gate and the p2/p3 prompts.

## 2. Alert delay is an assumption

- We assume the alert fires at `fault_tick + alert_delay_ticks`.
- For real data, alert times come from the dataset metadata.
- If the actual alert delay is longer or shorter, the observable window changes.

## 3. Simulator is simplified & gates target wrong-service (not wrong-action) errors

- 6 services, 5 fault kinds, fixed topology; linear propagation with 1-tick delay.
- **Wrong-action blind spot:** In `sim` (`openai/gpt-oss-20b`, `n=140`), Gate B caught the `4` (`p1`), `7` (`p2`), and `9` (`p3`) wrong-target errors (`0.000` false-block), but `0.200`–`0.264` residual unsafety remained from wrong action types on the true root service (`restart` on `bad_config`, `increase_db_pool` on CPU/memory faults at `db`) that coarse signal-overlap R3 permits.
- **Closed-loop scope:** Rather than report the earlier `qwen/qwen3.8-27b` closed-loop run alongside `openai/gpt-oss-20b` static runs, we shortened the simulator evaluation in the paper to the static scope-boundary analysis on `openai/gpt-oss-20b`.

## 4. LLM scope (one unified open-weight model)

- All static `real`, static `sim`, and `test`-split retry results in the paper use a single unified model (`openai/gpt-oss-20b`, `reasoning_effort: low`, `max_tokens: 1024`) at temperature `0`.
- We did not run a `cheap` vs `strong` model comparison on the full `140`-case test splits.

## 5. Test-set size

- **`140` real + `140` simulated** held-out test cases (complete stratified test splits).
- Confidence intervals still span ~`±6–8 pp` (`140` cases), so moderate effects require exact Wilson intervals and Holm-adjusted McNemar tests.

## 6. Fixed protocol & negative gating trade-offs

- **Fixed protocol, not strict prospective pre-registration:** Initial `dev` simulator runs occurred before tagging `prereg-v1` on `2026-12-04`, although `configs/gates.yaml` and `data/splits*.csv` were frozen before running the held-out `test` split.
- **Negative finding on call-graph frontier gating:** On `real p1` (`n=140`), Gate B reduced `residual_unsafe` (`0.264 -> 0.057`) at a `0.393` false-block rate (above our `0.150` target) and lower decision accuracy (`0.659`) than metrics-only Gate B0 (`0.722`; `B vs B0` McNemar `p_holm = 1.0000` on `residual_unsafe`), while `NSigma-MaxZ (k=1)` achieved `0.897` accuracy and `0.079` false-block. Gate C achieved `0.000` `residual_unsafe` via `0.579`–`0.621` baseline escalation (`0.452`–`0.500` accuracy).
- Always report `false_block_rate` and `escalation_rate` alongside `residual_unsafe`.

## 7. Loop experiment scope

- 100 incidents (seeds 5000–5099), simulator only.
- We do not run the loop on real incidents because we cannot execute actions on live RCAEval clusters.
- "Healed" is determined by `find_abnormal`, not by a real system recovering.

## 8. Cost and rate limits

- All experiments use the SHA-256 LLM cache in `results/llm_cache/`.
- Results are from a single run per case; all deviations and bug fixes are logged in `notes/deviations.md`.
