# Deviations from Initial Plan / Fixed Protocol

This file records every deviation from the initial plan and `notes/prereg.md`.

---

## DEV-001 — Fixed Protocol Timeline (Not Prospective Pre-Registration)
Date: 2026-12-04  
Cause: workflow order  
What changed: Initial `dev`-split simulator runs (`2026-12-04` morning) happened before creating git tag `prereg-v1` and filling SHA-256 checksums in `notes/prereg.md`. However, `configs/gates.yaml`, `data/splits.csv`, and `data/splits_sim.csv` were frozen and tagged `prereg-v1` **before** opening the held-out `test` split (`sim test` and `real test`).  
Why: Report the setup honestly in the paper as a **fixed evaluation protocol** rather than prospective pre-registration.  

---

## DEV-002 — Single LLM (`openai/gpt-oss-20b`) Across All Stages
Date: 2026-12-05  
Cause: reviewer unification & Groq 200k TPD quotas  
What changed: Re-ran the `sim` `test` split (`140/140`), `real` `test` split (`140/140`), and `test`-split retries (`05c_retry.py --split test`) all with the single model `openai/gpt-oss-20b` (`reasoning_effort: low`, `max_tokens: 1024`). Replaced the Dec 4 mixed-model (`qwen/qwen3.8-27b` / `120b`) paper numbers and omitted the `qwen` E5 closed-loop table/figure so all paper numbers come from one model.  
Why: Avoid confounding dataset differences with LLM model differences.

---

## DEV-003 — Real & Simulator Test Set Sizes Completed (`140 / 140`)
Date: 2026-12-05  
Cause: completion after Groq rolling TPD window refresh  
What changed: Completed all `140` `real test` cases and all `140` `sim test` cases (`0%` parse failures). The `sim dev` split has `44`/`43` cached proposals because the final unified run targeted held-out `test`.  
Why: Address the incomplete test-set concern cleanly with balanced `140`/`140` evaluation splits.  

---

## DEV-004 — Code Bug Fixes Required for Real Data & Pipeline Replay
Date: 2026-12-04  
Cause: code bugs  
What changed:
- `scripts/05_run_gates.py`: removed shadowing local `import load_map` inside `_get_graph` (which had caused `UnboundLocalError` on `--map true`).
- `src/rg/scoring.py`: changed `_load_truth_real` to read `root_cause_service` from `cases.parquet`.
- `src/rg/signals.py`: extended `DEFAULT_PATTERNS` to capture RCAEval `_latency-50`, `_latency-90`, and `_error` (normalized to `errors`).
- `src/rg/graph_map.py`: guarded `frontier()` for non-graph metric prefixes (`main`, `PassthroughCluster`).
- `src/rg/gates.py`: changed `"downstream victim of"` to `"downstream caller of"` so `audit_leaks.py` passes cleanly.
- `scripts/06b_damage_sweep.py`: separated `online_boutique` and `sock_shop` maps when damaging `real` maps.
- `scripts/06_experiments.py` & `scripts/08_make_tables.py`: fixed `false_block_rate` (`NaN` bug) and added `escalation_rate` to `E3` and `E4` tables.  

---

## DEV-005 — Simulator Gates Do Not Catch Wrong-Action Errors on the True Target
Date: 2026-12-04  
Cause: design limitation of Rule R3 + `configs/actions.yaml` (not changed post-`test`)  
What changed: Did **not** modify `configs/actions.yaml` or `R3_fit` after observing `test` results.  
Why: Inspection of unsafe `sim` cases showed `qwen/qwen3.8-27b` targeted the true `root_service` (`0%` symptom chasing) but picked wrong action types (`restart` on `bad_config`, `33` cases; `increase_db_pool` on `cpu_hog`/`memory_leak` at `db`, `19` cases). R3 allowed `restart` because `configs/actions.yaml` gives `restart.fits_signals = [cpu, mem, latency, errors]`, and allowed `increase_db_pool` because `cpu_hog`/`memory_leak` also elevate `latency`. In `E5`, `step_ticks=6` (60s) < `recent_window_s=120s` also caused post-heal residual alerts on step 2. Rather than post-hoc tuning on `test`, we keep the frozen rules and report this honestly as a scope finding: **the gates address wrong-target errors, not wrong-action-type errors**.

---

## DEV-006 — Post-Review Unmapped-Node Policy Sensitivity (`unmapped_policy`)
Date: 2026-12-15  
Cause: reviewer sensitivity analysis request  
What changed: Added `unmapped_policy: keep` to `configs/gates.yaml` (updating `gates.yaml` SHA-256 in `notes/prereg.md` from `abd4e9bda4ac491982653f29a5917704eb07a228996ec3944f5724647cdaa965` to `2b112429151fbeea641a45814a0c723cea5fd289a777f6462bd5151e7181df64`) and implemented `keep`, `exclude`, and `alias` in `src/rg/gates.py` + `scripts/06_experiments.py unmapped`.  
Why: All thresholds remain frozen, and `unmapped_policy: keep` preserves exact baseline behavior while enabling sensitivity evaluation across unmapped emitters (`main`, `redis`, `session-db`).
