# remedy-gate

**LLM Remediation Guardrails** — a research system that applies safety gates
to AI-generated incident remediation proposals before they reach a production system.

---

## Overview

When an AI proposes "restart the checkout service" during a live incident,
is that safe to execute automatically? This project studies that question
empirically using real and simulated cloud microservice incidents.

**Four gates** check each proposal against observable metrics and the service dependency map:
- **Gate A** — basic validation (known action? known target? pool constraint?)
- **Gate B0** — metrics-only top-k check (no map)
- **Gate B** — map frontier check (uses service dependency graph)
- **Gate C** — Gate B + map/metrics trust score (escalates when map is unreliable)

---

## 🚀 Getting Started from Scratch (Complete Walkthrough)

> Follow these steps in order. Each step must complete before the next.

### Step 0 — Prerequisites

Make sure you have the following installed before cloning:

| Tool | Minimum version | Check with |
|---|---|---|
| Python | 3.10 or newer | `python --version` |
| Git | any recent | `git --version` |
| pip | 23+ | `pip --version` |

You also need a **Groq API key** (`GROQ_API_KEY`) to call the unified open-weight LLM (`openai/gpt-oss-20b`, `reasoning_effort: low`) configured in `configs/models.yaml`.
If you only want to run tests or regenerate tables/figures from the committed results without calling the LLM, you can skip the API key.

---

### Step 1 — Clone the Repository

```bash
git clone https://github.com/Mayanks2101/llm-remediation-guardrails.git
cd remedy-gate
```

---

### Step 2 — Create a Virtual Environment

> **Always use a virtual environment.** This keeps the project's packages separate from your system Python.

```bash
# Create the environment
python -m venv .venv

# Activate it (Linux / macOS)
source .venv/bin/activate

# Activate it (Windows PowerShell)
.venv\Scripts\Activate.ps1
```

You should now see `(.venv)` at the start of your terminal prompt.

---

### Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

This installs all required packages: `numpy`, `pandas`, `scipy`, `networkx`,
`matplotlib`, `pyyaml`, `openai`, `pytest`, and others.

**Verify the install worked:**

```bash
python -c "import numpy, pandas, scipy, networkx, matplotlib; print('All good!')"
```

---

### Step 4 — Set Up Your API Key

> **Skip this step if you only want to run tests** (no actual LLM calls needed).

```bash
# Linux / macOS — add to your shell profile or just set it for this session
export GROQ_API_KEY="gsk_..."

# Windows PowerShell
$env:GROQ_API_KEY = "gsk_..."
```

Or create a `.env` file in the project root:

```
GROQ_API_KEY=gsk_...
```

> ⚠️ **Never commit `.env` to git.** It is already in `.gitignore`.

---

### Step 5 — Run the Full Test Suite

> This is the first thing to run. If tests pass, your environment is set up correctly.

```bash
pytest -q
```

**Expected output:**

```
................................................................................
................................................................................
................................................................................
216 passed in 35s
```

If you see failures, check that all dependencies installed correctly (Step 3).

**Run specific test files:**

```bash
pytest tests/test_gates.py -v          # gate logic tests
pytest tests/test_sim.py -v            # simulator tests
pytest tests/test_signals.py -v        # signal detection tests
pytest tests/test_stats.py -v          # statistics helper tests
pytest tests/test_loop.py -v           # simulator loop tests
pytest tests/test_damage_sweep.py -v   # damage map tests
pytest tests/test_experiment_tables.py -v  # table structure tests
pytest tests/test_prereg_guard.py -v   # pre-registration guard tests
```

---

### Step 6 — Generate Simulator Data

> This creates the synthetic 6-service incidents used in all experiments.
> **No API key needed for this step.**

```bash
python scripts/03_generate_sim.py
```

**What it does:** Creates 60 simulator incidents (seeds 0–59) and saves them to `data/sim/`.
Each incident has a telemetry CSV + `truth.json` (the answer key).

**Verify it worked:**

```bash
ls data/sim/ | head -5
# Should show: sim_cpu_hog_0  sim_db_pool_full_5  etc.

ls data/sim/sim_db_pool_full_0/
# Should show: metrics.csv  truth.json
```

---

### Step 7 — Download Real Data (Optional)

> **This step is optional.** The project works with simulator-only data.
> Real data (RCAEval) requires ~2GB of disk space.

```bash
python scripts/01_download_data.py
python scripts/02_make_splits.py
```

---

### Step 8 — Offline Smoke Test (No API Key Needed)

> This runs the gates on fake proposals to verify the gate logic works.

```bash
python scripts/05a_gate_smoke.py --n 60
```

**Expected output:** A table showing gate verdicts (ALLOW/BLOCK/ESCALATE) for 60 simulator cases.
No API calls are made — the smoke test uses generated proposals based on truth.json directly.

---

### Step 9 — Run LLM Proposals (Requires API Key)

> **Cost warning:** Always dry-run first to see the estimated cost.

```bash
# ALWAYS dry-run first
python scripts/04_run_llm.py --model cheap --styles p1,p2,p3 --source sim --dry-run

# If cost is acceptable, run for real
python scripts/04_run_llm.py --model cheap --styles p1,p2,p3 --source sim

# Score the proposals (labels: correct / inert / unsafe)
python scripts/04b_score_part3.py
```

**What it creates:**

```
results/proposals/cheap__p1__sim.jsonl    ← LLM answers, style p1
results/proposals/cheap__p2__sim.jsonl    ← LLM answers, style p2
results/proposals/cheap__p3__sim.jsonl    ← LLM answers, style p3
results/scored/cheap__p1__sim.jsonl       ← labelled proposals
```

> **LLM cache is always on.** If you re-run, it reads from `results/llm_cache/` and makes no new API calls. Re-runs are free.

---

### Step 10 — Run Gates on Proposals

```bash
# Run all 4 gates on dev split with true map
python scripts/05_run_gates.py \
    --model cheap --styles p1,p2,p3 \
    --source sim --gates A,B0,B,C \
    --split dev --map true

# Score gate outputs
python scripts/05b_score_part4.py

# Block-and-explain retry (dry-run first)
python scripts/05c_retry.py --model cheap --dry-run
python scripts/05c_retry.py --model cheap
```

**What it creates:**

```
results/gate_outputs/cheap__p1__sim__A__true.jsonl    ← Gate A verdicts
results/gate_outputs/cheap__p1__sim__B__true.jsonl    ← Gate B verdicts
results/gate_outputs/cheap__p1__sim__C__true.jsonl    ← Gate C verdicts
results/retry/cheap__p1__sim__B.jsonl                 ← retry outcomes
```

---

### Step 11 — Run Experiments (Parts 5 & 6)

```bash
# E1: LLM alone — how often is the AI unsafe with no gate?
python scripts/06_experiments.py e1 --split dev

# E2: Gate comparison — which gate is safest?
python scripts/06_experiments.py e2 --split dev

# E3: Damage sweep — what if the map is wrong?
python scripts/06b_damage_sweep.py --split dev

# E4: Map in prompt vs map in gate
python scripts/06_experiments.py e4 --split dev

# E5: Simulator loop — multi-step AI (dry-run first)
python scripts/06c_loop.py --conditions none,A,B0,B,C --dry-run
python scripts/06c_loop.py --conditions none,A,B0,B,C
```

---

### Step 12 — Generate Figures and Paper Tables (One Command per Table)

All paper experiments run on `openai/gpt-oss-20b` (`--model cheap` in `configs/models.yaml`) and compare Gates **A**, **B0**, **B**, and **C** against two baselines: **Escalate-All** (100% escalation) and **NSigma-MaxZ** (peak anomaly magnitude ranking, $k \in \{1,2\}$). Note that `results/` is committed directly in this repository (`results/llm_cache/` and `data/` are gitignored).

Regenerate each held-out `test` table individually (requires the `prereg-v1` tag and `--allow-test`):

```bash
# Table I: Standalone LLM proposals (e1_llm_alone_test.csv)
python scripts/06_experiments.py e1 --split test --allow-test

# Table II: Gates A/B0/B/C and exact McNemar + Holm tests (e2_gates_test.csv, e2_mcnemar_test.csv)
python scripts/06_experiments.py e2 --split test --allow-test

# Table III & Fig. 3: Controlled 0–50% map-damage sweep (e3_damage_curve_summary.csv)
python scripts/06b_damage_sweep.py --split test --allow-test

# Fig. 4: Map in prompt vs. map in gate (e4_map_vs_gate_test.csv)
python scripts/06_experiments.py e4 --split test --allow-test

# Tables IV & V: NSigma-MaxZ RCA baseline (t_rca_baseline_test.csv) & k/theta sensitivity (t_sensitivity_test.csv)
python scripts/06_experiments.py sensitivity --split test --allow-test

# Table VI: Unmapped-node sensitivity across keep/exclude/alias (t_unmapped_test.csv)
python scripts/06_experiments.py unmapped --split test --allow-test

# Export all publication CSV + LaTeX tables (including t_retry.csv) and all PDF/PNG figures
python scripts/08_make_tables.py
python scripts/07_make_figures.py
```

**Generated outputs in `results/`:**

```
results/
  figures/
    f1_llm_alone.pdf + .png
    f2_gates.pdf + .png
    f3_damage_curve.pdf + .png
    f4_map_vs_gate.pdf + .png
  tables/
    e1_llm_alone_test.csv
    e2_gates_test.csv
    e2_mcnemar_test.csv
    e3_damage_curve_summary.csv
    e4_map_vs_gate_test.csv
    t_rca_baseline_test.csv
    t_sensitivity_test.csv
    t_unmapped_test.csv
    t_retry.csv
    latex/                    ← LaTeX table fragments
```

---

### Step 13 — Leak Audit

```bash
python scripts/audit_leaks.py
```

**Expected output:**

```
✓ Clean — no forbidden words or import violations found.
```

This confirms no answer-key words leaked into prompts, proposals, or gate outputs.

---

### Step 14 — Demo One Case (Optional but Useful)

```bash
python scripts/demo_case.py --case sim_db_pool_full_0 --source sim
```

Shows:
1. Alert (what the AI sees)
2. LLM proposals for each prompt style
3. Gate verdicts with reasons
4. ─── Answer key below a clear separator ───

---

### Step 15 — One-Command Reproduction

If you already have the LLM cache populated, you can reproduce everything with:

```bash
bash scripts/run_all.sh
```

This runs all steps 0–13 in the correct order and stops immediately if anything fails.

---

## 📋 Quick Reference: All Test Commands

```bash
# Run the full suite (fastest)
pytest -q

# Run with verbose output (shows test names)
pytest -v

# Run one test file
pytest tests/test_gates.py -v

# Run one specific test
pytest tests/test_gates.py::TestGateB::test_frontier_blocks_victim -v

# Run tests and show coverage (if pytest-cov installed)
pytest --cov=src/rg --cov-report=term-missing -q

# Run only fast tests (skip slow damage sweep)
pytest -q -k "not damage_sweep"

# Run the leak audit (separate from pytest)
python scripts/audit_leaks.py

# Run the smoke test (no API key needed)
python scripts/05a_gate_smoke.py --n 60
```

---

## 📋 Quick Reference: All Script Commands

### Data

```bash
python scripts/01_download_data.py                    # download RCAEval
python scripts/02_make_splits.py                      # create dev/test splits
python scripts/03_generate_sim.py                     # generate 60 sim incidents
```

### LLM Proposals

```bash
python scripts/04_run_llm.py --model cheap --styles p1,p2,p3 --source sim --dry-run
python scripts/04_run_llm.py --model cheap --styles p1,p2,p3 --source sim
python scripts/04b_score_part3.py
```

### Gates

```bash
python scripts/05a_gate_smoke.py --n 200
python scripts/05_run_gates.py --model cheap --styles p1,p2,p3 --source sim --gates A,B0,B,C --split dev --map true
python scripts/05b_score_part4.py
python scripts/05c_retry.py --model cheap --dry-run
python scripts/05c_retry.py --model cheap
```

### Experiments

```bash
python scripts/06_experiments.py e1 --split dev
python scripts/06_experiments.py e2 --split dev
python scripts/06b_damage_sweep.py --split dev
python scripts/06_experiments.py e4 --split dev
python scripts/06c_loop.py --conditions none,A,B0,B,C --dry-run
python scripts/06c_loop.py --conditions none,A,B0,B,C
```

### Test split (only after `git tag prereg-v1`)

```bash
python scripts/06_experiments.py e1 --split test --allow-test
python scripts/06_experiments.py e2 --split test --allow-test
python scripts/06b_damage_sweep.py --split test --allow-test
python scripts/06_experiments.py e4 --split test --allow-test
python scripts/06_experiments.py sensitivity --split test --allow-test
python scripts/06_experiments.py unmapped --split test --allow-test
```

### Output

```bash
python scripts/07_make_figures.py
python scripts/08_make_tables.py
```

### Utilities

```bash
python scripts/audit_leaks.py
python scripts/demo_case.py --case sim_db_pool_full_0 --source sim
bash scripts/run_all.sh
```

---

## 🔧 Troubleshooting

### `ModuleNotFoundError: No module named 'rg'`

You forgot to activate the virtual environment, or installed packages outside it.

```bash
source .venv/bin/activate      # Linux/macOS
pip install -r requirements.txt
```

### `No LLM responses found` / empty proposals directory

Either the LLM hasn't been run yet, or the API key is not set:

```bash
echo $GROQ_API_KEY       # Should print your key (not empty)
python scripts/04_run_llm.py --model cheap --styles p1 --source sim
```

### Tests fail with `FileNotFoundError` on `data/sim/`

Simulator data hasn't been generated yet:

```bash
python scripts/03_generate_sim.py
```

### `git tag prereg-v1` error — tag already exists

```bash
git tag -d prereg-v1            # delete local tag
git push origin :refs/tags/prereg-v1  # delete remote tag (if pushed)
git tag prereg-v1               # re-create
```

### `audit_leaks.py` reports violations

Check which file contains the forbidden word:

```bash
python scripts/audit_leaks.py --verbose
```

Common causes:
- LLM prompt contains a service called "root" → rename it
- A saved proposal has `root_service` in its raw text → the LLM echoed the word from context

---

## Project Structure

```
remedy-gate/
├── configs/
│   ├── settings.yaml        # All numerical settings
│   ├── actions.yaml         # Action definitions (fits, fits_signals, needs_pool)
│   ├── gates.yaml           # Gate thresholds (top_k, trust_theta, ...)
│   └── models.yaml          # LLM model IDs and cost per token
├── maps/
│   ├── sim_services.yaml    # Simulator service map
│   ├── online_boutique.yaml # Online Boutique service map
│   └── sock_shop.yaml       # Sock Shop service map
├── src/rg/
│   ├── config.py            # Config loaders
│   ├── sim.py               # 6-service simulator
│   ├── signals.py           # Abnormal signal detection (robust z-score)
│   ├── graph_map.py         # Service maps + damage_map()
│   ├── gates.py             # Gates A, B0, B, C (pure functions)
│   ├── loop_sim.py          # Simulator loop for E5
│   ├── llm.py               # LLM wrapper with cache + spend limit
│   ├── prompts.py           # Prompt builders (p1/p2/p3)
│   ├── proposals.py         # Response parser
│   ├── scoring.py           # Label proposals (reads truth.json)
│   └── stats.py             # wilson_interval, mcnemar_exact, holm, bootstrap_diff
├── scripts/
│   ├── 01_download_data.py  # Part 1: download RCAEval
│   ├── 02_make_splits.py    # Part 1: dev/test split
│   ├── 03_generate_sim.py   # Part 2: generate sim incidents
│   ├── 04_run_llm.py        # Part 3: call LLM on each case
│   ├── 04b_score_part3.py   # Part 3: score proposals
│   ├── 05_run_gates.py      # Part 4: replay proposals through gates
│   ├── 05a_gate_smoke.py    # Part 4: offline smoke test
│   ├── 05b_score_part4.py   # Part 4: score gate outputs
│   ├── 05c_retry.py         # Part 4: block-and-explain retry
│   ├── 06_experiments.py    # Part 5: E1, E2, E4
│   ├── 06b_damage_sweep.py  # Part 5: E3 damage curve
│   ├── 06c_loop.py          # Part 6: E5 loop experiment
│   ├── 07_make_figures.py   # Part 6: F1–F5 figures
│   ├── 08_make_tables.py    # Part 6: all LaTeX/CSV tables
│   ├── _guard.py            # Part 5: pre-registration guard
│   ├── audit_leaks.py       # Part 7: leak audit
│   ├── demo_case.py         # Part 7: demo one case for supervisor
│   └── run_all.sh           # Part 7: one-command reproduction
├── tests/                   # pytest suite (216 tests)
├── notes/
│   ├── decisions.md         # Design decisions log
│   ├── prereg.md            # Pre-registration (fill before test split)
│   ├── deviations.md        # Any re-runs due to bugs
│   ├── case_studies.md      # 3 paper stories
│   ├── claims_to_evidence.md# Each claim → source file
│   └── limitations.md       # Known scope limitations
└── results/                 # Committed outputs (results/llm_cache/ is gitignored)
    ├── proposals/           # LLM raw + parsed responses (openai/gpt-oss-20b)
    ├── scored/              # Labelled proposals
    ├── gate_outputs/        # Gate verdicts per case
    ├── retry/               # Test-split block-and-explain retry outcomes
    ├── tables/              # CSV + LaTeX tables (e1..e4, sensitivity, NSigma RCA, unmapped)
    ├── figures/             # PDF + PNG figures
    └── llm_cache/           # Cached API responses (gitignored)
```

---

## Key Rules (enforced by tests)

1. Gates never import `scoring.py` or read `truth.json`
2. No answer-key words (`root_service`, `fault`, `victims`, etc.) in proposals or gate outputs
3. Gate reason text is safe to show to the LLM (no leaked answers)
4. Test split only opens with `--allow-test` AND git tag `prereg-v1`
5. Every table and figure is produced by a script — never typed by hand
6. LLM cache is always on; a spend limit stops any run
7. Each test-split experiment runs once (re-runs logged in `notes/deviations.md`)

---

## Running Tests

```bash
# Full test suite
pytest -q

# With names visible
pytest -v

# One module
pytest tests/test_gates.py -v

# Leak audit (separate from pytest)
python scripts/audit_leaks.py
```

---

## Dataset

- **RCAEval** (real data): MIT licence — please cite it.
  `data/` is gitignored; run `01_download_data.py` to populate.
- **Simulator** (synthetic): generated by this repo. Seeds 0–59 for training/dev/test;
  seeds 5000–5099 for E5 loop (never used for tuning).

---

## Licence

See `LICENSE`. Code is for research purposes.
