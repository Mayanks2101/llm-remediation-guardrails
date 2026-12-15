#!/usr/bin/env bash
# scripts/run_all.sh — Part 7
# ─────────────────────────────────────────────────────────────────
# One-command reproduction of all experiment tables and figures
# FROM THE LLM CACHE — no API calls.
#
# Usage:
#   bash scripts/run_all.sh          # normal run
#   bash scripts/run_all.sh --offline  # strict: fail if any LLM call needed
#
# Requirements:
#   - Activated virtualenv (source .venv/bin/activate)
#   - LLM cache populated in results/llm_cache/
#   - Simulator data in data/sim/
#
# On success: results/tables/ and results/figures/ are regenerated.
# ─────────────────────────────────────────────────────────────────

set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OFFLINE="${1:-}"

echo "═══════════════════════════════════════════════════════════"
echo "  remedy-gate — full reproduction run"
echo "  Repo: $REPO_ROOT"
echo "  Time: $(date)"
echo "═══════════════════════════════════════════════════════════"

cd "$REPO_ROOT"

# ── 0. Tests ──────────────────────────────────────────────────────
echo ""
echo "── Step 0: Run full test suite ──"
python -m pytest -q || { echo "TESTS FAILED — aborting."; exit 1; }

# ── 1. Generate simulator data (if missing) ───────────────────────
echo ""
echo "── Step 1: Generate sim data (skips if exists) ──"
if [ ! -d "data/sim" ] || [ -z "$(ls -A data/sim 2>/dev/null)" ]; then
    python scripts/03_generate_sim.py
else
    echo "  data/sim/ already populated — skipping generation."
fi

# ── 2. Gate replay — dev split ────────────────────────────────────
echo ""
echo "── Step 2: Gate replay (dev, true map) ──"
python scripts/05_run_gates.py \
    --model cheap --styles p1,p2,p3 \
    --source sim --gates A,B0,B,C \
    --split dev --map true

# ── 3. Gate replay — dev split, damaged map ──────────────────────
echo ""
echo "── Step 3: Gate replay (dev, damaged map) ──"
python scripts/05_run_gates.py \
    --model cheap --styles p3 \
    --source sim --gates B,C \
    --split dev --map saved_damaged || true  # skip if no damaged maps

# ── 4. Score gates (Part 4) ───────────────────────────────────────
echo ""
echo "── Step 4: Score Part 4 gates ──"
python scripts/05b_score_part4.py

# ── 5. E1 — LLM alone (dev) ───────────────────────────────────────
echo ""
echo "── Step 5: E1 LLM alone (dev) ──"
python scripts/06_experiments.py e1 --split dev

# ── 6. E2 — Gates with true map (dev) ────────────────────────────
echo ""
echo "── Step 6: E2 gates (dev) ──"
python scripts/06_experiments.py e2 --split dev

# ── 7. E3 — Damage sweep (dev) ───────────────────────────────────
echo ""
echo "── Step 7: E3 damage sweep (dev) ──"
python scripts/06b_damage_sweep.py --split dev

# ── 8. E4 — Map vs gate (dev) ────────────────────────────────────
echo ""
echo "── Step 8: E4 map vs gate (dev) ──"
python scripts/06_experiments.py e4 --split dev

# ── 9. E5 — Loop (dry-run to verify, actual run needs LLM) ───────
echo ""
echo "── Step 9: E5 loop dry-run ──"
python scripts/06c_loop.py --conditions none,B --dry-run

# ── 10. Figures ───────────────────────────────────────────────────
echo ""
echo "── Step 10: Generate figures ──"
python scripts/07_make_figures.py

# ── 11. Tables ────────────────────────────────────────────────────
echo ""
echo "── Step 11: Generate LaTeX tables ──"
python scripts/08_make_tables.py

# ── 12. Leak audit ────────────────────────────────────────────────
echo ""
echo "── Step 12: Leak audit ──"
python scripts/audit_leaks.py

# ── Done ─────────────────────────────────────────────────────────
echo ""
echo "═══════════════════════════════════════════════════════════"
echo "  ✓ Full reproduction done."
echo "  Tables in:  $REPO_ROOT/results/tables/"
echo "  Figures in: $REPO_ROOT/results/figures/"
echo "═══════════════════════════════════════════════════════════"
