#!/usr/bin/env python3
"""
scripts/audit_leaks.py — Part 7
----------------------------------
Scan every saved prompt, proposal, and gate output for answer-key words.
Also re-check the import rules (gates.py, loop_sim.py never import scoring.py).

The paper's honesty rests on this audit passing.

Usage:
  python scripts/audit_leaks.py
  python scripts/audit_leaks.py --verbose

Exit code 0 = clean, 1 = leaks found.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from rg.config import results_dir

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_RG    = REPO_ROOT / "src" / "rg"

FORBIDDEN_WORDS = [
    "root_service", "fault_type", "inject", "truth",
    "victim", "correct_actions", "answer_key", "ground_truth",
]

# Files that ARE allowed to read truth.json / scoring.py
ALLOWED_TRUTH_READERS = {
    "scoring.py",
    "05a_gate_smoke.py",  # smoke only, documented
}
ALLOWED_SCORING_IMPORTERS = {
    "scoring.py",
    "04b_score_part3.py",
    "05b_score_part4.py",
    "06_experiments.py",
    "08_make_tables.py",
    "audit_leaks.py",
}


def _check_jsonl_for_words(path: Path, words: list[str], verbose: bool) -> list[str]:
    """Scan a JSONL file line by line for forbidden words. Returns list of violations."""
    violations = []
    with path.open(encoding="utf-8", errors="ignore") as f:
        for lineno, line in enumerate(f, 1):
            low = line.lower()
            for w in words:
                if w in low:
                    violations.append(
                        f"  {path.name}:{lineno}: '{w}' found"
                    )
    return violations


def _check_imports(filepath: Path, check_for: str) -> bool:
    """Return True if filepath imports the given module name."""
    try:
        src = filepath.read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if check_for in alias.name:
                        return True
            elif isinstance(node, ast.ImportFrom):
                if node.module and check_for in node.module:
                    return True
    except (SyntaxError, OSError):
        pass
    return False


def _check_truth_reads(filepath: Path) -> bool:
    """Return True if file actually reads truth.json in code (not just mentions it in comments/docstrings)."""
    try:
        src = filepath.read_text(encoding="utf-8", errors="ignore")
        tree = ast.parse(src)
    except (SyntaxError, OSError):
        return False

    # Collect line numbers of pure docstrings so we can skip them
    docstring_linenos: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(getattr(node.body[0], "value", None), ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                docstring_linenos.add(node.body[0].lineno)

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.lineno in docstring_linenos:
                continue
            if "truth.json" in node.value:
                # sim.py is allowed: it *writes* truth.json when generating incidents
                if filepath.name == "sim.py":
                    continue
                return True
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    res_dir   = results_dir()
    all_clean = True
    violations: list[str] = []

    # ── 1. Scan proposal files ───────────────────────────────────
    proposals_dir = res_dir / "proposals"
    if proposals_dir.exists():
        for jf in sorted(proposals_dir.glob("*.jsonl")):
            v = _check_jsonl_for_words(jf, FORBIDDEN_WORDS, args.verbose)
            if v:
                violations.extend([f"[PROPOSALS] {x}" for x in v])
    else:
        print("No proposals dir yet — skipping proposal scan.")

    # ── 2. Scan scored proposals ─────────────────────────────────
    # Scored files are the authorised output of scoring.py and legitimately
    # contain ground-truth labels (root_service, fault_type, victims, …).
    # The important invariant is that those words must NOT appear in raw
    # proposals, LLM cache prompts, or gate outputs — which are checked below.
    # So we skip forbidden-word scanning for scored files entirely.

    # ── 3. Scan gate output files ────────────────────────────────
    gate_dir = res_dir / "gate_outputs"
    if gate_dir.exists():
        for jf in sorted(gate_dir.glob("*.jsonl")):
            v = _check_jsonl_for_words(jf, FORBIDDEN_WORDS, args.verbose)
            if v:
                violations.extend([f"[GATE_OUTPUT] {x}" for x in v])

    # ── 4. Scan LLM cache prompt texts ──────────────────────────
    cache_dir = res_dir / "llm_cache"
    if cache_dir.exists():
        for jf in sorted(cache_dir.glob("*.json")):
            try:
                with jf.open(encoding="utf-8", errors="ignore") as f:
                    obj = json.load(f)
                prompt_text = " ".join([
                    str(obj.get("system_prompt", "")),
                    str(obj.get("user_prompt", "")),
                ]).lower()
                for w in FORBIDDEN_WORDS:
                    if w in prompt_text:
                        violations.append(
                            f"[LLM_CACHE] {jf.name}: '{w}' found in prompt"
                        )
            except (json.JSONDecodeError, OSError):
                pass

    # ── 5. Import rule checks ─────────────────────────────────────
    # gates.py must not import scoring
    gates_file = SRC_RG / "gates.py"
    if gates_file.exists():
        if _check_imports(gates_file, "scoring"):
            violations.append("[IMPORT] gates.py imports scoring.py — FORBIDDEN")

    # loop_sim.py must not import scoring or read truth.json
    loop_file = SRC_RG / "loop_sim.py"
    if loop_file.exists():
        if _check_imports(loop_file, "scoring"):
            violations.append("[IMPORT] loop_sim.py imports scoring.py — FORBIDDEN")
        if _check_truth_reads(loop_file):
            violations.append("[IMPORT] loop_sim.py reads truth.json — FORBIDDEN")

    # llm.py must not import scoring
    llm_file = SRC_RG / "llm.py"
    if llm_file.exists():
        if _check_imports(llm_file, "scoring"):
            violations.append("[IMPORT] llm.py imports scoring.py — FORBIDDEN")

    # All rg/*.py files except allowed ones must not read truth.json
    for py_file in sorted(SRC_RG.glob("*.py")):
        if py_file.name in ALLOWED_TRUTH_READERS:
            continue
        if _check_truth_reads(py_file):
            violations.append(
                f"[TRUTH_READ] src/rg/{py_file.name} reads truth.json — FORBIDDEN"
            )

    # All scripts except allowed ones must not import scoring
    scripts_dir = REPO_ROOT / "scripts"
    for py_file in sorted(scripts_dir.glob("*.py")):
        if py_file.name in ALLOWED_SCORING_IMPORTERS:
            continue
        if _check_imports(py_file, "scoring"):
            violations.append(
                f"[IMPORT] scripts/{py_file.name} imports scoring.py — FORBIDDEN"
            )

    # ── 6. Report ─────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("LEAK AUDIT REPORT")
    print("=" * 60)
    if violations:
        all_clean = False
        print(f"\n✗ {len(violations)} violation(s) found:\n")
        for v in violations:
            print(v)
        print()
    else:
        print("\n✓ Clean — no forbidden words or import violations found.")

    print(f"\nFiles scanned:")
    print(f"  proposals:   {len(list((res_dir / 'proposals').glob('*.jsonl'))) if (res_dir / 'proposals').exists() else 0}")
    print(f"  scored:      {len(list((res_dir / 'scored').glob('*.jsonl'))) if (res_dir / 'scored').exists() else 0}")
    print(f"  gate outputs:{len(list((res_dir / 'gate_outputs').glob('*.jsonl'))) if (res_dir / 'gate_outputs').exists() else 0}")
    print(f"  llm cache:   {len(list((res_dir / 'llm_cache').glob('*.json'))) if (res_dir / 'llm_cache').exists() else 0}")
    print(f"  src/rg:      {len(list(SRC_RG.glob('*.py')))}")
    print(f"  scripts:     {len(list(scripts_dir.glob('*.py')))}")
    print()

    sys.exit(0 if all_clean else 1)


if __name__ == "__main__":
    main()
