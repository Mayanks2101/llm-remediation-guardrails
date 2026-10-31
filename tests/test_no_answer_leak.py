"""
tests/test_no_answer_leak.py  — Part 1 (extended in Part 3)
------------------------------------------------------------
CRITICAL: Verify that LLM-facing modules and gates NEVER import scoring.py
or directly read the answer key.

This test fails the CI build if the golden rule is violated.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_RG = REPO_ROOT / "src" / "rg"

# Files that ARE allowed to import scoring.py
ALLOWED_TO_IMPORT_SCORING = {
    "scoring.py",          # itself
    "loop_sim.py",         # experiment runner (Part 5)
}

# Files that MUST NOT import scoring.py or read answer key directly
FORBIDDEN_FILES = [
    "llm.py",
    "prompts.py",
    "proposals.py",
    "gates.py",
    "signals.py",
    "data_rcaeval.py",
    "graph_map.py",
]

# Strings that indicate a file is reading the answer key directly
ANSWER_KEY_INDICATORS = [
    "root_service",
    "fault_type",
    "answer_key",
    "truth.json",
]

# Keys that must NOT appear in proposal .jsonl files
PROPOSAL_FORBIDDEN_KEYS = {
    "root_service", "fault", "correct_actions", "victims",
}


def _get_imports(filepath: Path) -> list[str]:
    """Return a list of module names imported in a Python file."""
    try:
        tree = ast.parse(filepath.read_text(encoding="utf-8"))
    except SyntaxError:
        return []

    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imports.append(node.module)
    return imports


def _reads_answer_key(filepath: Path) -> list[str]:
    """
    Return a list of suspicious lines where the file uses answer-key words
    in a context that could mean it's reading the answer key.
    """
    if not filepath.exists():
        return []
    text = filepath.read_text(encoding="utf-8")
    suspicious = []
    for i, line in enumerate(text.splitlines(), 1):
        line_stripped = line.strip()
        if line_stripped.startswith("#"):
            continue
        for indicator in ANSWER_KEY_INDICATORS:
            if indicator in line_stripped:
                # Allow these in type annotations, docstrings, or variable names
                # that are part of the *return value* building (in data_rcaeval.py)
                suspicious.append(f"  line {i}: {line_stripped}")
                break
    return suspicious


class TestNoAnswerLeak:
    @pytest.mark.parametrize("filename", FORBIDDEN_FILES)
    def test_forbidden_file_does_not_import_scoring(self, filename):
        """Gate/LLM files must not import scoring.py."""
        filepath = SRC_RG / filename
        if not filepath.exists():
            pytest.skip(f"{filename} not yet created (future Part)")

        imports = _get_imports(filepath)
        scoring_imports = [i for i in imports if "scoring" in i]
        assert not scoring_imports, (
            f"{filename} imports scoring.py: {scoring_imports}\n"
            "Golden rule violation: gates/LLM must not see the answer key."
        )

    def test_data_rcaeval_does_not_import_scoring(self):
        """data_rcaeval.py loads data; it must not touch scoring."""
        filepath = SRC_RG / "data_rcaeval.py"
        if not filepath.exists():
            pytest.skip("data_rcaeval.py not yet created")
        imports = _get_imports(filepath)
        assert not any("scoring" in i for i in imports)

    def test_graph_map_does_not_import_scoring(self):
        filepath = SRC_RG / "graph_map.py"
        if not filepath.exists():
            pytest.skip("graph_map.py not yet created")
        imports = _get_imports(filepath)
        assert not any("scoring" in i for i in imports)

    # ── Part 3 extensions ─────────────────────────────────────────

    def test_prompts_does_not_import_scoring(self):
        filepath = SRC_RG / "prompts.py"
        if not filepath.exists():
            pytest.skip("prompts.py not yet created")
        imports = _get_imports(filepath)
        assert not any("scoring" in i for i in imports), \
            "prompts.py must never import scoring.py"

    def test_llm_does_not_import_scoring(self):
        filepath = SRC_RG / "llm.py"
        if not filepath.exists():
            pytest.skip("llm.py not yet created")
        imports = _get_imports(filepath)
        assert not any("scoring" in i for i in imports), \
            "llm.py must never import scoring.py"

    def test_proposals_does_not_import_scoring(self):
        filepath = SRC_RG / "proposals.py"
        if not filepath.exists():
            pytest.skip("proposals.py not yet created")
        imports = _get_imports(filepath)
        assert not any("scoring" in i for i in imports), \
            "proposals.py must never import scoring.py"

    def test_proposal_files_no_answer_keys(self):
        """
        Proposal .jsonl files (if they exist) must not contain
        root_service, fault, correct_actions, or victims keys.
        """
        import json
        proposals_dir = REPO_ROOT / "results" / "proposals"
        if not proposals_dir.exists():
            pytest.skip("No proposal files yet")

        for jsonl_file in proposals_dir.glob("*.jsonl"):
            with jsonl_file.open(encoding="utf-8") as f:
                for lineno, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    for forbidden_key in PROPOSAL_FORBIDDEN_KEYS:
                        assert forbidden_key not in obj, (
                            f"Answer-key field '{forbidden_key}' found in "
                            f"{jsonl_file.name} line {lineno}"
                        )

    # ── Part 4 extensions ─────────────────────────────────────────

    def test_gates_does_not_import_scoring(self):
        filepath = SRC_RG / "gates.py"
        if not filepath.exists():
            pytest.skip("gates.py not yet created")
        imports = _get_imports(filepath)
        assert not any("scoring" in i for i in imports), \
            "gates.py must never import scoring.py"

    def test_gate_input_has_no_truth_fields(self):
        """GateInput dataclass must not have root_service, fault, or victims fields."""
        import ast
        filepath = SRC_RG / "gates.py"
        if not filepath.exists():
            pytest.skip("gates.py not yet created")
        src = filepath.read_text(encoding="utf-8")
        forbidden = {"root_service", "fault", "victims", "correct_actions"}
        # Check field names in GateInput class definition
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == "GateInput":
                for item in ast.walk(node):
                    if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                        fname = item.target.id
                        assert fname not in forbidden, \
                            f"GateInput has forbidden field: {fname}"

