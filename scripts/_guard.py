"""
scripts/_guard.py — Part 5
----------------------------
Pre-registration guard.

require_prereg(cfg_paths, allow_test) checks:
  1. The git tag `prereg-v1` exists.
  2. The live config checksums match those stored in notes/prereg.md.
  3. --allow-test flag was passed.

Raises SystemExit with a clear message on any failure.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PREREG_FILE = REPO_ROOT / "notes" / "prereg.md"
REQUIRED_TAG = "prereg-v1"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_tags() -> set[str]:
    """Return all git tags in the repo."""
    try:
        result = subprocess.run(
            ["git", "tag"],
            capture_output=True, text=True, cwd=REPO_ROOT
        )
        return set(result.stdout.strip().splitlines())
    except FileNotFoundError:
        return set()


def _read_prereg_checksums() -> dict[str, str]:
    """
    Parse checksums from notes/prereg.md.
    Looks for lines like:
      | `gates.yaml` SHA-256 | abc123... |
    """
    if not PREREG_FILE.exists():
        return {}
    checksums = {}
    text = PREREG_FILE.read_text(encoding="utf-8")
    # Match table rows with SHA-256 values (40+ hex chars)
    pattern = re.compile(
        r"\|\s*`([^`]+)`\s+SHA-256\s*\|\s*([0-9a-fA-F]{40,})\s*\|"
    )
    for m in pattern.finditer(text):
        checksums[m.group(1)] = m.group(2).lower()
    return checksums


def require_prereg(
    cfg_paths: list[str] | None = None,
    allow_test: bool = False,
) -> None:
    """
    Call this at the top of any test-split experiment script.

    Parameters
    ----------
    cfg_paths  : list of paths (relative to repo root) whose checksums to verify.
                 Defaults to ["configs/gates.yaml", "data/splits.csv",
                 "data/splits_sim.csv"].
    allow_test : must be True (passed via --allow-test CLI flag).
    """
    if cfg_paths is None:
        cfg_paths = ["configs/gates.yaml", "data/splits.csv", "data/splits_sim.csv"]

    errors: list[str] = []

    # 1. Tag check
    tags = _git_tags()
    if REQUIRED_TAG not in tags:
        errors.append(
            f"Git tag '{REQUIRED_TAG}' not found. "
            f"Create it with: git tag {REQUIRED_TAG} && git push --tags"
        )

    # 2. --allow-test flag
    if not allow_test:
        errors.append(
            "Missing --allow-test flag. "
            "The test split is locked until you explicitly pass --allow-test."
        )

    # 3. Config checksum verification
    prereg_checksums = _read_prereg_checksums()
    if prereg_checksums:
        for rel_path in cfg_paths:
            full = REPO_ROOT / rel_path
            if not full.exists():
                continue  # skip missing files (e.g. splits not yet created)
            filename = Path(rel_path).name
            stored = prereg_checksums.get(filename)
            if stored is None:
                continue  # not recorded yet → skip
            live = _sha256(full)
            if live != stored:
                errors.append(
                    f"Config changed since pre-registration!\n"
                    f"  File   : {rel_path}\n"
                    f"  Stored : {stored}\n"
                    f"  Live   : {live}\n"
                    f"Log this in notes/deviations.md before proceeding."
                )

    if errors:
        print("\n" + "=" * 60)
        print("PRE-REGISTRATION GUARD FAILED")
        print("=" * 60)
        for err in errors:
            print(f"\n  ✗ {err}")
        print("\nFix the issues above before running test-split experiments.\n")
        sys.exit(1)

    print(f"[Guard] Pre-registration check passed (tag={REQUIRED_TAG}).")
