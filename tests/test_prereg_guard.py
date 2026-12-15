"""
tests/test_prereg_guard.py — Part 5
--------------------------------------
Unit tests for the pre-registration guard in scripts/_guard.py.

Tests:
  1. No tag → refuses
  2. Changed config → refuses
  3. Missing --allow-test flag → refuses
  4. All correct → passes
"""

from __future__ import annotations

import hashlib
import sys
import textwrap
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Add scripts/ to path so we can import _guard
SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import _guard


# ─────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────

def _make_sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@pytest.fixture
def tmp_cfg(tmp_path):
    """Write a temporary gates.yaml and return its path."""
    cfg = tmp_path / "gates.yaml"
    cfg.write_text("top_k: 2\n")
    return cfg


@pytest.fixture
def tmp_prereg(tmp_path, tmp_cfg):
    """Write a fake prereg.md with the correct checksum for tmp_cfg."""
    checksum = _make_sha256("top_k: 2\n")
    content = textwrap.dedent(f"""
        # Pre-Registration
        | `gates.yaml` SHA-256 | {checksum} |
    """)
    p = tmp_path / "prereg.md"
    p.write_text(content)
    return p


# ─────────────────────────────────────────────────────────────────
# 1. No git tag → refuses
# ─────────────────────────────────────────────────────────────────

def test_no_tag_refuses(tmp_cfg, tmp_prereg, monkeypatch):
    monkeypatch.setattr(_guard, "_git_tags", lambda: set())
    monkeypatch.setattr(_guard, "PREREG_FILE", tmp_prereg)

    with pytest.raises(SystemExit):
        _guard.require_prereg(
            cfg_paths=[],
            allow_test=True,
        )


# ─────────────────────────────────────────────────────────────────
# 2. Changed config → refuses
# ─────────────────────────────────────────────────────────────────

def test_changed_config_refuses(tmp_path, tmp_prereg, monkeypatch):
    monkeypatch.setattr(_guard, "_git_tags", lambda: {"prereg-v1"})
    monkeypatch.setattr(_guard, "PREREG_FILE", tmp_prereg)
    monkeypatch.setattr(_guard, "REPO_ROOT", tmp_path)

    # Write a different gates.yaml (checksum won't match)
    changed = tmp_path / "configs" / "gates.yaml"
    changed.parent.mkdir(parents=True, exist_ok=True)
    changed.write_text("top_k: 99\n")  # ← different from what's in prereg

    with pytest.raises(SystemExit):
        _guard.require_prereg(
            cfg_paths=["configs/gates.yaml"],
            allow_test=True,
        )


# ─────────────────────────────────────────────────────────────────
# 3. Missing --allow-test → refuses
# ─────────────────────────────────────────────────────────────────

def test_missing_allow_test_refuses(tmp_cfg, tmp_prereg, monkeypatch):
    monkeypatch.setattr(_guard, "_git_tags", lambda: {"prereg-v1"})
    monkeypatch.setattr(_guard, "PREREG_FILE", tmp_prereg)

    with pytest.raises(SystemExit):
        _guard.require_prereg(
            cfg_paths=[],
            allow_test=False,   # ← missing flag
        )


# ─────────────────────────────────────────────────────────────────
# 4. All correct → passes (no exception)
# ─────────────────────────────────────────────────────────────────

def test_all_correct_passes(tmp_path, tmp_prereg, monkeypatch):
    monkeypatch.setattr(_guard, "_git_tags", lambda: {"prereg-v1"})
    monkeypatch.setattr(_guard, "PREREG_FILE", tmp_prereg)
    monkeypatch.setattr(_guard, "REPO_ROOT", tmp_path)

    # Write the SAME gates.yaml as the one we checksummed in prereg
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "gates.yaml").write_text("top_k: 2\n")

    # Should NOT raise
    _guard.require_prereg(
        cfg_paths=["configs/gates.yaml"],
        allow_test=True,
    )
