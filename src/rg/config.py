"""
src/rg/config.py
----------------
Central loader for all YAML config files.
All other modules import from here — never load YAML directly.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

# Root of the repo (two levels up from this file: src/rg/ -> src/ -> remedy-gate/)
REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _load_yaml(rel_path: str) -> dict[str, Any]:
    """Load a YAML file relative to the repo root."""
    full = REPO_ROOT / rel_path
    with full.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@lru_cache(maxsize=None)
def settings() -> dict[str, Any]:
    return _load_yaml("configs/settings.yaml")


@lru_cache(maxsize=None)
def signals() -> dict[str, Any]:
    return _load_yaml("configs/signals.yaml")


@lru_cache(maxsize=None)
def actions() -> dict[str, Any]:
    return _load_yaml("configs/actions.yaml")


@lru_cache(maxsize=None)
def models_cfg() -> dict[str, Any]:
    return _load_yaml("configs/models.yaml")


@lru_cache(maxsize=None)
def gates_cfg() -> dict[str, Any]:
    return _load_yaml("configs/gates.yaml")


def data_dir() -> Path:
    return REPO_ROOT / "data"


def results_dir() -> Path:
    return REPO_ROOT / "results"


def maps_dir() -> Path:
    return REPO_ROOT / "maps"
