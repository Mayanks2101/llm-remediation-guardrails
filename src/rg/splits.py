"""
src/rg/splits.py  — Part 1
---------------------------
Creates and loads the 30/70 dev/test split.

Rules (from implementation plan):
  - Keep all repeats of the same (system, root_service, fault_type) together.
  - Fixed random seed.
  - No group appears in both sets.
  - Saved to data/splits.csv.
"""

from __future__ import annotations

import random
from pathlib import Path

import pandas as pd

from .config import data_dir, settings


SPLITS_CSV = data_dir() / "splits.csv"


def make_splits(cases_df: pd.DataFrame, seed: int | None = None) -> pd.DataFrame:
    """
    Add a 'split' column ('dev' or 'test') to cases_df.

    Groups are (system, root_cause, fault_type).
    All cases in a group land in the same split.
    ~30% of cases go to dev, the rest to test.

    Parameters
    ----------
    cases_df : pd.DataFrame
        Must contain columns: case_id, system (or dataset), root_cause (or service),
        fault_type (or fault).
    seed : int, optional
        Overrides the settings.yaml seed.

    Returns
    -------
    pd.DataFrame with a new 'split' column.
    """
    cfg = settings()
    rng = random.Random(seed if seed is not None else cfg["random_seed"])
    dev_fraction = cfg["dev_fraction"]

    df = cases_df.copy()

    # Normalise alias column names → canonical names.
    # Only rename when the canonical name is NOT already present
    # (renaming 'dataset'→'system' when 'system' already exists
    #  would create two columns both named 'system').
    col_map = {
        "dataset": "system",
        "service": "root_cause",
        "fault": "fault_type",
    }
    safe_rename = {
        k: v for k, v in col_map.items()
        if k in df.columns and v not in df.columns
    }
    df = df.rename(columns=safe_rename)

    required = {"case_id", "system", "root_cause", "fault_type"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"cases_df is missing columns: {missing}")

    # Convert to plain Python str to avoid ArrowStringArray groupby issues
    # (PyArrow-backed columns from parquet reads break pandas groupby)
    for col in ["system", "root_cause", "fault_type", "case_id"]:
        if col in df.columns:
            df[col] = df[col].astype(str)

    # Build groups
    group_cols = ["system", "root_cause", "fault_type"]
    groups = df.groupby(group_cols)["case_id"].apply(list).reset_index()
    groups = groups.sample(frac=1, random_state=rng.randint(0, 2**31)).reset_index(drop=True)

    # Assign splits greedily until dev_fraction is reached
    total = len(df)
    dev_target = int(total * dev_fraction)
    dev_count = 0
    group_split: dict[tuple, str] = {}

    for _, row in groups.iterrows():
        key = (row["system"], row["root_cause"], row["fault_type"])
        if dev_count < dev_target:
            group_split[key] = "dev"
            dev_count += len(row["case_id"])
        else:
            group_split[key] = "test"

    df["split"] = df.apply(
        lambda r: group_split[(r["system"], r["root_cause"], r["fault_type"])], axis=1
    )
    return df


def save_splits(df: pd.DataFrame) -> Path:
    """Save splits DataFrame to data/splits.csv."""
    out = SPLITS_CSV
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return out


def load_splits() -> pd.DataFrame:
    """Load the saved splits file."""
    if not SPLITS_CSV.exists():
        raise FileNotFoundError(
            f"splits.csv not found at {SPLITS_CSV}. "
            "Run scripts/02_make_splits.py first."
        )
    return pd.read_csv(SPLITS_CSV)


def get_case_ids(split: str) -> list[str]:
    """Return case_id list for 'dev' or 'test' split."""
    df = load_splits()
    return df[df["split"] == split]["case_id"].tolist()
