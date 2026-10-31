#!/usr/bin/env python3
"""
scripts/02_make_splits.py  — Part 1, Sunday
---------------------------------------------
Reads cases.parquet, applies the 30/70 dev/test split,
and saves data/splits.csv.

Uses actual RCAEval column names:
  case, suite, system, root_cause_service, fault

Run from the repo root:
    python scripts/02_make_splits.py
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from rg.config import data_dir, settings
from rg.data_rcaeval import EXCLUDED_FAULTS

import pandas as pd


def main() -> None:
    print("=" * 60)
    print("02_make_splits.py — create 30/70 dev/test split")
    print("=" * 60)

    cfg = settings()
    rcaeval_dir = data_dir() / "rcaeval"

    # Load index
    parquet_path = rcaeval_dir / "cases.parquet"
    if not parquet_path.exists():
        print(f"✗ cases.parquet not found at {parquet_path}")
        print("  Run scripts/01_download_data.py first.")
        sys.exit(1)

    df = pd.read_parquet(parquet_path)
    print(f"Loaded {len(df)} cases from cases.parquet")

    # Filter: RE1, OB+SS only, exclude unwanted faults
    df_ours = df[
        (df["suite"] == "RE1") &
        (df["system"].isin(["ob", "ss"])) &
        (~df["fault"].isin(EXCLUDED_FAULTS))
    ].copy()
    print(f"Filtered to RE1 OB+SS (excl. disk/socket): {len(df_ours)} cases")

    if len(df_ours) == 0:
        print("✗ No cases after filtering. Check your data.")
        sys.exit(1)

    # Rename to canonical names used throughout the codebase
    df_ours = df_ours.rename(columns={
        "case": "case_id",
        "system": "system_short",
        "system_name": "system",
        "root_cause_service": "root_cause",
        "fault": "fault_type",
    })

    # Import after path setup
    from rg.splits import make_splits, save_splits

    df_split = make_splits(df_ours, seed=cfg["random_seed"])

    dev_n = (df_split["split"] == "dev").sum()
    test_n = (df_split["split"] == "test").sum()
    print(f"\nSplit: dev={dev_n} ({dev_n/len(df_split)*100:.0f}%), "
          f"test={test_n} ({test_n/len(df_split)*100:.0f}%)")

    # Verify: no group in both splits
    group_cols = ["system", "root_cause", "fault_type"]
    group_splits = df_split.groupby(group_cols)["split"].nunique()
    leaked = group_splits[group_splits > 1]
    if not leaked.empty:
        print(f"✗ LEAK DETECTED — groups in both splits:\n{leaked}")
        sys.exit(1)
    print("✓ No group appears in both dev and test.")

    out_path = save_splits(df_split)
    print(f"✓ Saved to {out_path}")

    print("\nSplit by fault type:")
    print(df_split.groupby(["fault_type", "split"]).size().unstack(fill_value=0).to_string())

    print("\n✓ 02_make_splits.py complete.")


if __name__ == "__main__":
    main()
