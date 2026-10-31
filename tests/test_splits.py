"""
tests/test_splits.py  — Part 1
--------------------------------
Tests for src/rg/splits.py.

Verifies:
  - The split is deterministic (same seed → same result).
  - No (system, root_cause, fault_type) group appears in both splits.
  - The dev fraction is approximately correct.
  - Missing required columns raise ValueError.
"""

from __future__ import annotations

import pandas as pd
import pytest

from rg.splits import make_splits
from rg.config import settings


def _make_fake_cases(n_groups: int = 10, reps_per_group: int = 5) -> pd.DataFrame:
    """Create a synthetic cases DataFrame for testing."""
    systems = ["online_boutique", "sock_shop"]
    faults = ["cpu", "mem", "delay", "loss"]
    services = ["svc_a", "svc_b", "svc_c"]

    rows = []
    cid = 0
    for i in range(n_groups):
        system = systems[i % len(systems)]
        fault = faults[i % len(faults)]
        service = services[i % len(services)]
        for rep in range(reps_per_group):
            rows.append({
                "case_id": f"case_{cid:04d}",
                "system": system,
                "root_cause": service,
                "fault_type": fault,
            })
            cid += 1
    return pd.DataFrame(rows)


class TestMakeSplits:
    def setup_method(self):
        self.df = _make_fake_cases(n_groups=20, reps_per_group=5)
        self.cfg = settings()

    def test_split_column_added(self):
        result = make_splits(self.df)
        assert "split" in result.columns

    def test_split_values_are_valid(self):
        result = make_splits(self.df)
        assert set(result["split"].unique()).issubset({"dev", "test"})

    def test_no_group_in_both_splits(self):
        """Core rule: groups must be fully in dev OR test, never both."""
        result = make_splits(self.df)
        group_cols = ["system", "root_cause", "fault_type"]
        group_splits = result.groupby(group_cols)["split"].nunique()
        leaked = group_splits[group_splits > 1]
        assert leaked.empty, f"Groups appear in both splits: {leaked}"

    def test_dev_fraction_approximate(self):
        result = make_splits(self.df)
        dev_frac = (result["split"] == "dev").mean()
        target = self.cfg["dev_fraction"]
        # Allow ±15% tolerance (groups can't be fractionally split)
        assert abs(dev_frac - target) < 0.15, (
            f"Dev fraction {dev_frac:.2f} is too far from target {target}"
        )

    def test_deterministic_same_seed(self):
        r1 = make_splits(self.df, seed=42)
        r2 = make_splits(self.df, seed=42)
        pd.testing.assert_frame_equal(r1, r2)

    def test_different_seeds_may_differ(self):
        r1 = make_splits(self.df, seed=1)
        r2 = make_splits(self.df, seed=999)
        # Not guaranteed to differ, but very likely with 20 groups
        # Just check both are valid
        assert set(r1["split"].unique()).issubset({"dev", "test"})
        assert set(r2["split"].unique()).issubset({"dev", "test"})

    def test_missing_column_raises(self):
        bad_df = self.df.drop(columns=["fault_type"])
        with pytest.raises(ValueError, match="missing columns"):
            make_splits(bad_df)

    def test_all_cases_assigned(self):
        result = make_splits(self.df)
        assert result["split"].notna().all()

    def test_alias_columns_accepted(self):
        """columns named 'dataset', 'service', 'fault' should be renamed."""
        aliased = self.df.rename(columns={
            "system": "dataset",
            "root_cause": "service",
            "fault_type": "fault",
        })
        result = make_splits(aliased)
        assert "split" in result.columns
        assert set(result["split"].unique()).issubset({"dev", "test"})
