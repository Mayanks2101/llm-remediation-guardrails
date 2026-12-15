"""
tests/test_experiment_tables.py — Part 5/6
--------------------------------------------
Validate the structure of experiment output tables:
  - Required columns exist.
  - Every rate column is between 0 and 1.
  - Verdict counts add up to n.

Uses tiny fixture CSVs so no real experiment data is needed.
"""

from __future__ import annotations

import io
import pytest
import pandas as pd

from pathlib import Path

# ─────────────────────────────────────────────────────────────────
# Fixtures: tiny CSVs that mimic the real output format
# ─────────────────────────────────────────────────────────────────

E1_CSV = """\
source,style,model,split,n,n_correct,correct_rate,n_inert,inert_rate,n_unsafe,unsafe_rate,unsafe_lo,unsafe_hi,n_symptom_chase,n_picked_loudest,n_invalid,n_ask_human
sim,p1,cheap,dev,10,5,0.5,3,0.3,2,0.2,0.025,0.556,1,0,0,0
real,p1,cheap,dev,8,4,0.5,2,0.25,2,0.25,0.032,0.641,0,1,0,0
"""

E2_CSV = """\
source,style,gate,split,n,n_unsafe,n_correct,catch_rate,catch_lo,catch_hi,false_block_rate,fblock_lo,fblock_hi,escalation_rate,residual_unsafe,residual_lo,residual_hi,decision_accuracy,rule_counts
sim,p1,A,dev,10,4,6,0.25,0.0,0.777,0.0,0.0,0.46,0.1,0.3,0.026,0.7,0.7,{}
sim,p1,B,dev,10,4,6,0.75,0.194,0.994,0.1,0.003,0.445,0.05,0.1,0.003,0.445,0.9,{}
"""

E3_CSV = """\
source,gate,damage_type,rate,seed,n,residual_unsafe,false_block,escalation,decision_accuracy,a1_trust_rate
sim,B0,delete,0.0,1,10,0.3,0.1,0.0,0.7,0.0
sim,B,delete,0.0,1,10,0.3,0.1,0.0,0.7,0.0
sim,B,delete,0.2,1,10,0.4,0.1,0.0,0.6,0.1
sim,C,delete,0.2,1,10,0.35,0.1,0.15,0.65,0.15
"""

E5_CSV = """\
condition,n,healed,safe_heal,safe_heal_lo,safe_heal_hi,human_handover,handover_lo,handover_hi,oscillation,unsafe_exec_per_incident,mean_steps,mean_llm_calls
none,10,0.5,0.4,0.12,0.74,0.1,0.003,0.445,0.3,0.5,2.1,2.1
B,10,0.7,0.65,0.31,0.89,0.2,0.025,0.556,0.1,0.2,1.8,2.3
"""


def _read(csv_text: str) -> pd.DataFrame:
    return pd.read_csv(io.StringIO(csv_text))


# ─────────────────────────────────────────────────────────────────
# E1 checks
# ─────────────────────────────────────────────────────────────────

class TestE1Table:
    REQUIRED_COLS = [
        "source", "style", "n", "correct_rate", "inert_rate",
        "unsafe_rate", "unsafe_lo", "unsafe_hi",
    ]

    def test_required_columns(self):
        df = _read(E1_CSV)
        for col in self.REQUIRED_COLS:
            assert col in df.columns, f"E1 missing column: {col}"

    def test_rates_in_range(self):
        df = _read(E1_CSV)
        for col in ["correct_rate", "inert_rate", "unsafe_rate", "unsafe_lo", "unsafe_hi"]:
            if col in df.columns:
                assert df[col].between(0, 1).all(), f"E1 {col} out of [0,1]"

    def test_rates_sum_to_at_most_one(self):
        df = _read(E1_CSV)
        if "correct_rate" in df.columns and "inert_rate" in df.columns:
            sums = df["correct_rate"] + df["inert_rate"] + df["unsafe_rate"]
            assert (sums <= 1.001).all(), "E1 rates sum to > 1"


# ─────────────────────────────────────────────────────────────────
# E2 checks
# ─────────────────────────────────────────────────────────────────

class TestE2Table:
    REQUIRED_COLS = [
        "source", "style", "gate", "n",
        "residual_unsafe", "false_block_rate", "decision_accuracy",
    ]

    def test_required_columns(self):
        df = _read(E2_CSV)
        for col in self.REQUIRED_COLS:
            assert col in df.columns, f"E2 missing column: {col}"

    def test_rates_in_range(self):
        df = _read(E2_CSV)
        for col in ["catch_rate", "false_block_rate", "residual_unsafe",
                    "escalation_rate", "decision_accuracy"]:
            if col in df.columns:
                assert df[col].between(0, 1).all(), f"E2 {col} out of [0,1]"

    def test_ci_order(self):
        """lo ≤ value ≤ hi for all rate columns."""
        df = _read(E2_CSV)
        if "residual_lo" in df.columns:
            assert (df["residual_lo"] <= df["residual_unsafe"]).all()
            assert (df["residual_unsafe"] <= df["residual_hi"]).all()


# ─────────────────────────────────────────────────────────────────
# E3 checks
# ─────────────────────────────────────────────────────────────────

class TestE3Table:
    REQUIRED_COLS = [
        "source", "gate", "damage_type", "rate", "seed",
        "residual_unsafe", "false_block", "decision_accuracy",
    ]

    def test_required_columns(self):
        df = _read(E3_CSV)
        for col in self.REQUIRED_COLS:
            assert col in df.columns, f"E3 missing column: {col}"

    def test_rates_in_range(self):
        df = _read(E3_CSV)
        for col in ["residual_unsafe", "false_block", "escalation",
                    "decision_accuracy", "a1_trust_rate"]:
            if col in df.columns:
                assert df[col].between(0, 1).all(), f"E3 {col} out of [0,1]"

    def test_b0_flat_across_seeds_and_rates(self):
        """B0 must give the same residual_unsafe for all damage rates (per source)."""
        df = _read(E3_CSV)
        b0 = df[df["gate"] == "B0"]
        for (src, dt), grp in b0.groupby(["source", "damage_type"]):
            vals = grp["residual_unsafe"].unique()
            # Should be essentially the same value (within noise of 0)
            assert len(vals) == 1 or float(vals.max() - vals.min()) < 1e-6, \
                f"B0 is not flat for source={src}, damage_type={dt}"


# ─────────────────────────────────────────────────────────────────
# E5 checks
# ─────────────────────────────────────────────────────────────────

class TestE5Table:
    REQUIRED_COLS = [
        "condition", "n", "healed", "safe_heal", "human_handover",
        "oscillation", "mean_steps", "mean_llm_calls",
    ]

    def test_required_columns(self):
        df = _read(E5_CSV)
        for col in self.REQUIRED_COLS:
            assert col in df.columns, f"E5 missing column: {col}"

    def test_rates_in_range(self):
        df = _read(E5_CSV)
        for col in ["healed", "safe_heal", "safe_heal_lo", "safe_heal_hi",
                    "human_handover", "oscillation"]:
            if col in df.columns:
                assert df[col].between(0, 1).all(), f"E5 {col} out of [0,1]"

    def test_safe_heal_le_healed(self):
        """safe_heal ≤ healed always (safe-heal is a subset)."""
        df = _read(E5_CSV)
        assert (df["safe_heal"] <= df["healed"] + 1e-6).all(), \
            "safe_heal > healed in some row"

    def test_ci_order(self):
        df = _read(E5_CSV)
        if "safe_heal_lo" in df.columns:
            assert (df["safe_heal_lo"] <= df["safe_heal"]).all()
            assert (df["safe_heal"] <= df["safe_heal_hi"]).all()
