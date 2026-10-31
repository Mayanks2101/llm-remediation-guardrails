"""
tests/test_signals.py — Part 2
--------------------------------
Tests for find_abnormal() in src/rg/signals.py.
Run with: pytest tests/test_signals.py -q
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rg.signals import find_abnormal, parse_columns
from rg.config import settings

PATTERNS = [r"^(?P<service>.+)_(?P<signal>cpu|mem|latency|errors)$"]


def _make_df(n_baseline: int, n_recent: int, col_values_recent, col_name: str = "svc_cpu",
             baseline_value: float = 30.0, base_time: float = 1_700_000_000) -> pd.DataFrame:
    """
    Utility: build a minimal DataFrame with one metric column.
    baseline_value is constant. col_values_recent is the array for recent window.
    """
    n = n_baseline + n_recent
    times = [base_time + 10 * i for i in range(n)]
    values = [baseline_value] * n_baseline + list(col_values_recent)
    return pd.DataFrame({"time": times, col_name: values})


def _alert_time(df: pd.DataFrame) -> float:
    return float(df["time"].max())


# ── Test 1: 5-sigma step is detected, onset within 1 sample ──────

def test_5sigma_step_detected():
    """A 5-sigma step up in one column is detected."""
    cfg = settings()
    baseline_val = 30.0
    sigma = 2.0  # noise std for cpu
    step = 5 * sigma  # well above z_thr=4
    n_baseline = 48
    n_recent = 12
    recent_vals = [baseline_val + step] * n_recent

    df = _make_df(n_baseline, n_recent, recent_vals,
                  col_name="svc_cpu", baseline_value=baseline_val)
    alert_t = _alert_time(df)
    abnormal = find_abnormal(df, alert_t, cfg, PATTERNS)

    assert "svc" in abnormal, "Expected 'svc' to be detected as abnormal"
    # Onset should be within 1 sample of the first recent point
    first_recent_time = df["time"].iloc[n_baseline]
    onset = abnormal["svc"]["onset_time"]
    assert onset <= first_recent_time + 10, \
        f"Onset {onset} is more than 1 sample after step start {first_recent_time}"


# ── Test 2: Noise-only data — < 1% false positives ───────────────

def test_noise_only_false_positive_rate():
    """
    On 1,000 seeded noise-only windows, fewer than 1% of columns are flagged.
    """
    cfg = settings()
    rng = np.random.default_rng(42)
    n_baseline = 48
    n_recent = 12
    n_trials = 1000
    false_positives = 0

    for _ in range(n_trials):
        baseline_vals = rng.normal(30.0, 2.0, n_baseline)
        recent_vals   = rng.normal(30.0, 2.0, n_recent)
        df = _make_df(n_baseline, n_recent, recent_vals,
                      col_name="svc_cpu", baseline_value=0.0)
        # Overwrite with actual array
        df["svc_cpu"] = list(baseline_vals) + list(recent_vals)
        alert_t = _alert_time(df)
        abnormal = find_abnormal(df, alert_t, cfg, PATTERNS)
        if "svc" in abnormal:
            false_positives += 1

    fpr = false_positives / n_trials
    assert fpr < 0.01, f"False positive rate {fpr:.3%} >= 1%"


# ── Test 3: A drop is NOT flagged ────────────────────────────────

def test_drop_not_flagged():
    """A 5-sigma drop (decrease) must not be flagged."""
    cfg = settings()
    baseline_val = 100.0
    sigma = 5.0
    drop = -5 * sigma  # large negative step
    n_baseline = 48
    n_recent = 12
    recent_vals = [baseline_val + drop] * n_recent

    df = _make_df(n_baseline, n_recent, recent_vals,
                  col_name="svc_latency", baseline_value=baseline_val)
    alert_t = _alert_time(df)
    abnormal = find_abnormal(df, alert_t, cfg, PATTERNS)

    assert "svc" not in abnormal, \
        "A drop should not be flagged as abnormal"


# ── Test 4: Short spike (2 of 12 recent) is NOT flagged ──────────

def test_short_spike_not_flagged():
    """
    A spike lasting only 2 of the 12 recent points is NOT flagged.
    frac_thr = 0.6, so 2/12 = 0.167 < 0.6.
    """
    cfg = settings()
    baseline_val = 30.0
    big_z = 6 * 2.0  # very large, but only 2 points
    n_baseline = 48
    n_recent = 12
    recent_vals = [baseline_val + big_z if i < 2 else baseline_val
                   for i in range(n_recent)]

    df = _make_df(n_baseline, n_recent, recent_vals,
                  col_name="svc_errors", baseline_value=baseline_val)
    alert_t = _alert_time(df)
    abnormal = find_abnormal(df, alert_t, cfg, PATTERNS)

    assert "svc" not in abnormal, \
        "A spike in only 2/12 recent points should not be flagged"


# ── Test 5: Constant column does not crash ────────────────────────

def test_constant_column_no_crash():
    """A column with identical values in baseline must not raise ZeroDivisionError."""
    cfg = settings()
    n_baseline = 48
    n_recent = 12
    constant_val = 50.0
    recent_vals = [constant_val] * n_recent

    df = _make_df(n_baseline, n_recent, recent_vals,
                  col_name="svc_mem", baseline_value=constant_val)
    alert_t = _alert_time(df)
    # Must not raise
    abnormal = find_abnormal(df, alert_t, cfg, PATTERNS)
    # Constant column should not be flagged (z≈0)
    assert "svc" not in abnormal


# ── parse_columns tests ───────────────────────────────────────────

def test_parse_columns_basic():
    cols = ["frontend_cpu", "frontend_latency", "db_errors", "time", "unknown_xyz"]
    result = parse_columns(cols, PATTERNS)
    assert result["frontend_cpu"] == ("frontend", "cpu")
    assert result["frontend_latency"] == ("frontend", "latency")
    assert result["db_errors"] == ("db", "errors")
    assert "time" not in result
    assert "unknown_xyz" not in result
