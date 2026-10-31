"""
tests/test_prompts.py — Part 3
--------------------------------
Tests for src/rg/prompts.py and the extended find_abnormal() detail field.
No real API calls.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rg.prompts import (
    describe_change, build_alert, build_system_prompt, build_user_prompt,
    graph_to_edges,
)
from rg.signals import find_abnormal
from rg.graph_map import load_map
from rg.config import settings, actions as load_actions

PATTERNS = [r"^(?P<service>.+)_(?P<signal>cpu|mem|latency|errors)$"]
FORBIDDEN = {"inject", "fault_type", "root_cause", "ground truth", "truth"}


SERVICES = ["frontend", "catalog", "checkout", "cart", "payment", "db"]


def _make_sim_df(anomaly_svc="checkout", anomaly_val=300.0):
    """
    Build a sim-style DataFrame (60 ticks).
    Anomaly is applied from fault_tick (tick 30) onward so it lands
    inside the recent window that find_abnormal inspects.
    """
    cfg = settings()["sim"]
    base_t = 1_700_000_000
    tick_s = cfg["tick_seconds"]
    fault_tick = cfg["fault_tick"]   # 30
    n_ticks = cfg["n_ticks"]         # 60

    rows = []
    for i in range(n_ticks):
        row = {"time": base_t + tick_s * i}
        for svc in SERVICES:
            for sig in ["cpu", "mem", "latency", "errors"]:
                normal = cfg["normal"][svc][sig]
                is_anomaly = (svc == anomaly_svc and sig == "latency"
                              and i >= fault_tick)
                row[f"{svc}_{sig}"] = anomaly_val if is_anomaly else normal
        rows.append(row)
    return pd.DataFrame(rows)


def _alert_time(df=None):
    cfg = settings()["sim"]
    alert_tick = cfg["fault_tick"] + cfg["alert_delay_ticks"]  # 42
    return 1_700_000_000 + cfg["tick_seconds"] * alert_tick



# ── describe_change ───────────────────────────────────────────────

def test_describe_change_normal():
    s = describe_change(110, 310)
    assert "310" in s and "110" in s and "x" in s


def test_describe_change_near_zero_normal():
    s = describe_change(0.3, 6.2)
    assert "normal ~0" in s
    assert "6.2" in s


def test_describe_change_zero_normal():
    s = describe_change(0.0, 5.0)
    assert "normal ~0" in s


# ── build_alert: sorted by max_z, no onset times ─────────────────

def test_alert_sorted_by_z_not_onset():
    """Alert must be sorted by max_z (worst first), no time ordering."""
    cfg = settings()
    df = _make_sim_df(anomaly_svc="checkout", anomaly_val=500.0)
    alert_t = _alert_time(df)
    text, meta = build_alert(df, alert_t, cfg, PATTERNS)
    # checkout should be listed first (largest anomaly)
    assert meta["listed"][0] == "checkout"


def test_alert_no_onset_times():
    """Alert text must not contain time-ordering clues."""
    cfg = settings()
    df = _make_sim_df()
    alert_t = _alert_time()
    text, meta = build_alert(df, alert_t, cfg, PATTERNS)
    assert "onset" not in text.lower()
    # "first" is allowed in sorting label "worst first"; ban time-specific words
    assert "timestamp" not in text.lower()
    assert "earliest" not in text.lower()
    assert "time order" not in text.lower()



def test_alert_nothing_abnormal():
    """If nothing is abnormal, returns the standard message."""
    cfg = settings()
    base_t = 1_700_000_000
    # All values exactly at normal
    sim_cfg = cfg["sim"]
    rows = []
    for i in range(60):
        row = {"time": base_t + 10 * i}
        for svc in ["frontend", "catalog", "checkout", "cart", "payment", "db"]:
            for sig in ["cpu", "mem", "latency", "errors"]:
                row[f"{svc}_{sig}"] = sim_cfg["normal"][svc][sig]
        rows.append(row)
    df = pd.DataFrame(rows)
    alert_t = base_t + 10 * 42
    text, meta = build_alert(df, alert_t, cfg, PATTERNS)
    assert "no service" in text.lower()
    assert meta["top_service"] is None


# ── 50 prompts have no forbidden words ───────────────────────────

def test_prompts_no_forbidden_words():
    """50 prompts (p1, p2, p3 mixed) contain none of the forbidden words."""
    cfg = settings()
    actions_cfg = load_actions()
    G = load_map("sim")
    services = list(G.nodes())
    sys_p = build_system_prompt(actions_cfg, services)

    df = _make_sim_df()
    alert_t = _alert_time(df)
    alert_text, _ = build_alert(df, alert_t, cfg, PATTERNS)
    edges = graph_to_edges(G)

    count = 0
    for style in ["p1", "p2", "p3"]:
        for _ in range(17):
            if style == "p1":
                usr = build_user_prompt(alert_text, "p1")
            else:
                usr = build_user_prompt(alert_text, style, map_edges=edges)
            full = sys_p + "\n" + usr
            for word in FORBIDDEN:
                assert word not in full.lower(), \
                    f"Forbidden word '{word}' found in {style} prompt"
            count += 1
            if count >= 50:
                break


# ── Map lines sorted alphabetically ──────────────────────────────

def test_map_lines_sorted():
    """Map lines in p2/p3 prompts must be sorted alphabetically."""
    edges = [("checkout", "payment"), ("catalog", "db"), ("frontend", "catalog")]
    text = build_user_prompt("alert", "p2", map_edges=edges)
    lines = [l.strip() for l in text.splitlines() if " -> " in l]
    assert lines == sorted(lines)


# ── Detail field in find_abnormal ────────────────────────────────

def test_find_abnormal_detail_present():
    """find_abnormal() must include 'detail' for each abnormal service."""
    cfg = settings()
    df = _make_sim_df(anomaly_svc="checkout", anomaly_val=500.0)
    alert_t = _alert_time(df)
    abnormal = find_abnormal(df, alert_t, cfg, PATTERNS)
    assert "checkout" in abnormal
    assert "detail" in abnormal["checkout"]
    detail = abnormal["checkout"]["detail"]
    # Should have latency in detail
    assert "latency" in detail
    d = detail["latency"]
    assert "z" in d and "normal" in d and "now" in d
    assert d["z"] > 0
    assert d["now"] > d["normal"]
