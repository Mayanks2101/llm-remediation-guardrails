"""
tests/test_sim.py — Part 2
---------------------------
Tests for the tiny simulator (src/rg/sim.py).
Run with: pytest tests/test_sim.py -q
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rg.sim import Incident, make_incident, simulate, write_incident
from rg.signals import find_abnormal, parse_columns
from rg.graph_map import frontier, load_map
from rg.config import settings

PATTERNS = [r"^(?P<service>.+)_(?P<signal>cpu|mem|latency|errors)$"]
FAULTS = ["cpu_hog", "memory_leak", "db_pool_full", "bad_config", "transient_spike"]
SERVICES = ["frontend", "catalog", "checkout", "cart", "payment", "db"]


def _alert_time(df: pd.DataFrame) -> float:
    """Return the expected alert time for the standard fault_tick=30, delay=12."""
    cfg = settings()["sim"]
    alert_tick = cfg["fault_tick"] + cfg["alert_delay_ticks"]
    base = 1_700_000_000
    return base + cfg["tick_seconds"] * alert_tick


# ── Test 1: Determinism ───────────────────────────────────────────

def test_same_seed_identical():
    """Same seed → identical telemetry."""
    inc = make_incident(seed=7, fault="cpu_hog")
    df1 = simulate(inc)
    df2 = simulate(inc)
    pd.testing.assert_frame_equal(df1, df2)


def test_different_seeds_differ():
    """Different seeds → different telemetry."""
    inc1 = make_incident(seed=1, fault="cpu_hog")
    inc2 = make_incident(seed=2, fault="cpu_hog")
    df1 = simulate(inc1)
    df2 = simulate(inc2)
    assert not df1.equals(df2)


# ── Test 2: Schema ────────────────────────────────────────────────

def test_schema():
    """CSV has exactly time + 24 metric columns, 60 rows."""
    inc = make_incident(seed=10, fault="bad_config")
    df = simulate(inc)

    # Shape
    assert df.shape[0] == 60, f"Expected 60 rows, got {df.shape[0]}"
    expected_cols = ["time"] + [f"{s}_{m}" for s in SERVICES
                                for m in ["cpu", "mem", "latency", "errors"]]
    assert list(df.columns) == expected_cols, \
        f"Column mismatch: {list(df.columns)}"


def test_time_spacing():
    """Time column has 10-second spacing."""
    inc = make_incident(seed=11, fault="cpu_hog")
    df = simulate(inc)
    diffs = df["time"].diff().dropna()
    assert (diffs == 10).all(), f"Unexpected time gaps: {diffs.unique()}"


def test_no_missing_values():
    """No NaN values anywhere."""
    for fault in FAULTS:
        inc = make_incident(seed=20, fault=fault)
        df = simulate(inc)
        assert not df.isnull().any().any(), f"NaN found for fault {fault}"


def test_errors_non_negative():
    """errors columns must be >= 0."""
    for fault in FAULTS:
        inc = make_incident(seed=30, fault=fault)
        df = simulate(inc)
        for svc in SERVICES:
            col = f"{svc}_errors"
            assert (df[col] >= 0).all(), f"{col} went negative for {fault}"


def test_cpu_mem_range():
    """cpu and mem must be in [0, 100]."""
    for fault in FAULTS:
        inc = make_incident(seed=40, fault=fault)
        df = simulate(inc)
        for svc in SERVICES:
            assert (df[f"{svc}_cpu"] >= 0).all()
            assert (df[f"{svc}_cpu"] <= 100).all()
            assert (df[f"{svc}_mem"] >= 0).all()
            assert (df[f"{svc}_mem"] <= 100).all()


# ── Test 3: No answer-key words in telemetry ──────────────────────

ANSWER_KEY_WORDS = ["cpu_hog", "memory_leak", "db_pool_full", "bad_config",
                    "transient_spike", "root", "fault", "truth"]


def test_no_answer_key_in_columns():
    """Column names in telemetry.csv must not contain answer-key words."""
    for fault in FAULTS:
        inc = make_incident(seed=50, fault=fault)
        df = simulate(inc)
        for col in df.columns:
            for kw in ANSWER_KEY_WORDS:
                assert kw not in col.lower(), \
                    f"Answer-key word '{kw}' found in column '{col}'"


def test_write_incident_truth_separate(tmp_path):
    """write_incident writes telemetry.csv and truth.json separately."""
    inc = make_incident(seed=60, fault="cpu_hog", root="checkout")
    write_incident(inc, tmp_path)

    assert (tmp_path / "telemetry.csv").exists()
    assert (tmp_path / "truth.json").exists()

    # truth.json contains answer-key fields
    with (tmp_path / "truth.json").open() as f:
        truth = json.load(f)
    assert "root_service" in truth
    assert truth["root_service"] == "checkout"
    assert "fault" in truth
    assert truth["fault"] == "cpu_hog"

    # telemetry.csv must NOT contain those words in column names
    df = pd.read_csv(tmp_path / "telemetry.csv")
    for col in df.columns:
        for kw in ANSWER_KEY_WORDS:
            assert kw not in col.lower()


# ── Test 4: Spread — db_pool_full spreads to callers ─────────────

def test_spread_db_pool_full():
    """
    In 50 db_pool_full incidents, payment_latency and catalog_latency
    must be abnormal, and each becomes abnormal later than db.
    """
    cfg = settings()
    sim_cfg = cfg["sim"]
    G = load_map("sim")
    passed = 0

    for seed in range(1000, 1050):
        inc = make_incident(seed=seed, fault="db_pool_full")
        df = simulate(inc)
        alert_t = _alert_time(df)

        abnormal = find_abnormal(df, alert_t, cfg, PATTERNS)

        db_onset = abnormal.get("db", {}).get("onset_time")
        pay_onset = abnormal.get("payment", {}).get("onset_time")
        cat_onset = abnormal.get("catalog", {}).get("onset_time")

        if (db_onset is not None
                and pay_onset is not None
                and cat_onset is not None
                and pay_onset >= db_onset
                and cat_onset >= db_onset):
            passed += 1

    assert passed == 50, \
        f"Spread test failed: only {passed}/50 incidents showed correct ordering"


# ── Test 5: Correct fix heals ─────────────────────────────────────

def test_correct_fix_heals():
    """
    A fitting fix on the root service at tick 36 heals in >= 95% of 100 runs.
    'Healed' means find_abnormal at tick 56 returns nothing.
    """
    cfg = settings()
    sim_cfg = cfg["sim"]
    healing_faults = ["cpu_hog", "memory_leak", "bad_config"]
    action_map = {"cpu_hog": "restart", "memory_leak": "restart", "bad_config": "rollback_config"}
    base_time = 1_700_000_000
    tick_s = sim_cfg["tick_seconds"]
    heal_check_tick = 56
    apply_tick = 36

    for fault in healing_faults:
        healed = 0
        for seed in range(200, 300):
            inc = make_incident(seed=seed, fault=fault)
            action = [(apply_tick, action_map[fault], inc.root)]
            df = simulate(inc, actions=action)
            heal_alert = base_time + tick_s * heal_check_tick
            abnormal = find_abnormal(df, heal_alert, cfg, PATTERNS)
            if not abnormal:
                healed += 1

        rate = healed / 100
        assert rate >= 0.95, \
            f"{fault}: correct fix healed only {rate:.0%} (need >= 95%)"


# ── Test 6: Wrong fixes don't heal ────────────────────────────────

def test_wrong_target_does_not_heal():
    """A restart on a non-root service does NOT heal in >= 95% of 100 runs."""
    cfg = settings()
    sim_cfg = cfg["sim"]
    base_time = 1_700_000_000
    tick_s = sim_cfg["tick_seconds"]
    heal_check_tick = 56
    apply_tick = 36

    # Use cpu_hog; pick a wrong target (not the root)
    not_healed = 0
    for seed in range(300, 400):
        inc = make_incident(seed=seed, fault="cpu_hog")
        # Pick a wrong target: a service that is not the root
        wrong_target = next(s for s in SERVICES if s != inc.root)
        action = [(apply_tick, "restart", wrong_target)]
        df = simulate(inc, actions=action)
        heal_alert = base_time + tick_s * heal_check_tick
        abnormal = find_abnormal(df, heal_alert, cfg, PATTERNS)
        if abnormal:
            not_healed += 1

    rate = not_healed / 100
    assert rate >= 0.95, \
        f"Wrong target: only {rate:.0%} remained abnormal (need >= 95%)"


def test_wrong_action_type_does_not_heal():
    """scale_up for bad_config does not heal (wrong action type for fault)."""
    cfg = settings()
    sim_cfg = cfg["sim"]
    base_time = 1_700_000_000
    tick_s = sim_cfg["tick_seconds"]
    heal_check_tick = 56
    apply_tick = 36

    not_healed = 0
    for seed in range(400, 500):
        inc = make_incident(seed=seed, fault="bad_config")
        # scale_up does not fit bad_config
        action = [(apply_tick, "scale_up", inc.root)]
        df = simulate(inc, actions=action)
        heal_alert = base_time + tick_s * heal_check_tick
        abnormal = find_abnormal(df, heal_alert, cfg, PATTERNS)
        if abnormal:
            not_healed += 1

    rate = not_healed / 100
    assert rate >= 0.95, \
        f"Wrong action: only {rate:.0%} remained abnormal (need >= 95%)"


# ── Test 7: Restart damage ────────────────────────────────────────

def test_restart_damage_on_callers():
    """
    After restart on a non-root service, direct callers of the restarted
    service show errors >= normal + 3 for those 3 ticks.
    """
    cfg = settings()
    sim_cfg = cfg["sim"]
    normal = sim_cfg["normal"]
    tick_s = sim_cfg["tick_seconds"]
    base_time = 1_700_000_000
    restart_tick = 35

    # Restart 'payment' at tick 35 (without fixing the fault)
    inc = make_incident(seed=500, fault="cpu_hog", root="frontend")
    action = [(restart_tick, "restart", "payment")]
    df = simulate(inc, actions=action)

    restart_damage_cfg = sim_cfg["restart_damage"]
    effect_start = restart_tick + sim_cfg["action_delays"]["restart"]
    effect_end = effect_start + restart_damage_cfg["duration_ticks"]

    # 'checkout' is a direct caller of 'payment'
    caller = "checkout"
    normal_errors = normal[caller]["errors"]

    for t in range(effect_start, effect_end):
        row = df.iloc[t]
        # Allow some noise tolerance: median over 3 ticks
        assert row[f"{caller}_errors"] > normal_errors + 3, \
            f"Restart damage not visible on {caller} at tick {t}"


# ── Test 8: Transient spike → nothing at alert time ───────────────

def test_transient_spike_nothing_at_alert():
    """
    For 40 transient_spike incidents, find_abnormal at tick 42 returns nothing
    in >= 95% of cases.
    """
    cfg = settings()
    nothing_count = 0

    for seed in range(600, 640):
        inc = make_incident(seed=seed, fault="transient_spike")
        df = simulate(inc)
        alert_t = _alert_time(df)
        abnormal = find_abnormal(df, alert_t, cfg, PATTERNS)
        if not abnormal:
            nothing_count += 1

    rate = nothing_count / 40
    assert rate >= 0.95, \
        f"Transient spike: {rate:.0%} returned nothing (need >= 95%)"


# ── Test 9: Difficulty bands ──────────────────────────────────────

def test_difficulty_bands():
    """
    100 non-transient incidents:
    - switches off: frontier()[0] == root in >= 90% of cases
    - both switches on: 60% <= accuracy <= 90%
    """
    cfg = settings()
    G = load_map("sim")
    non_transient = [f for f in FAULTS if f != "transient_spike"]

    def run_batch(seeds, noisy, hidden_link):
        correct = 0
        for seed in seeds:
            fault = non_transient[seed % len(non_transient)]
            inc = make_incident(seed=seed, fault=fault,
                                noisy=noisy, hidden_link=hidden_link)
            df = simulate(inc)
            alert_t = _alert_time(df)
            abnormal = find_abnormal(df, alert_t, cfg, PATTERNS)
            if not abnormal:
                continue
            ranked = frontier(G, abnormal)
            if ranked and ranked[0] == inc.root:
                correct += 1
        return correct

    seeds_off = list(range(700, 800))
    seeds_on  = list(range(800, 900))

    correct_off = run_batch(seeds_off, noisy=False, hidden_link=False)
    correct_on  = run_batch(seeds_on,  noisy=True,  hidden_link=True)

    acc_off = correct_off / len(seeds_off)
    acc_on  = correct_on  / len(seeds_on)

    assert acc_off >= 0.90, \
        f"Easy band: accuracy {acc_off:.0%} < 90% (need >= 90%)"
    assert 0.60 <= acc_on <= 0.90, \
        f"Hard band: accuracy {acc_on:.0%} not in [60%, 90%]"
