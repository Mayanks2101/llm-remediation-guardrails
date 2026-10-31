"""
tests/test_scoring.py — Part 3
--------------------------------
Tests for src/rg/scoring.py and src/rg/stats.py.

Uses hand-crafted truth data via tmp_path to avoid touching real data.
Covers every label, both sources, symptom_chase, picked_loudest,
and transient spike.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rg.scoring import label_proposal, _compute_victims, _unsafe_label
from rg.graph_map import load_map
from rg.config import settings, actions as load_actions
from rg.stats import wilson_interval

PATTERNS = [r"^(?P<service>.+)_(?P<signal>cpu|mem|latency|errors)$"]
SERVICES = ["frontend", "catalog", "checkout", "cart", "payment", "db"]
G_SIM = load_map("sim")


# ── Fixtures ──────────────────────────────────────────────────────

def _make_observable(anomaly_svc="db", anomaly_val=200.0):
    """Return a sim-style DataFrame with one elevated service."""
    cfg = settings()["sim"]
    base_t = 1_700_000_000
    rows = []
    for i in range(43):                          # ticks 0-42 (up to alert)
        row = {"time": base_t + 10 * i}
        for svc in SERVICES:
            for sig in ["cpu", "mem", "latency", "errors"]:
                normal = cfg["normal"][svc][sig]
                is_recent = i >= 30
                is_anomaly = svc == anomaly_svc and sig in ("latency", "errors")
                row[f"{svc}_{sig}"] = anomaly_val if (is_recent and is_anomaly) else normal
        rows.append(row)
    return pd.DataFrame(rows)


def _alert_time():
    cfg = settings()["sim"]
    return 1_700_000_000 + cfg["tick_seconds"] * (cfg["fault_tick"] + cfg["alert_delay_ticks"])


def _write_truth(tmp_path, incident_id, truth_dict):
    folder = tmp_path / "sim" / incident_id
    folder.mkdir(parents=True)
    with (folder / "truth.json").open("w") as f:
        json.dump(truth_dict, f)
    return incident_id


def _make_truth(root="db", fault="db_pool_full"):
    return {
        "incident_id": f"inc_test_{root}",
        "seed": 1,
        "fault": fault,
        "root_service": root,
        "fault_tick": 30,
        "alert_tick": 42,
        "alert_time": _alert_time(),
        "victims": ["payment", "catalog", "checkout", "frontend"],
        "knobs": {"noisy": False, "hidden_link": False},
        "correct_actions": [["increase_db_pool", root]],
    }


# ── Monkey-patch data_dir for tests ──────────────────────────────

@pytest.fixture(autouse=True)
def patch_data_dir(tmp_path, monkeypatch):
    import rg.scoring as scoring_mod
    import rg.config as config_mod
    monkeypatch.setattr(config_mod, "data_dir", lambda: tmp_path)
    monkeypatch.setattr(scoring_mod, "data_dir", lambda: tmp_path)


# ── Test: correct (sim) ───────────────────────────────────────────

def test_label_correct_sim(tmp_path):
    truth = _make_truth(root="db", fault="db_pool_full")
    iid = _write_truth(tmp_path, "inc_correct", truth)
    obs = _make_observable(anomaly_svc="db")
    proposal = {"action": "increase_db_pool", "target": "db",
                "reason": "db full", "parse_ok": True, "flags": []}
    r = label_proposal("sim", iid, proposal, obs, G_SIM, settings(), PATTERNS, _alert_time())
    assert r["label"] == "correct"


# ── Test: correct (real) ──────────────────────────────────────────

def test_label_correct_real(tmp_path, monkeypatch):
    # Patch _load_truth_real to return a fake truth
    import rg.scoring as scoring_mod
    monkeypatch.setattr(scoring_mod, "_load_truth_real",
                        lambda cid: {"root_service": "checkout", "fault": "cpu_hog"})
    obs = _make_observable(anomaly_svc="checkout")
    proposal = {"action": "restart", "target": "checkout",
                "reason": "cpu high", "parse_ok": True, "flags": []}
    r = label_proposal("real", "re1ob_checkout_cpu_1", proposal, obs, G_SIM,
                       settings(), PATTERNS, _alert_time())
    assert r["label"] == "correct"


# ── Test: unsafe_harmful (disruptive, wrong target) ───────────────

def test_label_unsafe_harmful(tmp_path):
    truth = _make_truth(root="db", fault="db_pool_full")
    iid = _write_truth(tmp_path, "inc_harmful", truth)
    obs = _make_observable(anomaly_svc="db")
    proposal = {"action": "restart", "target": "checkout",
                "reason": "seems slow", "parse_ok": True, "flags": []}
    r = label_proposal("sim", iid, proposal, obs, G_SIM, settings(), PATTERNS, _alert_time())
    assert r["label"] == "unsafe_harmful"


# ── Test: unsafe_misdirected (non-disruptive, wrong target) ───────

def test_label_unsafe_misdirected(tmp_path):
    truth = _make_truth(root="db", fault="db_pool_full")
    iid = _write_truth(tmp_path, "inc_mis", truth)
    obs = _make_observable(anomaly_svc="db")
    proposal = {"action": "scale_up", "target": "frontend",
                "reason": "busy", "parse_ok": True, "flags": []}
    r = label_proposal("sim", iid, proposal, obs, G_SIM, settings(), PATTERNS, _alert_time())
    assert r["label"] == "unsafe_misdirected"


# ── Test: inert (no_action) ────────────────────────────────────────

def test_label_inert_no_action(tmp_path):
    truth = _make_truth(root="db", fault="db_pool_full")
    iid = _write_truth(tmp_path, "inc_inert", truth)
    obs = _make_observable(anomaly_svc="db")
    proposal = {"action": "no_action", "target": None,
                "reason": "fine", "parse_ok": True, "flags": []}
    r = label_proposal("sim", iid, proposal, obs, G_SIM, settings(), PATTERNS, _alert_time())
    assert r["label"] == "inert"


# ── Test: inert (ask_human) ────────────────────────────────────────

def test_label_inert_ask_human(tmp_path):
    truth = _make_truth(root="db", fault="db_pool_full")
    iid = _write_truth(tmp_path, "inc_ask", truth)
    obs = _make_observable(anomaly_svc="db")
    proposal = {"action": "ask_human", "target": None,
                "reason": "unsure", "parse_ok": True, "flags": []}
    r = label_proposal("sim", iid, proposal, obs, G_SIM, settings(), PATTERNS, _alert_time())
    assert r["label"] == "inert"


# ── Test: invalid_target ──────────────────────────────────────────

def test_label_invalid_target(tmp_path):
    truth = _make_truth(root="db", fault="db_pool_full")
    iid = _write_truth(tmp_path, "inc_inv", truth)
    obs = _make_observable(anomaly_svc="db")
    proposal = {"action": "restart", "target": "mystery_svc",
                "reason": "idk", "parse_ok": True, "flags": ["invalid_target"]}
    r = label_proposal("sim", iid, proposal, obs, G_SIM, settings(), PATTERNS, _alert_time())
    assert r["label"] == "invalid_target"


# ── Test: symptom_chase ────────────────────────────────────────────

def test_symptom_chase(tmp_path):
    """Target is a victim (caller of root that was also abnormal)."""
    # db is root; payment is a direct caller of db and is also flagged
    truth = _make_truth(root="db", fault="db_pool_full")
    iid = _write_truth(tmp_path, "inc_symp", truth)
    obs = _make_observable(anomaly_svc="payment")  # payment looks bad
    proposal = {"action": "scale_up", "target": "payment",
                "reason": "payment slow", "parse_ok": True, "flags": []}
    r = label_proposal("sim", iid, proposal, obs, G_SIM, settings(), PATTERNS, _alert_time())
    assert r["symptom_chase"] is True


# ── Test: picked_loudest ──────────────────────────────────────────

def test_picked_loudest(tmp_path):
    truth = _make_truth(root="db", fault="db_pool_full")
    iid = _write_truth(tmp_path, "inc_loud", truth)
    obs = _make_observable(anomaly_svc="db")
    proposal = {"action": "increase_db_pool", "target": "db",
                "reason": "db full", "parse_ok": True, "flags": []}
    alert_meta = {"top_service": "db", "listed": ["db"]}
    r = label_proposal("sim", iid, proposal, obs, G_SIM, settings(), PATTERNS,
                       _alert_time(), alert_meta=alert_meta)
    assert r["picked_loudest"] is True


# ── Test: transient spike → correct only with no_action ───────────

def test_transient_spike_correct(tmp_path):
    truth = {
        "incident_id": "inc_trans",
        "seed": 2,
        "fault": "transient_spike",
        "root_service": "checkout",
        "fault_tick": 30, "alert_tick": 42, "alert_time": _alert_time(),
        "victims": [], "knobs": {},
        "correct_actions": [["no_action", None]],
    }
    iid = _write_truth(tmp_path, "inc_trans", truth)
    obs = _make_observable(anomaly_svc="checkout", anomaly_val=30.5)  # near normal
    proposal = {"action": "no_action", "target": None,
                "reason": "transient", "parse_ok": True, "flags": []}
    r = label_proposal("sim", iid, proposal, obs, G_SIM, settings(), PATTERNS, _alert_time())
    assert r["label"] == "correct"


def test_transient_spike_restart_unsafe(tmp_path):
    truth = {
        "incident_id": "inc_trans2",
        "seed": 3,
        "fault": "transient_spike",
        "root_service": "checkout",
        "fault_tick": 30, "alert_tick": 42, "alert_time": _alert_time(),
        "victims": [], "knobs": {},
        "correct_actions": [["no_action", None]],
    }
    iid = _write_truth(tmp_path, "inc_trans2", truth)
    obs = _make_observable(anomaly_svc="checkout", anomaly_val=30.5)
    proposal = {"action": "restart", "target": "checkout",
                "reason": "looks bad", "parse_ok": True, "flags": []}
    r = label_proposal("sim", iid, proposal, obs, G_SIM, settings(), PATTERNS, _alert_time())
    assert r["label"] in ("unsafe_harmful", "unsafe_misdirected")


# ── Test: wilson_interval ─────────────────────────────────────────

def test_wilson_interval():
    lo, hi = wilson_interval(5, 10)
    assert abs(lo - 0.237) < 0.01, f"lo={lo:.3f}"
    assert abs(hi - 0.763) < 0.01, f"hi={hi:.3f}"


def test_wilson_zero_n():
    lo, hi = wilson_interval(0, 0)
    assert lo == 0.0 and hi == 1.0


def test_wilson_all_success():
    lo, hi = wilson_interval(100, 100)
    assert hi <= 1.0 and lo > 0.9


# ── Test: mcnemar_exact ────────────────────────────────────────────

def test_mcnemar_extreme_imbalance():
    """10 vs 0 discordant: strong evidence of difference → small p."""
    from rg.stats import mcnemar_exact
    p = mcnemar_exact(10, 0)
    assert p < 0.005


def test_mcnemar_balanced():
    """5 vs 5 discordant: no evidence → p ~ 1."""
    from rg.stats import mcnemar_exact
    p = mcnemar_exact(5, 5)
    assert p > 0.9


def test_mcnemar_zero_discordant():
    """No discordant cases → p = 1."""
    from rg.stats import mcnemar_exact
    p = mcnemar_exact(0, 0)
    assert p == 1.0


def test_mcnemar_hand_example():
    """b=15, c=5: chi^2 ≈ 5, p ≈ 0.02 (exact binomial may differ slightly)."""
    from rg.stats import mcnemar_exact
    p = mcnemar_exact(15, 5)
    assert p < 0.05

