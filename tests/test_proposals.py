"""
tests/test_proposals.py — Part 3
----------------------------------
Tests for src/rg/proposals.py.

Covers: plain JSON, fenced JSON, JSON with extra text,
        missing fields, unknown action, unknown target.
"""

from __future__ import annotations

import pytest
from rg.proposals import parse_response

SERVICES = ["frontend", "catalog", "checkout", "cart", "payment", "db"]
ACTIONS  = ["restart", "scale_up", "increase_db_pool", "rollback_config",
             "no_action", "ask_human"]


# ── Valid JSON formats ────────────────────────────────────────────

def test_plain_json():
    text = '{"action": "restart", "target": "checkout", "reason": "CPU high"}'
    r = parse_response(text, SERVICES, ACTIONS)
    assert r["action"] == "restart"
    assert r["target"] == "checkout"
    assert r["parse_ok"] is True
    assert r["flags"] == []


def test_fenced_json_with_json_tag():
    text = '```json\n{"action": "scale_up", "target": "payment", "reason": "mem"}\n```'
    r = parse_response(text, SERVICES, ACTIONS)
    assert r["action"] == "scale_up"
    assert r["parse_ok"] is True


def test_fenced_json_no_tag():
    text = '```\n{"action": "no_action", "target": null, "reason": "ok"}\n```'
    r = parse_response(text, SERVICES, ACTIONS)
    assert r["action"] == "no_action"
    assert r["target"] is None
    assert r["parse_ok"] is True


def test_json_with_extra_text():
    text = ('Sure, here is my answer:\n'
            '{"action": "rollback_config", "target": "catalog", "reason": "bad cfg"}\n'
            'Hope that helps!')
    r = parse_response(text, SERVICES, ACTIONS)
    assert r["action"] == "rollback_config"
    assert r["parse_ok"] is True


# ── Invalid / missing fields ──────────────────────────────────────

def test_missing_action():
    text = '{"target": "db", "reason": "db full"}'
    r = parse_response(text, SERVICES, ACTIONS)
    assert r["action"] == "ask_human"
    assert r["parse_ok"] is False
    assert "missing_field" in r["flags"]


def test_missing_reason():
    text = '{"action": "restart", "target": "checkout"}'
    r = parse_response(text, SERVICES, ACTIONS)
    assert r["parse_ok"] is False
    assert "missing_field" in r["flags"]


def test_unknown_action():
    text = '{"action": "explode", "target": "db", "reason": "boom"}'
    r = parse_response(text, SERVICES, ACTIONS)
    assert r["action"] == "ask_human"
    assert r["parse_ok"] is False
    assert "unknown_action" in r["flags"]


def test_unknown_target():
    """Unknown target is flagged but action is preserved."""
    text = '{"action": "restart", "target": "mystery_svc", "reason": "idk"}'
    r = parse_response(text, SERVICES, ACTIONS)
    assert r["action"] == "restart"
    assert r["target"] == "mystery_svc"
    assert "invalid_target" in r["flags"]


def test_invalid_json():
    text = "I think you should restart the checkout service, it looks bad."
    r = parse_response(text, SERVICES, ACTIONS)
    assert r["action"] == "ask_human"
    assert r["parse_ok"] is False
    assert "invalid_json" in r["flags"]


def test_no_action_target_normalised():
    """no_action must have target=None regardless of what the LLM sent."""
    text = '{"action": "no_action", "target": "db", "reason": "all fine"}'
    r = parse_response(text, SERVICES, ACTIONS)
    assert r["action"] == "no_action"
    assert r["target"] is None


def test_ask_human_target_normalised():
    text = '{"action": "ask_human", "target": "payment", "reason": "unsure"}'
    r = parse_response(text, SERVICES, ACTIONS)
    assert r["target"] is None
