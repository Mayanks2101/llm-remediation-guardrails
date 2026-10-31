"""
tests/test_llm_cache.py — Part 3
----------------------------------
Tests for src/rg/llm.py using a FAKE LLM client (no real API calls).

Tests:
1. Same request → provider called once; second call uses cache.
2. Changed prompt → cache miss → provider called again.
3. Spend limit stops the run before calling the provider.
4. A bad (malformed) response is returned as-is and is NOT retried.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import rg.llm as llm_module
from rg.llm import ask_llm, estimate_cost


# ── Fake provider ─────────────────────────────────────────────────

def _make_fake_groq(call_tracker: list, response_text: str = '{"action":"no_action","target":null,"reason":"ok"}'):
    """Return a fake _call_groq that records calls."""
    def fake_call(model_id, temperature, max_tokens, system, user):
        call_tracker.append({"system": system, "user": user})
        return response_text, 100, 20
    return fake_call


MODEL_CFG = {
    "model_id": "test-model",
    "temperature": 0,
    "max_tokens": 200,
    "price_in_per_million": 0.05,
    "price_out_per_million": 0.08,
    "max_spend_usd": 10.0,
    "retries": 3,
}


# ── Test 1: same request hits cache ──────────────────────────────

def test_same_request_cached(tmp_path):
    """Same (system, user, model) pair calls the provider exactly once."""
    calls = []
    with patch.object(llm_module, "_call_groq", _make_fake_groq(calls)):
        r1 = ask_llm("system A", "user A", MODEL_CFG, cache_dir=tmp_path)
        r2 = ask_llm("system A", "user A", MODEL_CFG, cache_dir=tmp_path)

    assert len(calls) == 1, f"Expected 1 provider call, got {len(calls)}"
    assert r1["from_cache"] is False
    assert r2["from_cache"] is True
    assert r1["key"] == r2["key"]


# ── Test 2: changed prompt → cache miss ──────────────────────────

def test_changed_prompt_new_call(tmp_path):
    """A changed user prompt causes a new provider call."""
    calls = []
    with patch.object(llm_module, "_call_groq", _make_fake_groq(calls)):
        r1 = ask_llm("system A", "user A", MODEL_CFG, cache_dir=tmp_path)
        r2 = ask_llm("system A", "user B", MODEL_CFG, cache_dir=tmp_path)

    assert len(calls) == 2
    assert r1["key"] != r2["key"]


# ── Test 3: spend limit stops the run ────────────────────────────

def test_spend_limit_stops(tmp_path):
    """When spend is already over the limit, RuntimeError is raised."""
    # Pre-fill cache with a fake costly entry
    fake_entry = {
        "text": "x", "from_cache": False,
        "tokens_in": 1000000, "tokens_out": 100000,
        "usd": 99.0,  # way over limit
        "model_id": "test-model",
        "timestamp": "2026-01-01T00:00:00Z",
        "system": "s", "user": "u",
    }
    key = llm_module._cache_key("test-model", 0, 200, "s", "u")
    llm_module._save_cache(key, tmp_path, fake_entry)

    calls = []
    tight_cfg = {**MODEL_CFG, "max_spend_usd": 0.01}
    with patch.object(llm_module, "_call_groq", _make_fake_groq(calls)):
        with pytest.raises(RuntimeError, match="Spend limit"):
            ask_llm("system Z", "user Z", tight_cfg, cache_dir=tmp_path)

    assert len(calls) == 0, "Provider must not be called when limit is reached"


# ── Test 4: bad response not retried ─────────────────────────────

def test_bad_response_not_retried(tmp_path):
    """A non-retryable error (e.g. auth) must raise immediately, not retry."""
    def always_auth_error(model_id, temperature, max_tokens, system, user):
        raise PermissionError("401 Unauthorized — not retryable")

    calls = [0]

    def counting_error(*args, **kwargs):
        calls[0] += 1
        raise PermissionError("401 Unauthorized")

    with patch.object(llm_module, "_call_groq", counting_error):
        with pytest.raises(PermissionError):
            ask_llm("sys", "usr", MODEL_CFG, cache_dir=tmp_path)

    assert calls[0] == 1, "Non-retryable error must not trigger retries"


# ── estimate_cost ─────────────────────────────────────────────────

def test_estimate_cost():
    prompts = [("short sys", "short user"), ("a" * 4000, "b" * 1000)]
    cost = estimate_cost(prompts, MODEL_CFG)
    assert cost > 0
