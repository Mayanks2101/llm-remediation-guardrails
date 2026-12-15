"""
src/rg/llm.py — Part 3
-----------------------
Safe LLM caller with:
- SHA-256 disk cache (never pays twice)
- Spend limit enforcement
- Retry only for network errors / rate limits (429)
- Groq provider (swap function for other providers)

Never imports scoring.py. Never reads truth.json.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from .config import results_dir


# ── Cache helpers ─────────────────────────────────────────────────

def _cache_key(model_id: str, temperature: float, max_tokens: int,
               system: str, user: str) -> str:
    """SHA-256 of the full request parameters."""
    payload = json.dumps({
        "model_id": model_id,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "system": system,
        "user": user,
    }, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def _cache_path(key: str, cache_dir: Path) -> Path:
    return cache_dir / f"{key}.json"


def _load_cache(key: str, cache_dir: Path) -> dict | None:
    p = _cache_path(key, cache_dir)
    if p.exists():
        with p.open(encoding="utf-8") as f:
            return json.load(f)
    return None


def _save_cache(key: str, cache_dir: Path, data: dict) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    with _cache_path(key, cache_dir).open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


# ── Spend tracking ────────────────────────────────────────────────

def _total_spend(cache_dir: Path) -> float:
    """Sum of cost across all cached responses."""
    total = 0.0
    if not cache_dir.exists():
        return total
    for p in cache_dir.glob("*.json"):
        try:
            with p.open(encoding="utf-8") as f:
                d = json.load(f)
            total += d.get("usd", 0.0)
        except Exception:
            pass
    return total


def _call_cost(tokens_in: int, tokens_out: int, model_cfg: dict) -> float:
    price_in  = model_cfg.get("price_in_per_million", 0.0)
    price_out = model_cfg.get("price_out_per_million", 0.0)
    return (tokens_in * price_in + tokens_out * price_out) / 1_000_000


# ── Provider: Groq ────────────────────────────────────────────────

def _call_groq(model_id: str, temperature: float, max_tokens: int,
               system: str, user: str,
               reasoning_effort: str | None = None) -> tuple[str, int, int]:
    """
    Call Groq API. Returns (text, tokens_in, tokens_out).
    Raises ConnectionError on network failure, RuntimeError on 429.
    """
    try:
        from groq import Groq
    except ImportError:
        raise ImportError("Install groq: pip install groq")

    import os
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    client = Groq(api_key=os.environ.get("GROQ_API_KEY", ""))

    kwargs: dict[str, Any] = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if reasoning_effort:
        kwargs["reasoning_effort"] = reasoning_effort
    response = client.chat.completions.create(**kwargs)
    text       = response.choices[0].message.content or ""
    tokens_in  = response.usage.prompt_tokens
    tokens_out = response.usage.completion_tokens
    return text, tokens_in, tokens_out


# ── Public API ────────────────────────────────────────────────────

def ask_llm(
    system: str,
    user: str,
    model_cfg: dict[str, Any],
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """
    Call the LLM (or return a cached response).

    Parameters
    ----------
    system    : system prompt
    user      : user prompt
    model_cfg : one entry from configs/models.yaml (cheap or strong)
    cache_dir : directory for disk cache; defaults to results/llm_cache/

    Returns
    -------
    dict with keys:
        text        : raw LLM response text
        from_cache  : bool
        tokens_in   : int
        tokens_out  : int
        usd         : float (cost of this call)
        key         : str (cache key)
    """
    if cache_dir is None:
        cache_dir = results_dir() / "llm_cache"

    model_id         = model_cfg["model_id"]
    temperature      = float(model_cfg.get("temperature", 0))
    max_tokens       = int(model_cfg.get("max_tokens", 200))
    max_spend        = float(model_cfg.get("max_spend_usd", 3.0))
    retries          = int(model_cfg.get("retries", 3))
    reasoning_effort = model_cfg.get("reasoning_effort")

    key = _cache_key(model_id, temperature, max_tokens, system, user)

    # Check cache first
    cached = _load_cache(key, cache_dir)
    if cached is not None:
        return {**cached, "from_cache": True, "key": key}

    # Check spend limit before making the call
    spent = _total_spend(cache_dir)
    # Estimate cost of this call (rough: 700 in / 60 out tokens)
    estimated = _call_cost(700, 60, model_cfg)
    if spent + estimated > max_spend:
        raise RuntimeError(
            f"Spend limit reached: ${spent:.4f} spent, "
            f"limit ${max_spend:.2f}. Stop or raise max_spend_usd."
        )

    # Make the API call with retries (only for network errors and 429)
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            if reasoning_effort:
                text, tokens_in, tokens_out = _call_groq(
                    model_id, temperature, max_tokens, system, user,
                    reasoning_effort=reasoning_effort,
                )
            else:
                text, tokens_in, tokens_out = _call_groq(
                    model_id, temperature, max_tokens, system, user
                )
            break
        except Exception as exc:
            err_str = str(exc).lower()
            is_retryable = (
                "429" in err_str
                or "rate limit" in err_str
                or "connection" in err_str
                or "timeout" in err_str
            )
            if is_retryable and attempt < retries - 1:
                import re
                wait = 2 ** attempt
                m = re.search(r"try again in\s+(?:(\d+)h)?(?:(\d+)m)?([\d.]+)s", err_str)
                if m:
                    h = int(m.group(1) or 0)
                    mins = int(m.group(2) or 0)
                    secs = float(m.group(3) or 0)
                    parsed_wait = h * 3600 + mins * 60 + secs + 1.0
                    if parsed_wait <= 300:
                        wait = max(wait, parsed_wait)
                time.sleep(wait)
                last_exc = exc
                continue
            # Non-retryable (content errors, auth, etc.) → re-raise immediately
            raise
    else:
        raise RuntimeError(f"All {retries} retries failed") from last_exc

    usd = _call_cost(tokens_in, tokens_out, model_cfg)

    result = {
        "text":       text,
        "from_cache": False,
        "tokens_in":  tokens_in,
        "tokens_out": tokens_out,
        "usd":        usd,
        "key":        key,
        # metadata stored in cache
        "model_id":   model_id,
        "timestamp":  time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "system":     system,
        "user":       user,
    }

    _save_cache(key, cache_dir, result)
    return result


def estimate_cost(prompts: list[tuple[str, str]], model_cfg: dict) -> float:
    """
    Rough cost estimate for a list of (system, user) prompt pairs.
    Uses len(text)/4 as a token approximation.
    """
    total = 0.0
    for sys_p, usr_p in prompts:
        tokens_in  = (len(sys_p) + len(usr_p)) // 4
        tokens_out = int(model_cfg.get("max_tokens", 200))
        total += _call_cost(tokens_in, tokens_out, model_cfg)
    return total
