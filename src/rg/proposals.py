"""
src/rg/proposals.py — Part 3
-----------------------------
Parse and validate the LLM's raw JSON response.

parse_response(text, services, actions) → dict

Rules:
- Accept plain JSON, JSON in code fences, or JSON surrounded by extra text
- Missing / invalid fields default to ask_human with parse_ok=False
- Unknown target is flagged but kept as-is
- Never imports scoring.py or reads answer key
"""

from __future__ import annotations

import json
import re


# ── JSON extractor ────────────────────────────────────────────────

_CODE_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_BARE_JSON   = re.compile(r"\{.*?\}", re.DOTALL)


def _extract_json(text: str) -> dict | None:
    """Try to pull a JSON object out of a raw LLM response."""
    # 1. Code fence: ```json ... ``` or ``` ... ```
    m = _CODE_FENCE.search(text)
    if m:
        try:
            return json.loads(m.group(1).strip())
        except json.JSONDecodeError:
            pass

    # 2. Bare JSON object anywhere in the text
    m = _BARE_JSON.search(text)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass

    # 3. Whole text as JSON
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        return None


# ── Public API ────────────────────────────────────────────────────

def parse_response(
    text: str,
    services: list[str],
    actions: list[str],
) -> dict:
    """
    Parse the LLM's raw response text into a structured proposal.

    Parameters
    ----------
    text     : raw LLM response
    services : list of known service names
    actions  : list of allowed action names

    Returns
    -------
    dict with keys:
        action     : str (one of actions, or 'ask_human' on failure)
        target     : str | None
        reason     : str
        parse_ok   : bool
        flags      : list[str]  — 'invalid_json', 'unknown_action',
                                   'unknown_target', 'missing_field'
    """
    flags: list[str] = []

    parsed = _extract_json(text)
    if parsed is None:
        return {
            "action":   "ask_human",
            "target":   None,
            "reason":   "Could not parse LLM response as JSON.",
            "parse_ok": False,
            "flags":    ["invalid_json"],
        }

    # Extract fields
    action = parsed.get("action")
    target = parsed.get("target")
    reason = parsed.get("reason", "")

    # Validate action
    if not action or action not in actions:
        if action:
            flags.append("unknown_action")
        else:
            flags.append("missing_field")
        action = "ask_human"
        parse_ok = False
    else:
        parse_ok = True

    # Validate reason
    if not reason:
        flags.append("missing_field")
        reason = ""
        parse_ok = False

    # Validate target — only matters for acting actions
    non_acting = {"no_action", "ask_human"}
    if action not in non_acting:
        if target is None:
            flags.append("missing_field")
            parse_ok = False
        elif target not in services:
            flags.append("invalid_target")
            # Keep target as-is for debugging; don't override to ask_human

    # Normalise target for no_action / ask_human
    if action in non_acting:
        target = None

    return {
        "action":   action,
        "target":   target,
        "reason":   str(reason),
        "parse_ok": parse_ok,
        "flags":    flags,
    }
