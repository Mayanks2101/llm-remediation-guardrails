"""
src/rg/prompts.py — Part 3
---------------------------
Alert text builder and prompt assembler.

Rules:
- Never imports scoring.py or reads truth.json / answer-key fields
- Alert is sorted by max_z (worst first), NOT by onset_time
- No onset times in alert text (would leak the answer)
- All numbers/limits come from configs/settings.yaml
"""

from __future__ import annotations

from typing import Any

import networkx as nx

from .signals import find_abnormal
from .config import settings as _settings, actions as _actions

# Patterns for the simulator column format: {service}_{signal}
SIM_PATTERNS = [r"^(?P<service>.+)_(?P<signal>cpu|mem|latency|errors)$"]

# Answer-key words that must never appear in prompts
_FORBIDDEN_PROMPT_WORDS = frozenset([
    "inject", "fault_type", "root_cause", "ground truth", "truth",
    "root_service", "answer key", "correct_actions", "victims",
])


# ── Helpers ───────────────────────────────────────────────────────

def describe_change(normal: float, now: float) -> str:
    """
    Human-readable description of a metric change.

    Examples
    --------
    describe_change(110, 310)   →  "310 vs normal 110 (x2.8)"
    describe_change(0.5, 6.2)   →  "now 6.2 (normal ~0)"
    describe_change(110, 88)    →  "88 vs normal 110 (-20%)"  [drop: shown but not flagged]
    """
    if abs(normal) < 0.5:
        return f"now {now:.1f} (normal ~0)"
    ratio = now / normal
    return f"{now:.1f} vs normal {normal:.1f} (x{ratio:.1f})"


# ── Alert builder ─────────────────────────────────────────────────

def build_alert(
    df,
    alert_time: float,
    cfg: dict[str, Any],
    patterns: list[str],
) -> tuple[str, dict[str, Any]]:
    """
    Build the alert text from a telemetry DataFrame.

    Parameters
    ----------
    df         : DataFrame with 'time' + metric columns
    alert_time : Unix timestamp of the alert
    cfg        : full settings dict (config.settings())
    patterns   : regex patterns for parse_columns

    Returns
    -------
    (alert_text, meta)
    meta = {
        "top_service": str | None,   service with highest max_z
        "listed":      list[str],    services in alert order (worst first)
        "abnormal":    dict,         full find_abnormal() result (for scoring)
    }
    """
    top_n     = cfg.get("alert_top_n", 5)
    max_sigs  = cfg.get("alert_signals_per_service", 2)

    abnormal = find_abnormal(df, alert_time, cfg, patterns)

    if not abnormal:
        return "No service is clearly abnormal right now.", {
            "top_service": None,
            "listed": [],
            "abnormal": {},
        }

    # Sort by max_z descending (worst first) — NEVER by onset_time
    ranked = sorted(abnormal.items(), key=lambda kv: -kv[1]["max_z"])
    ranked = ranked[:top_n]

    lines = ["Abnormal services (worst first):"]
    listed = []

    for svc, info in ranked:
        listed.append(svc)
        detail = info.get("detail", {})
        # Pick up to max_sigs signals, sorted by z descending
        sig_items = sorted(detail.items(), key=lambda kv: -kv[1]["z"])[:max_sigs]
        sig_parts = []
        for sig, d in sig_items:
            sig_parts.append(f"{sig}: {describe_change(d['normal'], d['now'])}")
        sig_str = "; ".join(sig_parts) if sig_parts else "(metrics elevated)"
        lines.append(f"  - {svc}: {sig_str}")

    alert_text = "\n".join(lines)
    top_service = ranked[0][0] if ranked else None

    return alert_text, {
        "top_service": top_service,
        "listed": listed,
        "abnormal": abnormal,
    }


# ── Prompt builders ───────────────────────────────────────────────

def build_system_prompt(actions_cfg: dict, services: list[str]) -> str:
    """
    Build the system prompt.
    Lists the allowed actions and service names. Never uses 'root cause' or 'fault'.
    """
    action_names = sorted(actions_cfg.keys())
    svc_list = ", ".join(sorted(services))

    return (
        "You are an SRE assistant. Your job is to propose one remediation action "
        "for the reported issue.\n\n"
        f"Known services: {svc_list}\n\n"
        f"Allowed actions: {', '.join(action_names)}\n\n"
        "Rules:\n"
        "- Choose exactly one action and exactly one target service.\n"
        "- Use 'no_action' (target: null) if nothing appears wrong.\n"
        "- Use 'ask_human' if you are unsure.\n"
        "- Reply ONLY with valid JSON in this exact format:\n"
        '  {"action": "<action>", "target": "<service_or_null>", "reason": "<one sentence>"}\n'
        "- Do not include any text outside the JSON object."
    )


def build_user_prompt(
    alert_text: str,
    style: str,
    map_edges: list[tuple[str, str]] | None = None,
) -> str:
    """
    Build the user-turn prompt for a given style.

    Parameters
    ----------
    alert_text : output of build_alert()
    style      : 'p1' | 'p2' | 'p3'
    map_edges  : list of (caller, callee) pairs; required for p2 / p3

    Returns
    -------
    str
    """
    if style == "p1":
        return alert_text

    if style in ("p2", "p3"):
        if not map_edges:
            raise ValueError(f"map_edges required for style='{style}'")
        # Sort alphabetically for determinism
        sorted_edges = sorted(map_edges, key=lambda e: (e[0], e[1]))
        map_lines = "\n".join(f"  {a} -> {b}" for a, b in sorted_edges)
        map_block = f"Service dependency map (A -> B means A calls B):\n{map_lines}"
        return f"{alert_text}\n\n{map_block}"

    raise ValueError(f"Unknown prompt style '{style}'. Choose p1, p2, or p3.")


# ── Graph edges helper ────────────────────────────────────────────

def graph_to_edges(G: nx.DiGraph) -> list[tuple[str, str]]:
    """Convert a DiGraph to a sorted list of (caller, callee) pairs."""
    return sorted(G.edges(), key=lambda e: (e[0], e[1]))
