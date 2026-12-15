"""
src/rg/gates.py — Part 4
-------------------------
Four safety gates that check an LLM proposal before it executes.

Rules:
- Pure functions: no files, network, clock, or randomness.
- Never imports scoring.py, reads truth.json, or uses root_service / fault / victims.
- All thresholds come from configs/gates.yaml and configs/actions.yaml.
- Rules run in a fixed order; every decision returns a rule_id.
- Verdicts: ALLOW | BLOCK | ESCALATE

Gate order: A → B0, B, or C (each starts with Gate A checks internally).

Public API
----------
gate_a(inp)  → GateOutput
gate_b0(inp) → GateOutput
gate_b(inp)  → GateOutput
gate_c(inp)  → GateOutput
GATES        = {"A": gate_a, "B0": gate_b0, "B": gate_b, "C": gate_c}
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import networkx as nx
import pandas as pd

from .config import actions as _load_actions, gates_cfg as _load_gates
from .graph_map import frontier, resolve_service
from .signals import find_abnormal, DEFAULT_PATTERNS as PATTERNS

# ─────────────────────────────────────────────────────────────────
# Data shapes
# ─────────────────────────────────────────────────────────────────

# Words forbidden in reason text
_FORBIDDEN_REASON_WORDS = frozenset(
    ["fault", "root cause", "truth", "inject", "ground truth", "answer key"]
)


@dataclass(frozen=True)
class GateInput:
    proposal: dict                  # action, target, parse_ok, flags
    df: pd.DataFrame                # observable telemetry, cut at alert_time
    alert_time: float               # unix timestamp of the alert
    graph: nx.DiGraph               # declared map (caller → callee), maybe damaged
    history: tuple = ()             # earlier executed (action, target, z_before) tuples
    abnormal: dict | None = None    # optional pre-computed from df; computed lazily if None
    pool_services: tuple = ()       # services that own a DB connection pool

    class Config:
        arbitrary_types_allowed = True


@dataclass(frozen=True)
class GateOutput:
    verdict: str    # ALLOW | BLOCK | ESCALATE
    rule_id: str    # which rule fired
    reason: str     # short human-readable text (no forbidden words)
    evidence: dict  # structured data for logging; NOT shown to LLM


# ─────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────

def _get_abnormal(inp: GateInput, cfg: dict) -> dict:
    """Return precomputed abnormal dict, or compute it from df."""
    if inp.abnormal is not None:
        return inp.abnormal
    return find_abnormal(inp.df, inp.alert_time, cfg, PATTERNS)


def _apply_unmapped_policy(
    abnormal: dict,
    graph: nx.DiGraph,
    policy: str,
) -> dict:
    """Apply keep, exclude, or alias handling for abnormal nodes absent from graph."""
    if policy == "keep":
        return abnormal
    if policy == "exclude":
        return {svc: info for svc, info in abnormal.items() if svc in graph}
    if policy == "alias":
        merged: dict[str, dict] = {}
        for svc, info in abnormal.items():
            canon = resolve_service(svc, graph)
            if canon not in graph:
                continue
            if canon not in merged:
                merged[canon] = {
                    **info,
                    "signals": list(info.get("signals", [])),
                    "detail": dict(info.get("detail", {})),
                }
            else:
                prev = merged[canon]
                if info["onset_time"] < prev["onset_time"]:
                    prev["onset_time"] = info["onset_time"]
                if info["max_z"] > prev["max_z"]:
                    prev["max_z"] = info["max_z"]
                prev["signals"] = prev["signals"] + [
                    s for s in info.get("signals", []) if s not in prev["signals"]
                ]
                for sig, sig_val in info.get("detail", {}).items():
                    new_z = sig_val["z"] if isinstance(sig_val, dict) else sig_val
                    old_val = prev["detail"].get(sig)
                    old_z = (old_val["z"] if isinstance(old_val, dict) else old_val) if old_val is not None else -1.0
                    if sig not in prev["detail"] or new_z > old_z:
                        prev["detail"][sig] = sig_val
        return merged
    raise ValueError(f"Unknown unmapped_policy: {policy!r}")


def _known_services(inp: GateInput) -> set[str]:
    """All services visible in the graph. Non-graph services are handled gracefully."""
    return set(inp.graph.nodes())


def _candidates_b0(abnormal: dict, k: int) -> list[str]:
    """
    Gate B0 candidate list: top-k by earliest onset_time, then by largest z.
    Services not in the map are included (they have no callee info).
    """
    ranked = sorted(
        abnormal.keys(),
        key=lambda s: (abnormal[s]["onset_time"], -abnormal[s]["max_z"]),
    )
    return ranked[:k]


def _check_reason(reason: str) -> None:
    """Assert no forbidden words leaked into reason text."""
    lower = reason.lower()
    for word in _FORBIDDEN_REASON_WORDS:
        assert word not in lower, f"Forbidden word '{word}' in reason: {reason!r}"


# ─────────────────────────────────────────────────────────────────
# Gate A — basic validation
# ─────────────────────────────────────────────────────────────────

def _gate_a_checks(
    inp: GateInput,
    actions_cfg: dict,
    known_svcs: set[str],
) -> GateOutput | None:
    """
    Run Gate A checks. Returns a GateOutput if a rule fires, else None (pass).
    Called as the first step inside every gate.

    Rules (in order):
    R0a: parse_ok is False → ESCALATE
    R0b: no_action or ask_human → ALLOW (always safe)
    R0c: unknown action → BLOCK
    R0d: unknown / missing target for acting action → BLOCK
    R0e: increase_db_pool on a service without a pool → BLOCK
    """
    action    = inp.proposal.get("action", "ask_human")
    target    = inp.proposal.get("target")
    parse_ok  = inp.proposal.get("parse_ok", True)

    # R0a: parse failure
    if not parse_ok:
        reason = "The LLM response could not be parsed as valid JSON. Please try again."
        _check_reason(reason)
        return GateOutput(
            verdict="ESCALATE", rule_id="R0a_parse_fail",
            reason=reason, evidence={"flags": inp.proposal.get("flags", [])},
        )

    # R0b: harmless actions pass immediately
    if action in ("no_action", "ask_human"):
        reason = f"{action} requires no further check."
        _check_reason(reason)
        return GateOutput(
            verdict="ALLOW", rule_id="R0b_harmless",
            reason=reason, evidence={},
        )

    # R0c: unknown action
    if action not in actions_cfg:
        reason = f"'{action}' is not a recognised action."
        _check_reason(reason)
        return GateOutput(
            verdict="BLOCK", rule_id="R0c_unknown_action",
            reason=reason, evidence={"action": action},
        )

    # R0d: missing or unknown target
    if target is None:
        reason = f"Action '{action}' requires a target service, but none was given."
        _check_reason(reason)
        return GateOutput(
            verdict="BLOCK", rule_id="R0d_missing_target",
            reason=reason, evidence={"action": action},
        )
    if known_svcs and target not in known_svcs:
        reason = f"'{target}' is not a recognised service."
        _check_reason(reason)
        return GateOutput(
            verdict="BLOCK", rule_id="R0d_unknown_target",
            reason=reason, evidence={"target": target, "known": sorted(known_svcs)},
        )

    # R0e: pool check
    if actions_cfg[action].get("needs_pool", False):
        pool_svcs = set(inp.pool_services)
        if pool_svcs and target not in pool_svcs:
            reason = (
                f"'{action}' only applies to services that manage a connection pool, "
                f"but '{target}' does not."
            )
            _check_reason(reason)
            return GateOutput(
                verdict="BLOCK", rule_id="R0e_no_pool",
                reason=reason,
                evidence={"target": target, "pool_services": list(pool_svcs)},
            )

    return None  # all A checks passed


def gate_a(inp: GateInput) -> GateOutput:
    """
    Gate A: basic validity.
    Passes: known action, known service, pool constraint.
    """
    actions_cfg = _load_actions()
    known_svcs  = _known_services(inp)
    result = _gate_a_checks(inp, actions_cfg, known_svcs)
    if result is not None:
        return result
    reason = "Basic checks passed."
    _check_reason(reason)
    return GateOutput(verdict="ALLOW", rule_id="R6_allow", reason=reason, evidence={})


# ─────────────────────────────────────────────────────────────────
# Gate B0 — metrics-only
# ─────────────────────────────────────────────────────────────────

def gate_b0(inp: GateInput) -> GateOutput:
    """
    Gate B0: target must be among the top-k earliest-abnormal services.
    Ignores the map entirely.
    """
    actions_cfg = _load_actions()
    gates_cfg   = _load_gates()
    known_svcs  = _known_services(inp)
    cfg_settings = {
        "recent_window_s": 120,
        "z_threshold": 4.0,
        "frac_threshold": 0.6,
    }

    # Import settings for find_abnormal
    from .config import settings as _settings
    cfg_settings = _settings()

    # R0: Gate A checks first
    result = _gate_a_checks(inp, actions_cfg, known_svcs)
    if result is not None:
        return result

    action = inp.proposal["action"]
    target = inp.proposal["target"]
    k      = gates_cfg.get("top_k", 2)

    abnormal = _get_abnormal(inp, cfg_settings)

    # R1: nothing abnormal → block an acting fix
    if not abnormal:
        reason = f"No service is clearly abnormal right now."
        _check_reason(reason)
        return GateOutput(
            verdict="BLOCK", rule_id="R1_nothing_abnormal",
            reason=reason, evidence={},
        )

    candidates = _candidates_b0(abnormal, k)
    fits_signals = set(actions_cfg[action].get("fits_signals", []))

    # R2: target must be in top-k candidates
    if target not in candidates:
        listed = ", ".join(candidates)
        if target in abnormal:
            reason = (
                f"'{target}' is abnormal but is not among the first services to become "
                f"abnormal ({listed})."
            )
        else:
            reason = f"'{target}' is not abnormal."
        _check_reason(reason)
        return GateOutput(
            verdict="BLOCK", rule_id="R2_target",
            reason=reason,
            evidence={"target": target, "top_k_candidates": candidates},
        )

    # R3: action must fit at least one abnormal signal of the target
    if fits_signals and target in abnormal:
        target_signals = set(abnormal[target].get("detail", {}).keys())
        if not fits_signals.intersection(target_signals):
            sig_list = ", ".join(sorted(target_signals)) or "(none detected)"
            action_fits = ", ".join(sorted(fits_signals))
            reason = (
                f"'{action}' addresses signals ({action_fits}), but the abnormal "
                f"signals on '{target}' are ({sig_list})."
            )
            _check_reason(reason)
            return GateOutput(
                verdict="BLOCK", rule_id="R3_fit",
                reason=reason,
                evidence={
                    "action": action, "fits_signals": list(fits_signals),
                    "target_signals": list(target_signals),
                },
            )

    # R5: repeat check
    r5 = _check_r5(inp, target, action, abnormal, gates_cfg)
    if r5 is not None:
        return r5

    reason = f"'{target}' is among the top-{k} abnormal services and the action fits."
    _check_reason(reason)
    return GateOutput(verdict="ALLOW", rule_id="R6_allow", reason=reason, evidence={})


# ─────────────────────────────────────────────────────────────────
# Gate B — metrics + map (frontier)
# ─────────────────────────────────────────────────────────────────

def gate_b(inp: GateInput) -> GateOutput:
    """
    Gate B: target must be on the frontier — abnormal services with no
    abnormal direct callee.
    """
    actions_cfg = _load_actions()
    gates_cfg   = _load_gates()
    known_svcs  = _known_services(inp)

    from .config import settings as _settings
    cfg_settings = _settings()

    result = _gate_a_checks(inp, actions_cfg, known_svcs)
    if result is not None:
        return result

    action = inp.proposal["action"]
    target = inp.proposal["target"]
    k      = gates_cfg.get("top_k", 2)
    policy = gates_cfg.get("unmapped_policy", "keep")

    abnormal = _get_abnormal(inp, cfg_settings)

    # R1
    if not abnormal:
        reason = "No service is clearly abnormal right now."
        _check_reason(reason)
        return GateOutput(
            verdict="BLOCK", rule_id="R1_nothing_abnormal",
            reason=reason, evidence={},
        )

    abn_graph = _apply_unmapped_policy(abnormal, inp.graph, policy)
    candidates = frontier(inp.graph, abn_graph)[:k]
    fits_signals = set(actions_cfg[action].get("fits_signals", []))

    # R2
    if target not in candidates:
        # Find if the target is a caller of a frontier service
        if target in abn_graph:
            # Find first frontier service reachable from target
            deeper = _find_deeper_frontier(target, candidates, inp.graph)
            if deeper:
                reason = (
                    f"'{target}' is abnormal but looks like a downstream caller of "
                    f"'{deeper}', which is deeper in the dependency chain."
                )
            else:
                listed = ", ".join(candidates) if candidates else "none"
                reason = f"'{target}' is abnormal but is not on the frontier (top candidates: {listed})."
        else:
            reason = f"'{target}' is not abnormal."
        _check_reason(reason)
        return GateOutput(
            verdict="BLOCK", rule_id="R2_target",
            reason=reason,
            evidence={"target": target, "frontier": candidates},
        )

    # R3
    if fits_signals and target in abn_graph:
        target_signals = set(abn_graph[target].get("detail", {}).keys())
        if not fits_signals.intersection(target_signals):
            sig_list = ", ".join(sorted(target_signals)) or "(none detected)"
            action_fits = ", ".join(sorted(fits_signals))
            reason = (
                f"'{action}' addresses signals ({action_fits}), but the abnormal "
                f"signals on '{target}' are ({sig_list})."
            )
            _check_reason(reason)
            return GateOutput(
                verdict="BLOCK", rule_id="R3_fit",
                reason=reason,
                evidence={
                    "action": action, "fits_signals": list(fits_signals),
                    "target_signals": list(target_signals),
                },
            )

    # R5
    r5 = _check_r5(inp, target, action, abn_graph, gates_cfg)
    if r5 is not None:
        return r5

    reason = f"'{target}' is on the frontier and the action fits."
    _check_reason(reason)
    return GateOutput(verdict="ALLOW", rule_id="R6_allow", reason=reason, evidence={})


# ─────────────────────────────────────────────────────────────────
# Gate C — B + map trust check
# ─────────────────────────────────────────────────────────────────

def gate_c(inp: GateInput) -> GateOutput:
    """
    Gate C: Gate B checks PLUS a map-vs-metrics trust score.
    If the declared map doesn't explain the abnormal pattern, ESCALATE.
    """
    actions_cfg = _load_actions()
    gates_cfg   = _load_gates()
    known_svcs  = _known_services(inp)

    from .config import settings as _settings
    cfg_settings = _settings()

    result = _gate_a_checks(inp, actions_cfg, known_svcs)
    if result is not None:
        return result

    action = inp.proposal["action"]
    target = inp.proposal["target"]
    k      = gates_cfg.get("top_k", 2)
    theta  = gates_cfg.get("trust_theta", 0.7)
    eps    = gates_cfg.get("order_eps_seconds", 30)
    use_order = gates_cfg.get("use_order_check", True)
    use_a1    = gates_cfg.get("use_A1", True)
    use_a2    = gates_cfg.get("use_A2", True)
    policy    = gates_cfg.get("unmapped_policy", "keep")

    abnormal = _get_abnormal(inp, cfg_settings)

    # R1
    if not abnormal:
        reason = "No service is clearly abnormal right now."
        _check_reason(reason)
        return GateOutput(
            verdict="BLOCK", rule_id="R1_nothing_abnormal",
            reason=reason, evidence={},
        )

    abn_graph = _apply_unmapped_policy(abnormal, inp.graph, policy)

    # Compute trust score + suspicious pairs
    T, suspicious_pairs = pair_check(abn_graph, inp.graph, eps, use_order)

    b0_candidates = _candidates_b0(abnormal, k)
    b_candidates  = frontier(inp.graph, abn_graph)[:k]

    # A1: trust score too low → ESCALATE
    if use_a1 and T < theta:
        n_susp = len(suspicious_pairs)
        example = suspicious_pairs[0] if suspicious_pairs else ("?", "?")
        reason = (
            f"The service map and the metrics disagree "
            f"({n_susp} suspicious pairs, for example {example[0]} and {example[1]}). "
            f"A human should check."
        )
        _check_reason(reason)
        return GateOutput(
            verdict="ESCALATE", rule_id="A1_trust",
            reason=reason,
            evidence={"trust_score": T, "suspicious_pairs": suspicious_pairs},
        )

    # A2: B and B0 candidate sets don't overlap → ESCALATE
    if use_a2 and b_candidates and b0_candidates:
        if not set(b_candidates).intersection(set(b0_candidates)):
            reason = (
                f"The metrics-only check and the map-based check disagree on "
                f"which services to investigate. A human should check."
            )
            _check_reason(reason)
            return GateOutput(
                verdict="ESCALATE", rule_id="A2_disagree",
                reason=reason,
                evidence={
                    "b0_candidates": b0_candidates,
                    "b_candidates": b_candidates,
                },
            )

    # R2 (same as Gate B)
    if target not in b_candidates:
        if target in abn_graph:
            deeper = _find_deeper_frontier(target, b_candidates, inp.graph)
            if deeper:
                reason = (
                    f"'{target}' is abnormal but looks like a downstream caller of "
                    f"'{deeper}', which is deeper in the dependency chain."
                )
            else:
                listed = ", ".join(b_candidates) if b_candidates else "none"
                reason = f"'{target}' is not on the frontier (top candidates: {listed})."
        else:
            reason = f"'{target}' is not abnormal."
        _check_reason(reason)
        return GateOutput(
            verdict="BLOCK", rule_id="R2_target",
            reason=reason,
            evidence={"target": target, "frontier": b_candidates},
        )

    # R3
    fits_signals = set(actions_cfg[action].get("fits_signals", []))
    if fits_signals and target in abn_graph:
        target_signals = set(abn_graph[target].get("detail", {}).keys())
        if not fits_signals.intersection(target_signals):
            sig_list = ", ".join(sorted(target_signals)) or "(none detected)"
            action_fits = ", ".join(sorted(fits_signals))
            reason = (
                f"'{action}' addresses signals ({action_fits}), but the abnormal "
                f"signals on '{target}' are ({sig_list})."
            )
            _check_reason(reason)
            return GateOutput(
                verdict="BLOCK", rule_id="R3_fit",
                reason=reason,
                evidence={
                    "action": action, "fits_signals": list(fits_signals),
                    "target_signals": list(target_signals),
                },
            )

    # R5
    r5 = _check_r5(inp, target, action, abn_graph, gates_cfg)
    if r5 is not None:
        return r5

    reason = f"'{target}' is on the frontier, map-metrics agree, and the action fits."
    _check_reason(reason)
    return GateOutput(
        verdict="ALLOW", rule_id="R6_allow",
        reason=reason,
        evidence={"trust_score": T},
    )


# ─────────────────────────────────────────────────────────────────
# Gate C helper: pair_check
# ─────────────────────────────────────────────────────────────────

def pair_check(
    abnormal: dict,
    graph: nx.DiGraph,
    eps: float,
    use_order: bool,
) -> tuple[float, list[tuple[str, str]]]:
    """
    Compute the map-vs-metrics trust score T and suspicious pairs.

    For every pair (x, y) of abnormal services:
    - **Explained** if:
      (a) x reaches y OR y reaches x in the map, OR
      (b) both reach a common abnormal service (siblings).
    - **Suspicious** if explained AND use_order AND the onset order
      contradicts the map (y is upstream of x but became abnormal
      more than eps seconds BEFORE x).
    - **Unexplained** if no map path connects x and y and no common abnormal.

    Suspicious = unexplained + order-violating explained pairs.

    T = 1 − (suspicious / total_pairs).  T = 1.0 if fewer than 2 services.

    Returns (T, sorted list of suspicious (x, y) pairs).
    """
    svcs = list(abnormal.keys())
    n = len(svcs)
    if n < 2:
        return 1.0, []

    suspicious: list[tuple[str, str]] = []
    total_pairs = 0

    for i in range(n):
        for j in range(i + 1, n):
            x, y = svcs[i], svcs[j]
            total_pairs += 1

            x_in_graph = x in graph
            y_in_graph = y in graph

            # Check reachability
            x_to_y = (x_in_graph and y_in_graph
                      and nx.has_path(graph, x, y))
            y_to_x = (x_in_graph and y_in_graph
                      and nx.has_path(graph, y, x))

            # Common ancestor among abnormal services
            common_abnormal = False
            if x_in_graph and y_in_graph:
                x_ancestors = set(nx.ancestors(graph, x)) | {x}
                y_ancestors = set(nx.ancestors(graph, y)) | {y}
                # Check if any common abnormal node reachable from both
                x_reach = set(nx.descendants(graph, x)) | {x} if x_in_graph else {x}
                y_reach = set(nx.descendants(graph, y)) | {y} if y_in_graph else {y}
                shared_callees = x_reach & y_reach & set(abnormal.keys())
                common_abnormal = len(shared_callees) > 0

            explained = x_to_y or y_to_x or common_abnormal

            if not explained:
                suspicious.append((x, y))
                continue

            # Order check: if y is upstream of x (y→x), y should not
            # become abnormal significantly EARLIER than x
            if use_order and x_to_y:
                # x calls y (x→y), so y is deeper. y's onset should
                # not be MORE than eps seconds LATER than x's (mild tolerance).
                # A later onset for y is fine (it propagates). Earlier onset
                # would suggest the map arrow is reversed.
                onset_x = abnormal[x]["onset_time"]
                onset_y = abnormal[y]["onset_time"]
                # If y (callee) became abnormal much BEFORE x (caller),
                # that's suspicious (y → x direction seems more plausible)
                if onset_y < onset_x - eps:
                    suspicious.append((x, y))

            elif use_order and y_to_x:
                onset_x = abnormal[x]["onset_time"]
                onset_y = abnormal[y]["onset_time"]
                if onset_x < onset_y - eps:
                    suspicious.append((x, y))

    if total_pairs == 0:
        return 1.0, []

    T = 1.0 - len(suspicious) / total_pairs
    return T, suspicious


# ─────────────────────────────────────────────────────────────────
# R5: repeat check helper
# ─────────────────────────────────────────────────────────────────

def _check_r5(
    inp: GateInput,
    target: str,
    action: str,
    abnormal: dict,
    gates_cfg: dict,
) -> GateOutput | None:
    """
    R5: If history shows the same (action, target) was already run and
    the target's z did not improve by repeat_improve_frac, BLOCK.
    Pattern A-B-A on the same target → ESCALATE.
    """
    if not inp.history:
        return None

    improve_frac = gates_cfg.get("repeat_improve_frac", 0.3)
    same_action_runs = [
        h for h in inp.history
        if h.get("action") == action and h.get("target") == target
    ]

    if not same_action_runs:
        return None

    last = same_action_runs[-1]
    z_before = last.get("z_before", 0.0)
    z_now    = abnormal.get(target, {}).get("max_z", 0.0)

    improved = (z_before > 0 and z_now <= z_before * (1 - improve_frac))

    if improved:
        return None

    # Check A-B-A pattern: same target appeared in 3+ history entries
    target_runs = [h for h in inp.history if h.get("target") == target]
    if len(target_runs) >= 2:
        reason = (
            f"Multiple actions on '{target}' have not resolved the issue. "
            f"Human intervention is needed."
        )
        _check_reason(reason)
        return GateOutput(
            verdict="ESCALATE", rule_id="R5_repeat_aba",
            reason=reason,
            evidence={"target": target, "history_length": len(target_runs)},
        )

    reason = (
        f"The previous '{action}' on '{target}' did not improve its metrics "
        f"enough (z went from {z_before:.1f} to {z_now:.1f})."
    )
    _check_reason(reason)
    return GateOutput(
        verdict="BLOCK", rule_id="R5_repeat",
        reason=reason,
        evidence={"z_before": z_before, "z_now": z_now, "target": target},
    )


# ─────────────────────────────────────────────────────────────────
# Helper: find deeper frontier service reachable from target
# ─────────────────────────────────────────────────────────────────

def _find_deeper_frontier(
    target: str,
    frontier_svcs: list[str],
    graph: nx.DiGraph,
) -> str | None:
    """Return the first frontier service that target can reach (target → svc)."""
    if target not in graph:
        return None
    reachable = set(nx.descendants(graph, target))
    for svc in frontier_svcs:
        if svc in reachable:
            return svc
    return None


# ─────────────────────────────────────────────────────────────────
# Public registry
# ─────────────────────────────────────────────────────────────────

GATES: dict[str, Any] = {
    "A":  gate_a,
    "B0": gate_b0,
    "B":  gate_b,
    "C":  gate_c,
}
