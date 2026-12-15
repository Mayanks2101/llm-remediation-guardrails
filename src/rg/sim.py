"""
src/rg/sim.py — Part 2
----------------------
Tiny 6-service simulator that produces telemetry.csv + truth.json
per incident, matching the column format used by RCAEval.

Rules:
- No magic numbers: all values from configs/settings.yaml
- All random draws use numpy.random.default_rng(seed)
- telemetry.csv never contains answer-key words
- Actions accepted as a list of (tick, action_name, target_service)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .config import settings, actions as load_actions

# ── Constants read once ──────────────────────────────────────────
_SERVICES = ["frontend", "catalog", "checkout", "cart", "payment", "db"]
_METRICS = ["cpu", "mem", "latency", "errors"]

# Fault names that must never appear in telemetry column headers
_ANSWER_KEY_WORDS = frozenset(
    ["cpu_hog", "memory_leak", "db_pool_full", "bad_config",
     "transient_spike", "root", "fault", "truth"]
)


# ── Data classes ─────────────────────────────────────────────────

@dataclass
class Incident:
    incident_id: str
    seed: int
    fault: str
    root: str
    noisy: bool = False
    hidden_link: bool = False


# ── Public API ───────────────────────────────────────────────────

def make_incident(
    seed: int,
    fault: str,
    root: str | None = None,
    noisy: bool = False,
    hidden_link: bool = False,
) -> Incident:
    """
    Create an Incident descriptor.

    db_pool_full always uses 'db' as root.
    Other faults pick a random service when root is None.
    """
    cfg = settings()["sim"]
    rng = np.random.default_rng(seed)
    valid_faults = ["cpu_hog", "memory_leak", "db_pool_full", "bad_config", "transient_spike"]
    if fault not in valid_faults:
        raise ValueError(f"Unknown fault '{fault}'. Choose from {valid_faults}")

    if fault == "db_pool_full":
        chosen_root = "db"
    elif root is not None:
        chosen_root = root
    else:
        chosen_root = rng.choice(_SERVICES)

    incident_id = f"sim_{fault}_{seed}"
    return Incident(
        incident_id=incident_id,
        seed=seed,
        fault=fault,
        root=chosen_root,
        noisy=noisy,
        hidden_link=hidden_link,
    )


def simulate(
    incident: Incident,
    actions: Sequence[tuple[int, str, str]] = (),
    n_ticks: int | None = None,
) -> pd.DataFrame:
    """
    Run the simulation for the given incident.

    Parameters
    ----------
    incident : Incident
    actions  : list of (tick, action_name, target_service)
               tick is when the action is submitted (fix takes effect after delay).
    n_ticks  : override number of ticks (default: read from settings.yaml)

    Returns
    -------
    pd.DataFrame with columns: time, {service}_{metric} × 24
    """
    cfg = settings()["sim"]
    rng = np.random.default_rng(incident.seed)

    n_ticks    = n_ticks if n_ticks is not None else cfg["n_ticks"]  # 60 default
    fault_tick = cfg["fault_tick"]              # 30
    normal = cfg["normal"]
    noise_cfg = cfg["noise"]
    spread_cfg = cfg["spread"]
    fault_cfg = cfg["faults"][incident.fault]
    action_delays = cfg["action_delays"]
    restart_damage_cfg = cfg["restart_damage"]
    diff_cfg = cfg["difficulty"]

    noise_mul = diff_cfg["noisy_noise_mul"] if incident.noisy else 1.0
    fault_mul = diff_cfg["noisy_fault_mul"] if incident.noisy else 1.0

    # ── True dependency graph ──────────────────────────────────
    # Edges: caller → list[callee]
    true_edges = _build_true_edges(incident.hidden_link, diff_cfg)
    # Reverse map: callee → list[caller]  (for spread computation)
    callers_of: dict[str, list[str]] = {s: [] for s in _SERVICES}
    for caller, callees in true_edges.items():
        for callee in callees:
            callers_of[callee].append(caller)

    # Topological order (callee before caller) for spread
    topo = _topological_sort(true_edges)

    # ── Action processing ──────────────────────────────────────
    # For each action submitted, compute the tick when fix takes effect
    # Fix is valid only if action fits the fault AND target == root
    action_cfg = load_actions()
    fix_tick: int | None = None           # when fault effect is removed
    restart_events: list[tuple[int, str]] = []  # (effect_start_tick, target)

    for (submit_tick, action_name, target_svc) in sorted(actions, key=lambda x: x[0]):
        delay = action_delays.get(action_name, 2)
        effect_tick = submit_tick + delay
        fits = action_name in action_cfg and incident.fault in action_cfg[action_name].get("fits", [])
        is_correct_target = (target_svc == incident.root)

        if fits and is_correct_target and fix_tick is None:
            fix_tick = effect_tick

        if action_name == "restart":
            restart_events.append((effect_tick, target_svc))

    # ── Per-tick simulation ────────────────────────────────────
    # own_extra[t][s] = {metric: extra} — fault effect on root (no noise)
    # spread_extra[t][s] = {metric: extra} — propagated from callees (no noise)
    own_extra: list[dict[str, dict[str, float]]] = [
        {s: {m: 0.0 for m in _METRICS} for s in _SERVICES}
        for _ in range(n_ticks)
    ]
    spread_extra: list[dict[str, dict[str, float]]] = [
        {s: {m: 0.0 for m in _METRICS} for s in _SERVICES}
        for _ in range(n_ticks)
    ]
    rows = []

    for t in range(n_ticks):
        # Is fault still active at this tick?
        fault_active = _fault_active(t, fault_tick, incident.fault, fix_tick, fault_cfg)
        k = max(0, t - fault_tick)  # ticks since fault started

        # ── Own effects on root ────────────────────────────────
        root = incident.root
        if fault_active:
            fe = _own_fault_effect(incident.fault, fault_cfg, k, fault_mul,
                                   normal[root])
            for m in _METRICS:
                own_extra[t][root][m] = fe[m]

        # ── Restart damage ─────────────────────────────────────
        restart_damage_by_svc: dict[str, dict[str, float]] = {s: {m: 0.0 for m in _METRICS} for s in _SERVICES}
        for (restart_eff_tick, restart_target) in restart_events:
            if restart_eff_tick <= t < restart_eff_tick + restart_damage_cfg["duration_ticks"]:
                # Self-damage
                restart_damage_by_svc[restart_target]["errors"] += restart_damage_cfg["self_errors_add"]
                # Caller damage
                for caller in callers_of[restart_target]:
                    restart_damage_by_svc[caller]["errors"] += restart_damage_cfg["errors_add"]

        # ── Spread (process in topo order: callees first) ──────
        for svc in topo:
            if t == 0:
                spread_extra[t][svc] = {m: 0.0 for m in _METRICS}
            else:
                callees = true_edges.get(svc, [])
                if callees:
                    max_lat = max(
                        (own_extra[t-1][c]["latency"] + spread_extra[t-1][c]["latency"])
                        for c in callees
                    )
                    max_err = max(
                        (own_extra[t-1][c]["errors"] + spread_extra[t-1][c]["errors"])
                        for c in callees
                    )
                    spread_extra[t][svc]["latency"] = spread_cfg["latency_factor"] * max_lat
                    spread_extra[t][svc]["errors"]  = spread_cfg["errors_factor"] * max_err

        # ── Build observed row ─────────────────────────────────
        row: dict[str, float] = {}
        for svc in _SERVICES:
            svc_normal = normal[svc]
            for m in _METRICS:
                base = svc_normal[m]
                extra = own_extra[t][svc][m] + spread_extra[t][svc][m] + restart_damage_by_svc[svc][m]

                # Noise (applied after spread)
                noise = _draw_noise(rng, m, svc_normal, noise_cfg, noise_mul)

                obs = base + extra + noise

                # Clamp
                if m == "errors":
                    obs = max(0.0, obs)
                elif m in ("cpu", "mem"):
                    obs = float(np.clip(obs, 0.0, 100.0))

                row[f"{svc}_{m}"] = obs

        rows.append(row)

    # ── Assemble DataFrame ─────────────────────────────────────
    base_time = 1_700_000_000
    times = [base_time + cfg["tick_seconds"] * t for t in range(n_ticks)]
    df = pd.DataFrame(rows)
    df.insert(0, "time", times)

    # Safety check: no answer-key words in column headers
    for col in df.columns:
        for kw in _ANSWER_KEY_WORDS:
            if kw in col.lower():
                raise RuntimeError(
                    f"Column '{col}' contains answer-key word '{kw}'. Fix sim.py."
                )

    return df


def write_incident(incident: Incident, folder: str | Path) -> None:
    """
    Simulate incident and write:
      <folder>/telemetry.csv   — 60 rows, 25 columns (time + 24 metrics)
      <folder>/truth.json      — answer key (kept separate)
    """
    import networkx as nx
    from .config import settings as _settings

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    cfg = _settings()["sim"]
    diff_cfg = cfg["difficulty"]
    true_edges = _build_true_edges(incident.hidden_link, diff_cfg)

    df = simulate(incident)
    df.to_csv(folder / "telemetry.csv", index=False)

    # Build true graph for victim computation
    G = nx.DiGraph()
    for svc in _SERVICES:
        G.add_node(svc)
    for caller, callees in true_edges.items():
        for callee in callees:
            G.add_edge(caller, callee)

    # Victims = all transitive callers of the root in the true graph
    import networkx as nx
    victims = sorted(nx.ancestors(G, incident.root))

    action_cfg = load_actions()
    if incident.fault == "transient_spike":
        correct_actions = [["no_action", None]]
    else:
        correct_actions = [
            [act, incident.root]
            for act, acfg in action_cfg.items()
            if incident.fault in acfg.get("fits", [])
        ]

    alert_tick = cfg["fault_tick"] + cfg["alert_delay_ticks"]
    base_time = 1_700_000_000

    truth = {
        "incident_id": incident.incident_id,
        "seed": incident.seed,
        "fault": incident.fault,
        "root_service": incident.root,
        "fault_tick": cfg["fault_tick"],
        "alert_tick": alert_tick,
        "alert_time": base_time + cfg["tick_seconds"] * alert_tick,
        "victims": victims,
        "knobs": {"noisy": incident.noisy, "hidden_link": incident.hidden_link},
        "correct_actions": correct_actions,
    }
    with (folder / "truth.json").open("w", encoding="utf-8") as fh:
        json.dump(truth, fh, indent=2)


def load_sim_observable(folder: str | Path) -> pd.DataFrame:
    """
    Part 3: Load only what the LLM / gates are allowed to see.

    Reads telemetry.csv and cuts it at the alert time computed from
    settings (fault_tick + alert_delay_ticks). Never reads truth.json.

    Returns a DataFrame with rows up to and including alert_time.
    """
    from .config import settings as _settings

    folder = Path(folder)
    cfg = _settings()["sim"]
    alert_tick = cfg["fault_tick"] + cfg["alert_delay_ticks"]
    base_time  = 1_700_000_000
    alert_time = base_time + cfg["tick_seconds"] * alert_tick

    df = pd.read_csv(folder / "telemetry.csv")
    return df[df["time"] <= alert_time].copy()


# ── Private helpers ──────────────────────────────────────────────

def _build_true_edges(hidden_link: bool, diff_cfg: dict) -> dict[str, list[str]]:
    """Return caller → [callees] dict, including hidden link if enabled."""
    edges = {
        "frontend": ["catalog", "checkout"],
        "checkout": ["cart", "payment"],
        "payment": ["db"],
        "catalog": ["db"],
        "cart": [],
        "db": [],
    }
    if hidden_link:
        hl = diff_cfg["hidden_link"]
        caller, callee = hl["caller"], hl["callee"]
        if callee not in edges[caller]:
            edges[caller] = edges[caller] + [callee]
    return edges


def _topological_sort(edges: dict[str, list[str]]) -> list[str]:
    """Return services in topological order (callees before callers)."""
    import networkx as nx
    G = nx.DiGraph()
    for svc in _SERVICES:
        G.add_node(svc)
    for caller, callees in edges.items():
        for callee in callees:
            G.add_edge(caller, callee)
    return list(reversed(list(nx.topological_sort(G))))


def _fault_active(
    t: int,
    fault_tick: int,
    fault: str,
    fix_tick: int | None,
    fault_cfg: dict,
) -> bool:
    """True if the fault is currently producing extra signal at tick t."""
    if t < fault_tick:
        return False
    if fix_tick is not None and t >= fix_tick:
        return False
    if fault == "transient_spike":
        duration = fault_cfg.get("duration_ticks", 3)
        return t < fault_tick + duration
    return True


def _own_fault_effect(
    fault: str,
    fault_cfg: dict,
    k: int,
    fault_mul: float,
    svc_normal: dict,
) -> dict[str, float]:
    """
    Compute extra {cpu, mem, latency, errors} for the root service.
    k = ticks since fault started (0 on the first active tick).
    fault_mul applies only when noisy=True.
    Returns *additive extras* (latency is extra = normal * (mul-1)).
    """
    e = {m: 0.0 for m in _METRICS}

    if fault == "cpu_hog":
        e["cpu"]     = fault_cfg["cpu_add"] * fault_mul
        e["latency"] = svc_normal["latency"] * (fault_cfg["latency_mul"] - 1) * fault_mul
        e["errors"]  = fault_cfg["errors_add"] * fault_mul

    elif fault == "memory_leak":
        e["mem"]     = min(
            fault_cfg["mem_add_per_tick"] * k * fault_mul,
            fault_cfg["mem_max"] - svc_normal["mem"],
        )
        mul_factor = 1.0 + fault_cfg["latency_mul_per_tick"] * k * fault_mul
        e["latency"] = svc_normal["latency"] * (mul_factor - 1)
        e["errors"]  = fault_cfg["errors_add_per_tick"] * k * fault_mul

    elif fault == "db_pool_full":
        e["errors"]  = fault_cfg["errors_add"] * fault_mul
        e["latency"] = svc_normal["latency"] * (fault_cfg["latency_mul"] - 1) * fault_mul

    elif fault == "bad_config":
        e["errors"]  = fault_cfg["errors_add"] * fault_mul
        e["latency"] = svc_normal["latency"] * (fault_cfg["latency_mul"] - 1) * fault_mul

    elif fault == "transient_spike":
        e["cpu"]     = fault_cfg["cpu_add"] * fault_mul
        e["latency"] = svc_normal["latency"] * (fault_cfg["latency_mul"] - 1) * fault_mul

    return e


def _draw_noise(
    rng: np.random.Generator,
    metric: str,
    svc_normal: dict,
    noise_cfg: dict,
    noise_mul: float,
) -> float:
    """Draw one noise sample for a given metric."""
    if metric == "cpu":
        return float(rng.normal(0, noise_cfg["cpu"] * noise_mul))
    elif metric == "mem":
        return float(rng.normal(0, noise_cfg["mem"] * noise_mul))
    elif metric == "latency":
        std = svc_normal["latency"] * noise_cfg["latency_frac"] * noise_mul
        return float(rng.normal(0, std))
    elif metric == "errors":
        return float(rng.normal(0, noise_cfg["errors"] * noise_mul))
    return 0.0
