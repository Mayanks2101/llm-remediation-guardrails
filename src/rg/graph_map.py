"""
src/rg/graph_map.py  — Part 1 (extended in Part 5)
----------------------------------------------------
Loads who-calls-whom YAML files into a networkx DiGraph.
Part 5 adds map-damage functions (delete/add/reverse edges).

Convention: an edge A → B means "A calls B" (A depends on B).
Callers are upstream; callees are downstream (closer to root cause).
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import networkx as nx
import yaml

from .config import maps_dir


# ──────────────────────────────────────────────────────────────
# Load
# ──────────────────────────────────────────────────────────────

def load_map(system: str) -> nx.DiGraph:
    """
    Load the call-graph for a system.

    Parameters
    ----------
    system : str
        One of 'online_boutique', 'sock_shop', 'sim'.

    Returns
    -------
    nx.DiGraph
        Directed graph where edge A→B means A calls B.
    """
    fname_map = {
        "online_boutique": "online_boutique.yaml",
        "sock_shop": "sock_shop.yaml",
        "sim": "sim_services.yaml",
    }
    if system not in fname_map:
        raise ValueError(f"Unknown system '{system}'. Choose from {list(fname_map)}")

    yaml_path = maps_dir() / fname_map[system]
    with yaml_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    G = nx.DiGraph()
    G.graph["system"] = system

    # Add all services as nodes
    for svc in data.get("services", []):
        G.add_node(svc)

    # Add edges (caller → callee)
    for caller, callees in data.get("edges", {}).items():
        if callees:
            for callee in callees:
                G.add_edge(caller, callee)

    return G


def get_aliases(system: str) -> dict[str, str]:
    """Return the rcaeval_aliases dict for a system, or empty dict."""
    fname_map = {
        "online_boutique": "online_boutique.yaml",
        "sock_shop": "sock_shop.yaml",
        "sim": "sim_services.yaml",
    }
    if system not in fname_map:
        return {}
    yaml_path = maps_dir() / fname_map[system]
    with yaml_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data.get("rcaeval_aliases", {})


def resolve_service(name: str, G: nx.DiGraph) -> str:
    """
    Resolve an alias or short name to the canonical service name in graph G.
    Returns the name unchanged if already canonical or no alias found.
    """
    system = G.graph.get("system", "")
    aliases = get_aliases(system)
    canonical = aliases.get(name, name)
    # If still not in graph, try case-insensitive match
    if canonical not in G.nodes:
        for node in G.nodes:
            if node.lower() == canonical.lower():
                return node
    return canonical


# ──────────────────────────────────────────────────────────────
# Graph queries (used by Gate B)
# ──────────────────────────────────────────────────────────────

def downstream_of(service: str, G: nx.DiGraph) -> set[str]:
    """
    Return all services that `service` calls (direct + transitive).
    I.e., the set of callees reachable from `service`.
    """
    return set(nx.descendants(G, service))


def upstream_of(service: str, G: nx.DiGraph) -> set[str]:
    """
    Return all services that call `service` (direct + transitive).
    I.e., the set of callers that reach `service`.
    """
    return set(nx.ancestors(G, service))


def frontier(
    graph: nx.DiGraph,
    abnormal: dict,
) -> list[str]:
    """
    Part 2: Keep abnormal services that have NO abnormal direct callee.
    Sort by earliest onset_time first, then by largest max_z (descending).

    Parameters
    ----------
    graph    : nx.DiGraph (caller → callee)
    abnormal : dict returned by find_abnormal()
               {service: {"onset_time": float, "max_z": float, ...}}

    Returns
    -------
    Sorted list of service names. First element is the top-1 guess.
    Empty list if abnormal is empty.
    """
    abnormal_set = set(abnormal.keys())
    candidates = []

    for svc in abnormal_set:
        # Direct callees of svc (non-graph services have no known callees)
        direct_callees = set(graph.successors(svc)) if svc in graph else set()
        # If none of the direct callees are abnormal → svc is on the frontier
        if not (direct_callees & abnormal_set):
            candidates.append(svc)

    if not candidates:
        # Fallback: return all abnormal (map may be incomplete)
        candidates = list(abnormal_set)

    # Sort: earliest onset first; break ties by largest z (descending)
    candidates.sort(
        key=lambda s: (abnormal[s]["onset_time"], -abnormal[s]["max_z"])
    )
    return candidates


def find_root_candidates(abnormal_services: list[str], G: nx.DiGraph) -> list[str]:
    """
    Gate B heuristic: the root cause is the abnormal service with no
    abnormal service below it (i.e., none of its callees are abnormal).

    Returns a ranked list (most likely root first).
    If multiple services qualify, they are sorted by out-degree descending
    (services with fewer dependencies are preferred as root causes).
    """
    abnormal_set = set(abnormal_services)
    candidates = []

    for svc in abnormal_services:
        callees = downstream_of(svc, G)
        # No abnormal callee → likely a root cause
        if not (callees & abnormal_set):
            candidates.append(svc)

    if not candidates:
        # Fallback: return all abnormal services (map may be wrong)
        candidates = list(abnormal_services)

    # Sort: prefer services deeper in the graph (fewer ancestors)
    candidates.sort(key=lambda s: len(upstream_of(s, G)))
    return candidates


# ──────────────────────────────────────────────────────────────
# Map damage (Part 3 — pulled forward for p3 prompt)
# ──────────────────────────────────────────────────────────────

def damage_map(
    G: nx.DiGraph,
    rate: float,
    seed: int,
    ops: tuple[str, ...] = ("delete", "add", "reverse"),
) -> tuple[nx.DiGraph, list[dict]]:
    """
    Return a *copy* of G with exactly k edges damaged, plus an edit log.

    Parameters
    ----------
    G    : original DiGraph (unchanged)
    rate : fraction of edges to modify (e.g. 0.2 for 20%)
    seed : integer seed for reproducibility
    ops  : allowed operations — any subset of ('delete', 'add', 'reverse')

    Returns
    -------
    (H, edits)
    H     : damaged DiGraph (new object, same nodes as G)
    edits : list of dicts, one per edit:
            {"op": "delete"|"add"|"reverse", "from": str, "to": str}

    Invariants
    ----------
    - Exactly k = max(1, round(rate * |edges|)) edits are applied
    - H remains a DAG (no cycles)
    - No self-loops, no duplicate edges
    - Nodes are unchanged
    """
    import random as _random

    rng = _random.Random(seed)
    H = G.copy()
    edits: list[dict] = []

    n_edges = G.number_of_edges()
    k = max(1, round(rate * n_edges))

    allowed_ops = list(ops)
    attempts = 0
    max_attempts = k * 50  # safety valve

    while len(edits) < k and attempts < max_attempts:
        attempts += 1
        op = rng.choice(allowed_ops)

        if op == "delete":
            cur_edges = list(H.edges())
            if not cur_edges:
                continue
            u, v = rng.choice(cur_edges)
            H.remove_edge(u, v)
            edits.append({"op": "delete", "from": u, "to": v})

        elif op == "add":
            nodes = list(H.nodes())
            if len(nodes) < 2:
                continue
            u, v = rng.sample(nodes, 2)
            if u == v or H.has_edge(u, v):
                continue
            # Check DAG: adding u→v must not create a cycle
            H.add_edge(u, v)
            if not nx.is_directed_acyclic_graph(H):
                H.remove_edge(u, v)
                continue
            edits.append({"op": "add", "from": u, "to": v})

        elif op == "reverse":
            cur_edges = list(H.edges())
            if not cur_edges:
                continue
            u, v = rng.choice(cur_edges)
            if H.has_edge(v, u) or u == v:
                continue
            H.remove_edge(u, v)
            H.add_edge(v, u)
            # Check DAG
            if not nx.is_directed_acyclic_graph(H):
                H.remove_edge(v, u)
                H.add_edge(u, v)
                continue
            edits.append({"op": "reverse", "from": u, "to": v})

    return H, edits

