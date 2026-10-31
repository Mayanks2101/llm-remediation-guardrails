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
        # Direct callees of svc
        direct_callees = set(graph.successors(svc))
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
# Map damage (Part 5)
# ──────────────────────────────────────────────────────────────

def damage_map(
    G: nx.DiGraph,
    fraction: float,
    mode: str = "delete",
    rng: random.Random | None = None,
) -> nx.DiGraph:
    """
    Return a *copy* of G with some edges damaged.

    Parameters
    ----------
    fraction : float
        Fraction of edges to modify (0.0 – 1.0).
    mode : str
        'delete'  — remove edges.
        'add'     — add random wrong edges.
        'reverse' — flip edge direction.
        'mixed'   — equal mix of all three.
    rng : random.Random
        For reproducibility. If None, uses module-level random.

    Returns
    -------
    A new DiGraph (original is unchanged).
    """
    if mode not in ("delete", "add", "reverse", "mixed"):
        raise ValueError(f"Unknown mode '{mode}'")

    if rng is None:
        rng = random.Random(0)

    H = G.copy()
    edges = list(H.edges())
    n_modify = int(len(edges) * fraction)
    if n_modify == 0:
        return H

    if mode == "delete":
        to_remove = rng.sample(edges, min(n_modify, len(edges)))
        H.remove_edges_from(to_remove)

    elif mode == "add":
        nodes = list(H.nodes())
        added = 0
        attempts = 0
        while added < n_modify and attempts < n_modify * 10:
            a, b = rng.sample(nodes, 2)
            if not H.has_edge(a, b) and not H.has_edge(b, a):
                H.add_edge(a, b)
                added += 1
            attempts += 1

    elif mode == "reverse":
        to_flip = rng.sample(edges, min(n_modify, len(edges)))
        for u, v in to_flip:
            H.remove_edge(u, v)
            if not H.has_edge(v, u):
                H.add_edge(v, u)

    elif mode == "mixed":
        H = damage_map(H, fraction / 3, "delete", rng)
        H = damage_map(H, fraction / 3, "add", rng)
        H = damage_map(H, fraction / 3, "reverse", rng)

    return H
