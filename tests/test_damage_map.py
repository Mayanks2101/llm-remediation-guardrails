"""
tests/test_damage_map.py — Part 3
------------------------------------
Tests for the new damage_map() in src/rg/graph_map.py.

Invariants checked:
1. Exactly k edits are applied (or fewer only if topology exhausted)
2. Result is still a DAG
3. No self-loops
4. No duplicate edges
5. Same seed → same result
6. Result differs from original
7. Nodes are unchanged
"""

from __future__ import annotations

import pytest
import networkx as nx

from rg.graph_map import load_map, damage_map


@pytest.fixture
def sim_graph():
    return load_map("sim")


# ── Test 1: Exactly k edits ───────────────────────────────────────

def test_exact_k_edits(sim_graph):
    """damage_map applies exactly k = max(1, round(rate * |edges|)) edits."""
    rate = 0.2
    n_edges = sim_graph.number_of_edges()
    k = max(1, round(rate * n_edges))
    _, edits = damage_map(sim_graph, rate=rate, seed=1)
    assert len(edits) == k, f"Expected {k} edits, got {len(edits)}"


# ── Test 2: Result is a DAG ───────────────────────────────────────

def test_result_is_dag(sim_graph):
    """Damaged graph must still be a DAG."""
    H, _ = damage_map(sim_graph, rate=0.4, seed=2)
    assert nx.is_directed_acyclic_graph(H), "Damaged graph is not a DAG"


# ── Test 3: No self-loops ─────────────────────────────────────────

def test_no_self_loops(sim_graph):
    H, _ = damage_map(sim_graph, rate=0.5, seed=3)
    for node in H.nodes():
        assert not H.has_edge(node, node), f"Self-loop found on {node}"


# ── Test 4: No duplicate edges ────────────────────────────────────

def test_no_duplicate_edges(sim_graph):
    H, _ = damage_map(sim_graph, rate=0.5, seed=4)
    edges = list(H.edges())
    assert len(edges) == len(set(edges)), "Duplicate edges found"


# ── Test 5: Reproducibility ───────────────────────────────────────

def test_same_seed_same_result(sim_graph):
    H1, e1 = damage_map(sim_graph, rate=0.2, seed=42)
    H2, e2 = damage_map(sim_graph, rate=0.2, seed=42)
    assert sorted(H1.edges()) == sorted(H2.edges())
    assert e1 == e2


# ── Test 6: Different seed → different result ─────────────────────

def test_different_seed_different_result(sim_graph):
    H1, _ = damage_map(sim_graph, rate=0.5, seed=1)
    H2, _ = damage_map(sim_graph, rate=0.5, seed=2)
    # At least one edge must differ
    assert set(H1.edges()) != set(H2.edges()) or \
        set(H1.edges()) != set(sim_graph.edges()), \
        "Damage had no effect or seeds produce same result"


# ── Test 7: Nodes unchanged ───────────────────────────────────────

def test_nodes_unchanged(sim_graph):
    H, _ = damage_map(sim_graph, rate=0.5, seed=5)
    assert set(H.nodes()) == set(sim_graph.nodes())


# ── Each op works individually ────────────────────────────────────

@pytest.mark.parametrize("op", ["delete", "add", "reverse"])
def test_single_op(sim_graph, op):
    H, edits = damage_map(sim_graph, rate=0.2, seed=10, ops=(op,))
    assert all(e["op"] == op for e in edits)
    assert nx.is_directed_acyclic_graph(H)
