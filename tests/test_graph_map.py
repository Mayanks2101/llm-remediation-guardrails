"""
tests/test_graph_map.py  — Part 1
-----------------------------------
Tests for src/rg/graph_map.py.

Verifies:
  - Both maps load without error.
  - Basic graph properties (nodes, edges, connectivity).
  - find_root_candidates() returns plausible results.
  - damage_map() produces graphs of the right size.
"""

from __future__ import annotations

import networkx as nx
import pytest

from rg.graph_map import (
    load_map,
    find_root_candidates,
    damage_map,
    downstream_of,
    upstream_of,
)


class TestLoadMap:
    def test_online_boutique_loads(self):
        G = load_map("online_boutique")
        assert isinstance(G, nx.DiGraph)

    def test_sock_shop_loads(self):
        G = load_map("sock_shop")
        assert isinstance(G, nx.DiGraph)

    def test_sim_loads(self):
        G = load_map("sim")
        assert isinstance(G, nx.DiGraph)

    def test_unknown_system_raises(self):
        with pytest.raises(ValueError):
            load_map("unknown_system_xyz")

    def test_online_boutique_has_frontend(self):
        G = load_map("online_boutique")
        assert "frontend" in G.nodes

    def test_sock_shop_has_front_end(self):
        G = load_map("sock_shop")
        assert "front-end" in G.nodes

    def test_sim_has_six_services(self):
        G = load_map("sim")
        assert len(G.nodes) == 6

    def test_sim_edges_correct(self):
        """frontend→catalog, frontend→checkout, checkout→payment, payment→db"""
        G = load_map("sim")
        assert G.has_edge("frontend", "catalog")
        assert G.has_edge("frontend", "checkout")
        assert G.has_edge("checkout", "payment")
        assert G.has_edge("payment", "db")

    def test_graph_is_dag(self):
        """All maps should be DAGs (no circular dependencies)."""
        for system in ["online_boutique", "sock_shop", "sim"]:
            G = load_map(system)
            assert nx.is_directed_acyclic_graph(G), f"{system} map contains a cycle"


class TestGraphQueries:
    def setup_method(self):
        self.G = load_map("sim")

    def test_downstream_of_frontend(self):
        """frontend calls everything downstream."""
        ds = downstream_of("frontend", self.G)
        assert "db" in ds  # transitive: frontend→checkout→payment→db

    def test_upstream_of_db(self):
        """db is called by payment, checkout, frontend (transitively)."""
        us = upstream_of("db", self.G)
        assert "payment" in us
        assert "frontend" in us

    def test_downstream_of_leaf_is_empty(self):
        ds = downstream_of("db", self.G)
        assert ds == set()

    def test_upstream_of_root_is_empty(self):
        us = upstream_of("frontend", self.G)
        assert us == set()


class TestFindRootCandidates:
    def setup_method(self):
        self.G = load_map("sim")

    def test_single_root_found(self):
        """If only db is abnormal, it should be the root candidate."""
        candidates = find_root_candidates(["db"], self.G)
        assert "db" in candidates

    def test_victim_not_root(self):
        """If payment and db are abnormal, db is deeper → root candidate."""
        candidates = find_root_candidates(["payment", "db"], self.G)
        assert candidates[0] == "db"

    def test_all_abnormal_fallback(self):
        """If all services abnormal and map is ambiguous, returns non-empty list."""
        all_svcs = list(self.G.nodes)
        candidates = find_root_candidates(all_svcs, self.G)
        assert len(candidates) > 0

    def test_empty_abnormal_returns_empty(self):
        candidates = find_root_candidates([], self.G)
        assert candidates == []


class TestDamageMap:
    def setup_method(self):
        self.G = load_map("sim")
        self.original_edges = set(self.G.edges())

    def test_delete_reduces_edges(self):
        """delete op must remove at least one edge."""
        H, edits = damage_map(self.G, rate=0.3, seed=1, ops=("delete",))
        assert len(H.edges()) < len(self.original_edges)

    def test_add_increases_edges(self):
        """add op must insert at least one edge."""
        H, edits = damage_map(self.G, rate=0.3, seed=1, ops=("add",))
        assert len(H.edges()) > len(self.original_edges)

    def test_original_unchanged(self):
        """damage_map must not mutate the original graph."""
        damage_map(self.G, rate=0.5, seed=1, ops=("delete",))
        assert set(self.G.edges()) == self.original_edges

    def test_zero_fraction_still_applies_one_edit(self):
        """rate=0.0 → k=max(1,0)=1 edit still applied."""
        H, edits = damage_map(self.G, rate=0.0, seed=1)
        assert len(edits) == 1

    def test_result_is_dag(self):
        import networkx as nx
        H, _ = damage_map(self.G, rate=0.5, seed=42)
        assert nx.is_directed_acyclic_graph(H)

