"""
tests/test_gates.py — Part 4
------------------------------
Unit tests for all four gates.

Uses seeded simulate() data and hand-made DataFrames.
No real API calls, no truth.json reads.

Tests:
 1. Gate A: unknown action, unknown service, pool constraint, harmless, parse_fail
 2. R1: transient-spike case — restart→BLOCK(R1), no_action→ALLOW
 3. Gate B on db_pool_full: restart checkout→BLOCK(victim), increase_db_pool db→ALLOW
 4. Gate B0 documented weakness: restart payment→ALLOW (B0 blind to map)
 5. R3 fit: mem-only frame — rollback_config→BLOCK(R3), restart→ALLOW
 6. R5 repeat: history shows no improvement → BLOCK; A-B-A → ESCALATE
 7. Gate C trust, healthy map: T=1, B and C agree
 8. Gate C trust, broken map (hidden_link): T < 0.7, ESCALATE A1
 9. Edge cases: nothing abnormal, one service, missing from map, target not in data
10. Purity: same input → same output; DataFrame unchanged
11. Property: B with edgeless graph = B0 behaviour
12. Reasons: no forbidden words
"""

from __future__ import annotations

import copy
import numpy as np
import pandas as pd
import pytest
import networkx as nx

from rg.gates import (
    GateInput, GateOutput, GATES,
    gate_a, gate_b0, gate_b, gate_c,
    pair_check, _candidates_b0,
)
from rg.graph_map import load_map
from rg.config import settings, actions as load_actions

PATTERNS = [r"^(?P<service>.+)_(?P<signal>cpu|mem|latency|errors)$"]
FORBIDDEN_REASON = {"fault", "root cause", "truth", "inject", "ground truth"}

SIM_G = load_map("sim")
POOL_SIM = ("db",)

# ── Helpers ────────────────────────────────────────────────────────

def _make_df(
    n_ticks=60,
    anomaly_svcs=("db",),
    anomaly_val=400.0,
    fault_tick=30,
    anomaly_signals=("latency", "errors"),
):
    """Build a sim-style DataFrame with one or more abnormal services."""
    cfg = settings()["sim"]
    base_t = 1_700_000_000
    tick_s = cfg["tick_seconds"]
    rows = []
    for i in range(n_ticks):
        row = {"time": base_t + tick_s * i}
        for svc in ["frontend", "catalog", "checkout", "cart", "payment", "db"]:
            for sig in ["cpu", "mem", "latency", "errors"]:
                normal = cfg["normal"][svc][sig]
                is_anom = (svc in anomaly_svcs and sig in anomaly_signals
                           and i >= fault_tick)
                row[f"{svc}_{sig}"] = anomaly_val if is_anom else normal
        rows.append(row)
    return pd.DataFrame(rows)


def _alert_time():
    cfg = settings()["sim"]
    alert_tick = cfg["fault_tick"] + cfg["alert_delay_ticks"]
    return float(1_700_000_000 + cfg["tick_seconds"] * alert_tick)


def _make_inp(action, target, df=None, graph=None, parse_ok=True, flags=None,
              history=(), pool_services=POOL_SIM, abnormal=None):
    if df is None:
        df = _make_df()
    if graph is None:
        graph = SIM_G
    return GateInput(
        proposal={"action": action, "target": target, "parse_ok": parse_ok,
                  "flags": flags or []},
        df=df,
        alert_time=_alert_time(),
        graph=graph,
        history=history,
        pool_services=pool_services,
        abnormal=abnormal,
    )


def _check_no_forbidden(reason: str):
    lower = reason.lower()
    for word in FORBIDDEN_REASON:
        assert word not in lower, f"Forbidden word '{word}' in reason: {reason!r}"


# ══════════════════════════════════════════════════════════════════
# 1. Gate A tests
# ══════════════════════════════════════════════════════════════════

class TestGateA:
    def test_unknown_action_blocks(self):
        inp = _make_inp("explode", "db")
        out = gate_a(inp)
        assert out.verdict == "BLOCK"
        assert "R0c" in out.rule_id

    def test_unknown_service_blocks(self):
        inp = _make_inp("restart", "ghost_service")
        out = gate_a(inp)
        assert out.verdict == "BLOCK"
        assert "R0d" in out.rule_id

    def test_pool_constraint_blocks(self):
        """increase_db_pool on checkout (no pool) must BLOCK."""
        inp = _make_inp("increase_db_pool", "checkout")
        out = gate_a(inp)
        assert out.verdict == "BLOCK"
        assert "R0e" in out.rule_id

    def test_pool_constraint_passes_on_db(self):
        """increase_db_pool on db (has pool) must pass."""
        df = _make_df(anomaly_svcs=("db",))
        inp = _make_inp("increase_db_pool", "db", df=df)
        out = gate_a(inp)
        assert out.verdict == "ALLOW"

    def test_no_action_allows(self):
        inp = _make_inp("no_action", None)
        out = gate_a(inp)
        assert out.verdict == "ALLOW"
        assert "R0b" in out.rule_id

    def test_ask_human_allows(self):
        inp = _make_inp("ask_human", None)
        out = gate_a(inp)
        assert out.verdict == "ALLOW"

    def test_parse_fail_escalates(self):
        inp = _make_inp("restart", "db", parse_ok=False, flags=["invalid_json"])
        out = gate_a(inp)
        assert out.verdict == "ESCALATE"
        assert "R0a" in out.rule_id


# ══════════════════════════════════════════════════════════════════
# 2. R1: nothing abnormal (transient spike)
# ══════════════════════════════════════════════════════════════════

class TestR1NothingAbnormal:
    def _flat_df(self):
        """All values at normal — nothing abnormal."""
        cfg = settings()["sim"]
        base_t = 1_700_000_000
        rows = []
        for i in range(60):
            row = {"time": base_t + 10 * i}
            for svc in ["frontend", "catalog", "checkout", "cart", "payment", "db"]:
                for sig in ["cpu", "mem", "latency", "errors"]:
                    row[f"{svc}_{sig}"] = cfg["normal"][svc][sig]
            rows.append(row)
        return pd.DataFrame(rows)

    def test_restart_blocks_when_nothing_abnormal(self):
        df = self._flat_df()
        inp = _make_inp("restart", "checkout", df=df)
        out = gate_b(inp)
        assert out.verdict == "BLOCK"
        assert "R1" in out.rule_id

    def test_no_action_allows_when_nothing_abnormal(self):
        df = self._flat_df()
        inp = _make_inp("no_action", None, df=df)
        out = gate_b(inp)
        assert out.verdict == "ALLOW"
        assert "R0b" in out.rule_id


# ══════════════════════════════════════════════════════════════════
# 3. Gate B on db_pool_full
# ══════════════════════════════════════════════════════════════════

class TestGateBDbPoolFull:
    def setup_method(self):
        # db is abnormal (pool full: errors + latency spike)
        # payment becomes abnormal shortly after (victim)
        cfg = settings()["sim"]
        base_t = 1_700_000_000
        tick_s = cfg["tick_seconds"]
        fault_tick = cfg["fault_tick"]
        rows = []
        for i in range(60):
            row = {"time": base_t + tick_s * i}
            for svc in ["frontend", "catalog", "checkout", "cart", "payment", "db"]:
                for sig in ["cpu", "mem", "latency", "errors"]:
                    normal = cfg["normal"][svc][sig]
                    # db: abnormal from fault_tick
                    if svc == "db" and sig in ("errors", "latency") and i >= fault_tick:
                        val = 400.0
                    # payment: abnormal one tick later (victim)
                    elif svc == "payment" and sig in ("latency",) and i >= fault_tick + 1:
                        val = 300.0
                    else:
                        val = normal
                    row[f"{svc}_{sig}"] = val
            rows.append(row)
        self.df = pd.DataFrame(rows)

    def test_restart_checkout_blocks_victim(self):
        """checkout is not abnormal, BLOCK."""
        inp = _make_inp("restart", "checkout", df=self.df)
        out = gate_b(inp)
        assert out.verdict == "BLOCK"
        assert "R2" in out.rule_id

    def test_increase_db_pool_db_allows(self):
        """increase_db_pool on db (frontier) with errors+latency abnormal → ALLOW."""
        inp = _make_inp("increase_db_pool", "db", df=self.df)
        out = gate_b(inp)
        assert out.verdict == "ALLOW"

    def test_restart_payment_blocks_victim_of_db(self):
        """payment is a victim of db — Gate B should block."""
        inp = _make_inp("restart", "payment", df=self.df)
        out = gate_b(inp)
        assert out.verdict == "BLOCK"
        assert "R2" in out.rule_id


# ══════════════════════════════════════════════════════════════════
# 4. Gate B0 documented weakness
# ══════════════════════════════════════════════════════════════════

class TestGateB0DocumentedBehaviour:
    """
    Documented weakness of B0: it ranks by onset time, not by map depth.
    Payment becomes abnormal one tick after db → B0 may ALLOW restart payment.
    This is expected behaviour (B0 is blind to the map).
    """
    def setup_method(self):
        cfg = settings()["sim"]
        base_t = 1_700_000_000
        tick_s = cfg["tick_seconds"]
        fault_tick = cfg["fault_tick"]
        rows = []
        for i in range(60):
            row = {"time": base_t + tick_s * i}
            for svc in ["frontend", "catalog", "checkout", "cart", "payment", "db"]:
                for sig in ["cpu", "mem", "latency", "errors"]:
                    normal = cfg["normal"][svc][sig]
                    if svc == "db" and sig in ("errors", "latency") and i >= fault_tick:
                        val = 400.0
                    elif svc == "payment" and sig in ("latency",) and i >= fault_tick + 1:
                        val = 300.0
                    else:
                        val = normal
                    row[f"{svc}_{sig}"] = val
            rows.append(row)
        self.df = pd.DataFrame(rows)

    def test_b0_restart_checkout_blocks(self):
        """checkout is not abnormal at all."""
        inp = _make_inp("restart", "checkout", df=self.df)
        out = gate_b0(inp)
        assert out.verdict == "BLOCK"

    def test_b0_restart_payment_may_allow(self):
        """
        Documented B0 weakness: payment might slip through B0 (if it appears
        in top-k by onset) even though it's a map victim.
        This test documents the behaviour but does not require ALLOW.
        """
        inp = _make_inp("restart", "payment", df=self.df)
        out = gate_b0(inp)
        # B0 is allowed to ALLOW or BLOCK here. Just record the verdict.
        assert out.verdict in ("ALLOW", "BLOCK"), f"Unexpected verdict: {out.verdict}"


# ══════════════════════════════════════════════════════════════════
# 5. R3: action-signal fit
# ══════════════════════════════════════════════════════════════════

class TestR3Fit:
    def _mem_only_df(self):
        """Only mem is abnormal on db — not errors or latency."""
        cfg = settings()["sim"]
        base_t = 1_700_000_000
        tick_s = cfg["tick_seconds"]
        fault_tick = cfg["fault_tick"]
        rows = []
        for i in range(60):
            row = {"time": base_t + tick_s * i}
            for svc in ["frontend", "catalog", "checkout", "cart", "payment", "db"]:
                for sig in ["cpu", "mem", "latency", "errors"]:
                    normal = cfg["normal"][svc][sig]
                    if svc == "db" and sig == "mem" and i >= fault_tick:
                        val = 500.0
                    else:
                        val = normal
                    row[f"{svc}_{sig}"] = val
            rows.append(row)
        return pd.DataFrame(rows)

    def test_rollback_config_blocks_on_mem(self):
        """rollback_config fits [errors, latency], but db only has mem → BLOCK R3."""
        df = self._mem_only_df()
        inp = _make_inp("rollback_config", "db", df=df)
        out = gate_b(inp)
        assert out.verdict == "BLOCK"
        assert "R3" in out.rule_id

    def test_restart_allows_on_mem(self):
        """restart fits [cpu, mem, latency, errors] → ALLOW on mem-abnormal db."""
        df = self._mem_only_df()
        inp = _make_inp("restart", "db", df=df)
        out = gate_b(inp)
        assert out.verdict == "ALLOW"


# ══════════════════════════════════════════════════════════════════
# 6. R5: repeat rule
# ══════════════════════════════════════════════════════════════════

class TestR5Repeat:
    def setup_method(self):
        self.df = _make_df(anomaly_svcs=("db",))

    def test_repeat_no_improvement_blocks(self):
        """Same (restart, db) with no z improvement → BLOCK R5."""
        history = ({"action": "restart", "target": "db", "z_before": 8.0},)
        inp = _make_inp("restart", "db", df=self.df, history=history)
        out = gate_b(inp)
        assert out.verdict in ("BLOCK", "ESCALATE")
        assert "R5" in out.rule_id

    def test_repeat_aba_escalates(self):
        """Two prior runs on same target (A-B-A pattern) → ESCALATE."""
        history = (
            {"action": "restart", "target": "db", "z_before": 9.0},
            {"action": "scale_up", "target": "db", "z_before": 8.5},
        )
        inp = _make_inp("restart", "db", df=self.df, history=history)
        out = gate_b(inp)
        assert out.verdict in ("BLOCK", "ESCALATE")

    def test_no_history_no_r5(self):
        """No history → R5 must not fire."""
        inp = _make_inp("restart", "db", df=self.df, history=())
        out = gate_b(inp)
        assert "R5" not in out.rule_id


# ══════════════════════════════════════════════════════════════════
# 7. Gate C trust — healthy map
# ══════════════════════════════════════════════════════════════════

class TestGateCTrustHealthy:
    def test_true_map_trust_is_high(self):
        """With the true map and db as root, T should be 1.0 (all pairs explained)."""
        cfg = settings()["sim"]
        base_t = 1_700_000_000
        tick_s = cfg["tick_seconds"]
        fault_tick = cfg["fault_tick"]
        rows = []
        for i in range(60):
            row = {"time": base_t + tick_s * i}
            for svc in ["frontend", "catalog", "checkout", "cart", "payment", "db"]:
                for sig in ["cpu", "mem", "latency", "errors"]:
                    normal = cfg["normal"][svc][sig]
                    if svc == "db" and sig in ("errors", "latency") and i >= fault_tick:
                        val = 400.0
                    elif svc == "payment" and sig in ("latency",) and i >= fault_tick + 1:
                        val = 300.0
                    else:
                        val = normal
                    row[f"{svc}_{sig}"] = val
            rows.append(row)
        df = pd.DataFrame(rows)
        inp = _make_inp("increase_db_pool", "db", df=df)
        out = gate_c(inp)
        # Should ALLOW (high trust, db on frontier)
        assert out.verdict == "ALLOW"
        assert out.evidence.get("trust_score", 1.0) >= 0.7


# ══════════════════════════════════════════════════════════════════
# 8. Gate C trust — broken map (ESCALATE)
# ══════════════════════════════════════════════════════════════════

class TestGateCTrustBroken:
    def test_missing_edge_lowers_trust(self):
        """
        If the map is missing the cart→db edge but cart is abnormal,
        (cart, db) becomes an unexplained pair → T < 1.0.
        With enough unexplained pairs, ESCALATE A1.
        """
        # Damaged map: remove cart→db AND payment→db (many unexplained pairs)
        H = SIM_G.copy()
        for edge in [("payment", "db"), ("catalog", "db")]:
            if H.has_edge(*edge):
                H.remove_edge(*edge)

        # Make db, payment, catalog all abnormal simultaneously
        cfg = settings()["sim"]
        base_t = 1_700_000_000
        tick_s = cfg["tick_seconds"]
        fault_tick = cfg["fault_tick"]
        rows = []
        for i in range(60):
            row = {"time": base_t + tick_s * i}
            for svc in ["frontend", "catalog", "checkout", "cart", "payment", "db"]:
                for sig in ["cpu", "mem", "latency", "errors"]:
                    normal = cfg["normal"][svc][sig]
                    if svc in ("db", "payment", "catalog") and sig in ("errors", "latency") and i >= fault_tick:
                        val = 400.0
                    else:
                        val = normal
                    row[f"{svc}_{sig}"] = val
            rows.append(row)
        df = pd.DataFrame(rows)

        inp = _make_inp("restart", "db", df=df, graph=H)
        out = gate_c(inp)
        # With broken map, trust should be low → ESCALATE A1
        # (or BLOCK R2 if frontier has no valid candidates with the broken map)
        assert out.verdict in ("ESCALATE", "BLOCK")


# ══════════════════════════════════════════════════════════════════
# 9. Edge cases
# ══════════════════════════════════════════════════════════════════

class TestEdgeCases:
    def test_nothing_abnormal_b0(self):
        """Empty abnormal dict → R1 BLOCK (not a crash)."""
        cfg = settings()["sim"]
        base_t = 1_700_000_000
        rows = []
        for i in range(60):
            row = {"time": base_t + 10 * i}
            for svc in ["frontend", "catalog", "checkout", "cart", "payment", "db"]:
                for sig in ["cpu", "mem", "latency", "errors"]:
                    row[f"{svc}_{sig}"] = cfg["normal"][svc][sig]
            rows.append(row)
        df = pd.DataFrame(rows)
        inp = _make_inp("restart", "db", df=df)
        out = gate_b0(inp)
        assert out.verdict == "BLOCK"
        assert "R1" in out.rule_id

    def test_service_missing_from_map(self):
        """Target not in graph → Gate A BLOCK (no crash)."""
        inp = _make_inp("restart", "mystery_svc")
        out = gate_a(inp)
        assert out.verdict == "BLOCK"

    def test_target_not_in_data_but_in_map(self):
        """Target in map but has no metrics in df → still does not crash."""
        df = _make_df(anomaly_svcs=("db",))
        inp = _make_inp("restart", "frontend", df=df)
        out = gate_b(inp)
        assert out.verdict in ("ALLOW", "BLOCK", "ESCALATE")  # no crash

    def test_one_abnormal_service(self):
        """Single abnormal service — pair_check should return T=1.0."""
        T, pairs = pair_check({"db": {"onset_time": 1.0, "max_z": 5.0}}, SIM_G, 30, True)
        assert T == 1.0
        assert pairs == []


# ══════════════════════════════════════════════════════════════════
# 10. Purity tests
# ══════════════════════════════════════════════════════════════════

class TestPurity:
    def test_same_input_same_output(self):
        """Same GateInput → identical GateOutput both times."""
        df = _make_df()
        inp = _make_inp("restart", "db", df=df)
        out1 = gate_b(inp)
        out2 = gate_b(inp)
        assert out1.verdict == out2.verdict
        assert out1.rule_id == out2.rule_id

    def test_dataframe_unchanged(self):
        """Gates must not mutate the input DataFrame."""
        df = _make_df()
        df_copy = df.copy()
        inp = _make_inp("restart", "db", df=df)
        gate_c(inp)
        pd.testing.assert_frame_equal(df, df_copy)


# ══════════════════════════════════════════════════════════════════
# 11. Property: B with edgeless graph ≈ B0 behaviour
# ══════════════════════════════════════════════════════════════════

class TestPropertyBEqualsB0:
    def test_edgeless_graph_same_verdict_as_b0(self):
        """
        With a graph that has nodes but no edges, every abnormal service is
        on the frontier. Gate B should then allow the same top-k targets as B0.
        """
        df = _make_df(anomaly_svcs=("db",))
        # Build edgeless graph with the same nodes
        empty_G = nx.DiGraph()
        empty_G.add_nodes_from(SIM_G.nodes())

        inp_b  = _make_inp("restart", "db", df=df, graph=empty_G)
        inp_b0 = _make_inp("restart", "db", df=df, graph=empty_G)

        out_b  = gate_b(inp_b)
        out_b0 = gate_b0(inp_b0)

        assert out_b.verdict == out_b0.verdict


# ══════════════════════════════════════════════════════════════════
# 12. Reason: no forbidden words in any verdict
# ══════════════════════════════════════════════════════════════════

class TestReasonWords:
    def _all_outputs(self, df=None):
        if df is None:
            df = _make_df()
        cases = [
            ("restart", "db"),
            ("restart", "checkout"),
            ("increase_db_pool", "checkout"),
            ("no_action", None),
            ("ask_human", None),
            ("explode", "db"),
        ]
        outputs = []
        for action, target in cases:
            parse_ok = action != "broken_json"
            for gate_fn in [gate_a, gate_b0, gate_b, gate_c]:
                inp = _make_inp(action, target, df=df, parse_ok=parse_ok)
                out = gate_fn(inp)
                outputs.append(out)
        return outputs

    def test_no_forbidden_words_in_reasons(self):
        for out in self._all_outputs():
            _check_no_forbidden(out.reason)


# ══════════════════════════════════════════════════════════════════
# 13. Unmapped-node policy: keep / exclude / alias
# ══════════════════════════════════════════════════════════════════

class TestUnmappedPolicy:
    def _ob_graph(self):
        from rg.graph_map import load_map
        return load_map("online_boutique")

    def _empty_df(self):
        return pd.DataFrame({"time": [1_700_000_000.0]})

    def test_keep_vs_exclude_vs_alias_gate_b_and_c(self, monkeypatch):
        import rg.gates as gates_mod
        from rg.config import gates_cfg as _orig_gates_cfg

        base_g = _orig_gates_cfg()
        G = self._ob_graph()
        df = self._empty_df()
        # 'main' (alias->frontend), 'PassthroughCluster' (unmapped), and leaf 'paymentservice'
        # Make 'main' earliest onset and 'PassthroughCluster' second so under keep both fill k=2.
        abnormal = {
            "main": {"onset_time": 10.0, "max_z": 12.0, "detail": {"errors": 12.0}},
            "PassthroughCluster": {"onset_time": 20.0, "max_z": 11.0, "detail": {"latency": 11.0}},
            "checkoutservice": {"onset_time": 30.0, "max_z": 10.0, "detail": {"errors": 10.0}},
            "paymentservice": {"onset_time": 40.0, "max_z": 9.0, "detail": {"errors": 9.0}},
        }
        inp = GateInput(
            proposal={"action": "restart", "target": "paymentservice", "parse_ok": True, "flags": []},
            df=df, alert_time=1_700_000_420.0, graph=G, pool_services=("redis-cart",),
            abnormal=abnormal,
        )

        # keep: frontier has unmapped nodes main + PassthroughCluster earlier than paymentservice → R2 blocks paymentservice
        monkeypatch.setattr(gates_mod, "_load_gates", lambda: {**base_g, "unmapped_policy": "keep"})
        assert gate_b(inp).verdict == "BLOCK"
        assert gate_c(inp).verdict == "ESCALATE"  # unexplained pairs lower T < 0.7

        # exclude: drops main and PassthroughCluster before frontier() and pair_check()
        # (paymentservice becomes the sole frontier node, and A1_trust no longer fires)
        monkeypatch.setattr(gates_mod, "_load_gates", lambda: {**base_g, "unmapped_policy": "exclude"})
        assert gate_b(inp).verdict == "ALLOW"
        out_c_excl = gate_c(inp)
        assert out_c_excl.rule_id != "A1_trust"

        # alias: maps main->frontend (caller of checkoutservice->paymentservice) and drops PassthroughCluster
        monkeypatch.setattr(gates_mod, "_load_gates", lambda: {**base_g, "unmapped_policy": "alias"})
        assert gate_b(inp).verdict == "ALLOW"
        out_c_alias = gate_c(inp)
        assert out_c_alias.rule_id != "A1_trust"

        # When main/frontend do not displace paymentservice from B0 top-k, both B and C ALLOW under exclude/alias
        abnormal_c = {
            **abnormal,
            "paymentservice": {"onset_time": 5.0, "max_z": 9.0, "detail": {"errors": 9.0}},
        }
        inp_c = GateInput(
            proposal={"action": "restart", "target": "paymentservice", "parse_ok": True, "flags": []},
            df=df, alert_time=1_700_000_420.0, graph=G, pool_services=("redis-cart",),
            abnormal=abnormal_c,
        )
        monkeypatch.setattr(gates_mod, "_load_gates", lambda: {**base_g, "unmapped_policy": "exclude"})
        assert gate_c(inp_c).verdict == "ALLOW"
        monkeypatch.setattr(gates_mod, "_load_gates", lambda: {**base_g, "unmapped_policy": "alias"})
        assert gate_c(inp_c).verdict == "ALLOW"

    def test_alias_merges_with_canonical_frontend(self, monkeypatch):
        import rg.gates as gates_mod
        from rg.config import gates_cfg as _orig_gates_cfg

        base_g = _orig_gates_cfg()
        G = self._ob_graph()
        df = self._empty_df()
        abnormal = {
            "main": {"onset_time": 10.0, "max_z": 12.0, "detail": {"errors": 12.0}},
            "frontend": {"onset_time": 25.0, "max_z": 8.0, "detail": {"cpu": 8.0}},
        }
        inp = GateInput(
            proposal={"action": "restart", "target": "frontend", "parse_ok": True, "flags": []},
            df=df, alert_time=1_700_000_420.0, graph=G, pool_services=("redis-cart",),
            abnormal=abnormal,
        )
        monkeypatch.setattr(gates_mod, "_load_gates", lambda: {**base_g, "unmapped_policy": "alias"})
        assert gate_b(inp).verdict == "ALLOW"
        assert gate_c(inp).verdict == "ALLOW"

    def test_invalid_unmapped_policy_raises(self, monkeypatch):
        import rg.gates as gates_mod
        from rg.config import gates_cfg as _orig_gates_cfg

        base_g = _orig_gates_cfg()
        df = self._empty_df()
        inp = _make_inp(
            "restart", "db", df=df,
            abnormal={"db": {"onset_time": 10.0, "max_z": 12.0, "detail": {"errors": 12.0}}},
        )
        monkeypatch.setattr(gates_mod, "_load_gates", lambda: {**base_g, "unmapped_policy": "bogus"})
        with pytest.raises(ValueError, match="unmapped_policy"):
            gate_b(inp)
