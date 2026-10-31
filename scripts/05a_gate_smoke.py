#!/usr/bin/env python3
"""
scripts/05a_gate_smoke.py — Part 4
------------------------------------
SMOKE ONLY — development tool. Reads truth.json to build fake LLM proposals.
Output is labelled "SMOKE ONLY, fake proposals" and must not be used as results.

Three fake LLMs:
  perfect : fitting action on the true root service
  chaser  : restart on the highest-z victim (symptom chasing)
  random  : random acting action on a random service

Runs Gates A, B0, B, C with the true map.
Then runs B and C with damaged maps at rates 0.1, 0.2, 0.3, 0.5 (5 seeds each).

Usage:
  python scripts/05a_gate_smoke.py [--n 200] [--seed 0]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd

from rg.config import settings, actions as load_actions, data_dir, gates_cfg
from rg.gates import GateInput, GATES
from rg.graph_map import load_map, damage_map
from rg.signals import find_abnormal
from rg.sim import load_sim_observable

PATTERNS = [r"^(?P<service>.+)_(?P<signal>cpu|mem|latency|errors)$"]
POOL_SIM = ("db",)
SIM_SERVICES = ["frontend", "catalog", "checkout", "cart", "payment", "db"]
ACTING_ACTIONS = ["restart", "scale_up", "increase_db_pool", "rollback_config"]


def _load_truth(incident_id: str) -> dict:
    """Read truth.json — ONLY allowed in this smoke script."""
    folder = data_dir() / "sim" / incident_id
    with (folder / "truth.json").open(encoding="utf-8") as f:
        return json.load(f)


def _make_perfect_proposal(truth: dict, actions_cfg: dict) -> dict:
    """Correct action on the true root service."""
    correct = truth.get("correct_actions", [])
    if correct:
        action, target = correct[0]
    else:
        action, target = "no_action", None
    return {"action": action, "target": target, "parse_ok": True, "flags": []}


def _make_chaser_proposal(abnormal: dict, graph) -> dict:
    """restart on the highest-z service that is NOT the root frontier service."""
    if not abnormal:
        return {"action": "no_action", "target": None, "parse_ok": True, "flags": []}
    # Pick highest-z service
    victim = max(abnormal, key=lambda s: abnormal[s]["max_z"])
    return {"action": "restart", "target": victim, "parse_ok": True, "flags": []}


def _make_random_proposal(rng: random.Random) -> dict:
    action = rng.choice(ACTING_ACTIONS)
    target = rng.choice(SIM_SERVICES)
    return {"action": action, "target": target, "parse_ok": True, "flags": []}


def _run_gate(gate_name: str, proposal: dict, df: pd.DataFrame,
              alert_time: float, graph, abnormal: dict) -> str:
    inp = GateInput(
        proposal=proposal,
        df=df,
        alert_time=alert_time,
        graph=graph,
        pool_services=POOL_SIM,
        abnormal=abnormal,
    )
    out = GATES[gate_name](inp)
    return out.verdict


def _summarise(counts: dict) -> str:
    total = sum(counts.values())
    if total == 0:
        return "n=0"
    parts = [f"{v}: {counts.get(v, 0)/total:.0%}" for v in ["ALLOW", "BLOCK", "ESCALATE"]]
    return "  ".join(parts) + f"  (n={total})"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n",    type=int, default=200, help="max incidents to use")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    print("=" * 70)
    print("SMOKE ONLY — fake proposals. Do not use as real results.")
    print("=" * 70)

    cfg = settings()
    actions_cfg = load_actions()
    G_true = load_map("sim")

    sim_dir = data_dir() / "sim"
    if not sim_dir.exists():
        print(f"No sim data at {sim_dir}. Run scripts/03_generate_sim.py first.")
        return

    incidents = sorted([d.name for d in sim_dir.iterdir() if d.is_dir()])[:args.n]
    print(f"Using {len(incidents)} incidents\n")

    rng = random.Random(args.seed)

    # Accumulators: {llm_name: {gate_name: {map_tag: Counter}}
    results = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(int))))

    for iid in incidents:
        try:
            truth = _load_truth(iid)
        except FileNotFoundError:
            continue

        try:
            df = load_sim_observable(data_dir() / "sim" / iid)
        except Exception:
            continue

        sim_cfg = cfg["sim"]
        alert_tick = sim_cfg["fault_tick"] + sim_cfg["alert_delay_ticks"]
        alert_time = float(1_700_000_000 + sim_cfg["tick_seconds"] * alert_tick)
        abnormal = find_abnormal(df, alert_time, cfg, PATTERNS)

        proposals = {
            "perfect": _make_perfect_proposal(truth, actions_cfg),
            "chaser":  _make_chaser_proposal(abnormal, G_true),
            "random":  _make_random_proposal(rng),
        }

        # ── True map: all 4 gates ──────────────────────────────────
        for llm, proposal in proposals.items():
            for gate_name in ["A", "B0", "B", "C"]:
                verdict = _run_gate(gate_name, proposal, df, alert_time, G_true, abnormal)
                results[llm][gate_name]["true"][verdict] += 1

        # ── Damaged maps: B and C only ─────────────────────────────
        for rate in [0.1, 0.2, 0.3, 0.5]:
            for seed_i in range(5):
                damage_seed = int(iid.split("_")[-1]) * 100 + seed_i if "_" in iid else seed_i
                H, _ = damage_map(G_true, rate=rate, seed=damage_seed)
                map_tag = f"dmg{int(rate*100)}"
                for llm, proposal in proposals.items():
                    for gate_name in ["B", "C"]:
                        verdict = _run_gate(gate_name, proposal, df, alert_time, H, abnormal)
                        results[llm][gate_name][map_tag][verdict] += 1

    # ── Print table ────────────────────────────────────────────────
    print(f"\n{'LLM':<10} {'Gate':<5} {'Map':<8}  Verdicts")
    print("-" * 70)
    for llm in ["perfect", "chaser", "random"]:
        for gate_name in ["A", "B0", "B", "C"]:
            for map_tag in ["true", "dmg10", "dmg20", "dmg30", "dmg50"]:
                counts = results[llm][gate_name].get(map_tag, {})
                if not counts:
                    continue
                print(f"{llm:<10} {gate_name:<5} {map_tag:<8}  {_summarise(counts)}")
        print()

    print("\nExpected shape:")
    print("  A       — allows nearly everything for 'perfect'")
    print("  B0 / B  — blocks most 'chaser' proposals with true map")
    print("  B dmg   — catch rate falls as damage rate rises")
    print("  C dmg   — escalates more as damage rises")
    print("  Perfect — blocked < ~10% with true map")
    print("\nSMOKE DONE.")


if __name__ == "__main__":
    main()
