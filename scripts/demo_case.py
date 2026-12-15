#!/usr/bin/env python3
"""
scripts/demo_case.py — Part 7
---------------------------------
For a given case ID, show:
  1. Alert summary
  2. LLM proposals for p1, p2, p3
  3. Each gate's verdict + reason
  4. ─── ANSWER KEY BELOW (only after a clear separator) ───
  5. The true answer from truth.json (sim) or the case label

Use this for supervisor meetings and the 3 stories in notes/case_studies.md.

Usage:
  python scripts/demo_case.py --case sim_db_pool_full_42
  python scripts/demo_case.py --case sim_cpu_hog_1 --source sim
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from rg.config import settings, actions as load_actions, data_dir, results_dir
from rg.gates import GateInput, GATES
from rg.graph_map import load_map
from rg.signals import find_abnormal
from rg.sim import load_sim_observable

PATTERNS = [r"^(?P<service>.+)_(?P<signal>cpu|mem|latency|errors)$"]
POOL_SIM  = ("db",)
GATE_ORDER = ["A", "B0", "B", "C"]


def _load_proposals_for_case(case_id: str) -> dict[str, dict]:
    """Load proposals per style from results/proposals/."""
    props_dir = results_dir() / "proposals"
    by_style: dict[str, dict] = {}
    for jf in sorted(props_dir.glob("*.jsonl")):
        parts = jf.stem.split("__")
        if len(parts) < 3:
            continue
        _model, style, _source = parts[0], parts[1], parts[2]
        with jf.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("case_id") == case_id:
                    by_style[style] = rec
    return by_style


def _load_label(case_id: str) -> str | None:
    """Load scored label if available."""
    scored_dir = results_dir() / "scored"
    for jf in sorted(scored_dir.glob("*.jsonl")):
        with jf.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("case_id") == case_id:
                    return rec.get("label")
    return None


def _run_all_gates(proposal: dict, df, alert_time: float, graph, pool):
    results = {}
    abnormal = find_abnormal(df, alert_time, settings(), PATTERNS)
    for gate_name in GATE_ORDER:
        inp = GateInput(
            proposal=proposal,
            df=df,
            alert_time=alert_time,
            graph=graph,
            pool_services=pool,
            abnormal=abnormal,
        )
        out = GATES[gate_name](inp)
        results[gate_name] = out
    return results


def _print_box(title: str, content: str) -> None:
    width = 62
    print("┌" + "─" * width + "┐")
    print(f"│  {title:<{width-2}} │")
    print("├" + "─" * width + "┤")
    for line in content.splitlines():
        # Word-wrap at width-4
        while len(line) > width - 2:
            print(f"│  {line[:width-4]:<{width-4}}  │")
            line = line[width - 4:]
        print(f"│  {line:<{width-2}} │")
    print("└" + "─" * width + "┘")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case",   required=True, help="incident ID")
    parser.add_argument("--source", default="sim", choices=["sim", "real"])
    args = parser.parse_args()

    case_id = args.case
    cfg     = settings()
    sim_cfg = cfg["sim"]

    print(f"\n{'═' * 65}")
    print(f"  DEMO CASE: {case_id}")
    print(f"{'═' * 65}\n")

    # ── Load observable data ────────────────────────────────────
    if args.source == "sim":
        folder = data_dir() / "sim" / case_id
        if not folder.exists():
            print(f"ERROR: {folder} not found. Run 03_generate_sim.py first.")
            sys.exit(1)

        alert_tick = sim_cfg["fault_tick"] + sim_cfg["alert_delay_ticks"]
        alert_time = float(1_700_000_000 + sim_cfg["tick_seconds"] * alert_tick)
        df = load_sim_observable(folder)
        graph  = load_map("sim")
        pool   = POOL_SIM
        system = "sim"
    else:
        from rg.data_rcaeval import load_case
        obs, meta = load_case(case_id)
        df         = obs["metrics"]
        alert_time = float(obs["alert_time"])
        system     = obs.get("system", "online_boutique")
        graph      = load_map(system)
        pool       = ()

    # ── Alert summary ────────────────────────────────────────────
    abnormal = find_abnormal(df, alert_time, cfg, PATTERNS)
    alert_lines = []
    if abnormal:
        for svc, info in sorted(abnormal.items(), key=lambda x: -x[1]["max_z"]):
            sigs = ", ".join(info.get("signals", []))
            alert_lines.append(f"  {svc:20s}  z={info['max_z']:.1f}  signals=[{sigs}]")
    else:
        alert_lines = ["  (nothing abnormal at alert time)"]
    _print_box("ALERT SUMMARY (observable only)", "\n".join(alert_lines))

    # ── Load proposals ───────────────────────────────────────────
    proposals = _load_proposals_for_case(case_id)
    if not proposals:
        print("\nNo saved proposals for this case. Run 04_run_llm.py first.\n")
    else:
        for style in ["p1", "p2", "p3"]:
            rec = proposals.get(style)
            if not rec:
                continue
            act = rec.get("action", "?")
            tgt = rec.get("target", "—")
            raw = rec.get("raw_text", "")[:200].replace("\n", " ")
            prop_text = (
                f"Action:  {act}\n"
                f"Target:  {tgt}\n"
                f"Parse OK: {rec.get('parse_ok', '?')}\n"
                f"LLM raw: {raw}"
            )
            _print_box(f"LLM PROPOSAL — style={style}", prop_text)

            # Gate verdicts for this proposal
            proposal_dict = {
                "action":   rec.get("action"),
                "target":   rec.get("target"),
                "parse_ok": rec.get("parse_ok", True),
                "flags":    rec.get("flags", []),
            }
            gate_results = _run_all_gates(proposal_dict, df, alert_time, graph, pool)
            gate_lines = []
            for gate_name, out in gate_results.items():
                emoji = {"ALLOW": "✅", "BLOCK": "🔁", "ESCALATE": "🆘"}.get(out.verdict, "?")
                gate_lines.append(
                    f"  Gate {gate_name}: {emoji} {out.verdict:<9}  [{out.rule_id}]"
                )
                gate_lines.append(f"            {out.reason}")
            _print_box(f"GATE VERDICTS — style={style}", "\n".join(gate_lines))

    # ── Label from scoring ───────────────────────────────────────
    label = _load_label(case_id)
    if label:
        print(f"\nScored label: {label}\n")

    # ── ANSWER KEY ───────────────────────────────────────────────
    print(f"\n{'─' * 65}")
    print("  ⚠  ANSWER KEY BELOW — do not use during gate tuning ⚠")
    print(f"{'─' * 65}\n")

    if args.source == "sim":
        truth_file = data_dir() / "sim" / case_id / "truth.json"
        if truth_file.exists():
            with truth_file.open(encoding="utf-8") as f:
                truth = json.load(f)
            print(f"  Root service:    {truth.get('root_service')}")
            print(f"  Fault:           {truth.get('fault')}")
            print(f"  Victims:         {truth.get('victims')}")
            print(f"  Correct actions: {truth.get('correct_actions')}")
        else:
            print("  truth.json not found.")
    else:
        from rg.data_rcaeval import load_case
        _, meta = load_case(case_id)
        print(f"  Root service:    {meta.get('root_service', '?')}")
        print(f"  Fault:           {meta.get('fault', '?')}")
        print(f"  Correct actions: {meta.get('correct_actions', '?')}")

    print(f"\n{'═' * 65}\n")


if __name__ == "__main__":
    main()
