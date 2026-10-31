#!/usr/bin/env python3
"""
scripts/05_run_gates.py — Part 4
----------------------------------
Replay saved proposals through the gates (no LLM calls).

Usage:
  python scripts/05_run_gates.py --model cheap --styles p1,p2,p3 \
      --source both --gates A,B0,B,C --split dev --map true
  python scripts/05_run_gates.py --model cheap --styles p3 \
      --source both --gates B,C --split dev --map saved_damaged

Options:
  --model       cheap | strong
  --styles      comma-separated: p1,p2,p3
  --source      real | sim | both
  --gates       comma-separated: A,B0,B,C
  --split       dev | test | all   (test requires --allow-test)
  --map         true | saved_damaged
  --allow-test  required to run on test split

Output: results/gate_outputs/{model}__{style}__{source}__{gate}__{map}.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd

from rg.config import settings, actions as load_actions, data_dir, results_dir
from rg.gates import GateInput, GATES
from rg.graph_map import load_map
from rg.sim import load_sim_observable
from rg.signals import find_abnormal

PATTERNS = [r"^(?P<service>.+)_(?P<signal>cpu|mem|latency|errors)$"]
POOL_SERVICES = {
    "sim":            ("db",),
    "online_boutique": ("redis-cart",),
    "sock_shop":      ("catalogue-db", "carts-db", "orders-db", "user-db"),
}


def _load_proposals(proposals_dir: Path, model: str, styles: list[str],
                    source: str, split: str) -> list[dict]:
    records = []
    for jsonl_file in sorted(proposals_dir.glob(f"{model}__*.jsonl")):
        parts = jsonl_file.stem.split("__")
        if len(parts) < 3:
            continue
        file_model, file_style, file_source = parts[0], parts[1], parts[2]
        if file_style not in styles:
            continue
        if source != "both" and file_source != source:
            continue
        with jsonl_file.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                rec["_file_style"]  = file_style
                rec["_file_source"] = file_source
                if split != "all" and rec.get("split") != split:
                    continue
                records.append(rec)
    return records


def _get_df_and_meta(record: dict) -> tuple[pd.DataFrame, float, str]:
    cfg = settings()
    src = record["source"]
    case_id = record["case_id"]

    if src == "sim":
        sim_cfg = cfg["sim"]
        alert_tick = sim_cfg["fault_tick"] + sim_cfg["alert_delay_ticks"]
        alert_time = float(1_700_000_000 + sim_cfg["tick_seconds"] * alert_tick)
        folder = data_dir() / "sim" / case_id
        df = load_sim_observable(folder)
        system = "sim"
        return df, alert_time, system

    else:
        from rg.data_rcaeval import load_case
        obs, _ = load_case(case_id)
        df = obs["metrics"]
        alert_time = float(obs["alert_time"])
        system = obs.get("system", "online_boutique")
        return df, alert_time, system


def _get_graph(system: str, case_id: str, map_mode: str) -> object:
    if map_mode == "true":
        return load_map(system)

    # saved_damaged: load from results/damaged_maps/{case_id}.json
    from rg.graph_map import load_map
    damaged_path = results_dir() / "damaged_maps" / f"{case_id}.json"
    if damaged_path.exists():
        import networkx as nx
        with damaged_path.open(encoding="utf-8") as f:
            data = json.load(f)
        G = nx.DiGraph()
        nodes = load_map(system).nodes()
        G.add_nodes_from(nodes)
        G.add_edges_from(data["edges"])
        return G
    # Fallback to true map if no saved damaged map
    return load_map(system)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",      default="cheap")
    parser.add_argument("--styles",     default="p1,p2,p3")
    parser.add_argument("--source",     default="sim")
    parser.add_argument("--gates",      default="A,B0,B,C")
    parser.add_argument("--split",      default="dev")
    parser.add_argument("--map",        default="true")
    parser.add_argument("--allow-test", action="store_true")
    args = parser.parse_args()

    if args.split == "test" and not args.allow_test:
        print("ERROR: --split test requires --allow-test. Week 4 never uses test split.")
        sys.exit(1)

    styles     = [s.strip() for s in args.styles.split(",")]
    gate_names = [g.strip() for g in args.gates.split(",")]

    proposals_dir  = results_dir() / "proposals"
    gate_out_dir   = results_dir() / "gate_outputs"
    gate_out_dir.mkdir(parents=True, exist_ok=True)

    records = _load_proposals(proposals_dir, args.model, styles, args.source, args.split)
    print(f"Loaded {len(records)} proposals")

    cfg = settings()

    for gate_name in gate_names:
        if gate_name not in GATES:
            print(f"Unknown gate: {gate_name}")
            continue
        gate_fn = GATES[gate_name]

        # Group by (style, source) for output file
        by_combo: dict[tuple, list] = {}
        for rec in records:
            key = (rec["_file_style"], rec["_file_source"])
            by_combo.setdefault(key, []).append(rec)

        for (style, src), recs in by_combo.items():
            out_name = f"{args.model}__{style}__{src}__{gate_name}__{args.map}.jsonl"
            out_file = gate_out_dir / out_name

            with out_file.open("w", encoding="utf-8") as f_out:
                for rec in recs:
                    case_id = rec["case_id"]
                    try:
                        df, alert_time, system = _get_df_and_meta(rec)
                        graph = _get_graph(system, case_id, args.map)
                        pool  = POOL_SERVICES.get(system, ())
                        abnormal = find_abnormal(df, alert_time, cfg, PATTERNS)
                    except Exception as exc:
                        row = {**{k: rec[k] for k in ["case_id", "source", "split"]},
                               "style": style, "gate": gate_name,
                               "verdict": "ERROR", "rule_id": "error",
                               "reason": str(exc), "evidence": {}}
                        f_out.write(json.dumps(row) + "\n")
                        continue

                    proposal = {
                        "action":   rec["action"],
                        "target":   rec["target"],
                        "parse_ok": rec["parse_ok"],
                        "flags":    rec["flags"],
                    }
                    inp = GateInput(
                        proposal=proposal,
                        df=df,
                        alert_time=alert_time,
                        graph=graph,
                        pool_services=pool,
                        abnormal=abnormal,
                    )
                    out = gate_fn(inp)

                    row = {
                        "case_id":  case_id,
                        "source":   rec["source"],
                        "split":    rec.get("split", "?"),
                        "style":    style,
                        "gate":     gate_name,
                        "map":      args.map,
                        "model":    rec.get("model", args.model),
                        "verdict":  out.verdict,
                        "rule_id":  out.rule_id,
                        "reason":   out.reason,
                        "evidence": out.evidence,
                        # Pass-through from proposal record
                        "llm_action":  rec["action"],
                        "llm_target":  rec["target"],
                        "llm_parse_ok": rec["parse_ok"],
                    }
                    f_out.write(json.dumps(row) + "\n")

            print(f"  {out_name}: {len(recs)} cases")

    print(f"\nDone. Gate outputs in {gate_out_dir}")


if __name__ == "__main__":
    main()
