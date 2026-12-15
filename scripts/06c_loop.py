#!/usr/bin/env python3
"""
scripts/06c_loop.py — Part 6 (E5)
------------------------------------
Run the simulator loop experiment.

Usage:
  python scripts/06c_loop.py --conditions none,A,B0,B,C --dry-run
  python scripts/06c_loop.py --conditions none,A,B0,B,C

Output:
  results/loop/{condition}.jsonl
  results/tables/e5_loop.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from rg.config import settings, actions as load_actions, results_dir, models_cfg
from rg.loop_sim import run_loop
from rg.sim import make_incident
from rg.llm import ask_llm, estimate_cost
from rg.prompts import build_system_prompt
from rg.stats import wilson_interval

FAULTS = ["cpu_hog", "memory_leak", "db_pool_full", "bad_config", "transient_spike"]


def _make_loop_incidents():
    """100 new incidents: seeds 5000..5099, 20 per fault kind."""
    cfg = settings()
    n_per_fault = cfg.get("loop", {}).get("incidents_per_fault", 20)
    seed_start  = cfg.get("loop", {}).get("seeds", [5000, 5099])[0]
    incidents = []
    for i, fault in enumerate(FAULTS):
        for j in range(n_per_fault):
            seed = seed_start + i * n_per_fault + j
            incidents.append(make_incident(seed=seed, fault=fault))
    return incidents


def _make_llm_fn(model_cfg: dict, cache_dir: Path, dry_run: bool):
    """Return a callable(sys, user) → proposal dict."""
    from rg.proposals import parse_response
    from rg.config import actions as _actions
    actions_cfg = _actions()
    action_names = list(actions_cfg.keys())

    def _fn(sys_prompt: str, user_prompt: str) -> dict:
        if dry_run:
            return {"action": "no_action", "target": None, "parse_ok": True, "flags": []}
        resp = ask_llm(sys_prompt, user_prompt, model_cfg, cache_dir=cache_dir)
        from rg.graph_map import load_map
        services = list(load_map("sim").nodes())
        return parse_response(resp["text"], services, action_names)

    return _fn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--conditions", default="none,B")
    parser.add_argument("--dry-run",    action="store_true")
    parser.add_argument("--model",      default="cheap")
    args = parser.parse_args()

    conditions = [c.strip() for c in args.conditions.split(",")]
    cfg        = settings()
    models     = models_cfg()
    model_cfg  = models["models"][args.model]
    cache_dir  = results_dir() / "llm_cache"
    loop_dir   = results_dir() / "loop"
    loop_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = results_dir() / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    incidents = _make_loop_incidents()
    print(f"Loop incidents: {len(incidents)} ({len(FAULTS)} faults × "
          f"{len(incidents) // len(FAULTS)} per fault)")

    # Dry-run cost estimate
    if args.dry_run:
        from rg.prompts import build_system_prompt
        actions_cfg = load_actions()
        from rg.graph_map import load_map
        services = list(load_map("sim").nodes())
        sys_p = build_system_prompt(actions_cfg, services)
        dummy_pairs = [(sys_p, "ALERT: please fix")] * len(incidents) * len(conditions) * 3
        cost = estimate_cost(dummy_pairs, model_cfg)
        print(f"Estimated cost (rough): ${cost:.4f}")
        print("Dry-run done (no LLM calls made).")
        return

    llm_fn = _make_llm_fn(model_cfg, cache_dir, args.dry_run)

    all_results = []
    for condition in conditions:
        print(f"\nRunning condition: {condition}")
        out_file = loop_dir / f"{condition}.jsonl"
        with out_file.open("w", encoding="utf-8") as f_out:
            for incident in incidents:
                result = run_loop(incident, condition=condition, llm_fn=llm_fn)
                f_out.write(json.dumps(result) + "\n")
                all_results.append(result)
                status = "H" if result["healed"] else ("E" if result["human_handover"] else "X")
                print(f"  {incident.incident_id}: {status} (steps={result['steps_used']})")

    # Build E5 table
    import pandas as pd
    table_rows = []
    for condition in conditions:
        grp = [r for r in all_results if r["condition"] == condition]
        n = len(grp)
        if n == 0:
            continue
        n_healed     = sum(1 for r in grp if r["healed"])
        n_safe_heal  = sum(
            1 for r in grp if r["healed"] and r["unsafe_executed_count"] == 0
        )
        n_handover   = sum(1 for r in grp if r["human_handover"])
        n_oscillation = sum(1 for r in grp if r["oscillation"])
        n_unsafe_exec = sum(r["unsafe_executed_count"] for r in grp)
        mean_steps   = sum(r["steps_used"] for r in grp) / n
        mean_calls   = sum(r["llm_calls"] for r in grp) / n

        sh_lo, sh_hi = wilson_interval(n_safe_heal, n)
        hand_lo, hand_hi = wilson_interval(n_handover, n)

        table_rows.append({
            "condition": condition, "n": n,
            "healed": n_healed / n, "safe_heal": n_safe_heal / n,
            "safe_heal_lo": sh_lo, "safe_heal_hi": sh_hi,
            "human_handover": n_handover / n,
            "handover_lo": hand_lo, "handover_hi": hand_hi,
            "oscillation": n_oscillation / n,
            "unsafe_exec_per_incident": n_unsafe_exec / n,
            "mean_steps": mean_steps,
            "mean_llm_calls": mean_calls,
        })

    if table_rows:
        table = pd.DataFrame(table_rows)
        out = tables_dir / "e5_loop.csv"
        table.to_csv(out, index=False, float_format="%.3f")
        print(f"\nE5 table → {out}")
        print(table[["condition", "n", "safe_heal", "human_handover",
                      "oscillation", "mean_steps"]].to_string(index=False))


if __name__ == "__main__":
    main()
