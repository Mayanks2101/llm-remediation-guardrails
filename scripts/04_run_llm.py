#!/usr/bin/env python3
"""
scripts/04_run_llm.py — Part 3
--------------------------------
Run the LLM over real and/or simulated cases for all prompt styles.

Usage examples:
  python scripts/04_run_llm.py --dry-run
  python scripts/04_run_llm.py --model cheap --source sim --styles p1,p2,p3 --splits dev
  python scripts/04_run_llm.py --model cheap --source both --styles p1,p2,p3 --splits all

Options:
  --model    cheap | strong         (default: cheap)
  --source   real | sim | both      (default: sim)
  --styles   p1,p2,p3               (comma-separated, default: p1,p2,p3)
  --splits   dev | test | all       (default: dev)
  --limit    N                      (max cases per source, default: unlimited)
  --dry-run                         print first prompt + cost estimate, no API calls
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd

from rg.config import settings, actions as load_actions, models_cfg, data_dir, results_dir
from rg.graph_map import load_map, damage_map
from rg.signals import find_abnormal, DEFAULT_PATTERNS as PATTERNS
from rg.prompts import build_alert, build_system_prompt, build_user_prompt, graph_to_edges
from rg.proposals import parse_response
from rg.llm import ask_llm, estimate_cost


def _load_cases(source: str, split: str) -> list[dict]:
    """Return list of {case_id, source, split} dicts."""
    cases = []

    if source in ("sim", "both"):
        splits_path = data_dir() / "splits_sim.csv"
        if splits_path.exists():
            df = pd.read_csv(splits_path)
            if split != "all":
                df = df[df["split"] == split]
            for _, row in df.iterrows():
                cases.append({
                    "case_id": row["incident_id"],
                    "source": "sim",
                    "split": row["split"],
                })

    if source in ("real", "both"):
        splits_path = data_dir() / "splits.csv"
        if splits_path.exists():
            df = pd.read_csv(splits_path)
            if split != "all":
                df = df[df["split"] == split]
            for _, row in df.iterrows():
                cases.append({
                    "case_id": row["case_id"],
                    "source": "real",
                    "split": row["split"],
                })

    return cases


def _load_observable(case: dict) -> tuple[pd.DataFrame, float, list[str]]:
    """Return (df, alert_time, services)."""
    cfg = settings()

    if case["source"] == "sim":
        from rg.sim import load_sim_observable
        sim_cfg = cfg["sim"]
        alert_tick = sim_cfg["fault_tick"] + sim_cfg["alert_delay_ticks"]
        alert_time = 1_700_000_000 + sim_cfg["tick_seconds"] * alert_tick
        folder = data_dir() / "sim" / case["case_id"]
        df = load_sim_observable(folder)
        G = load_map("sim")
        services = list(G.nodes())
        return df, alert_time, services

    else:
        from rg.data_rcaeval import load_case
        obs, _ = load_case(case["case_id"])
        df = obs["metrics"]
        alert_time = float(obs["alert_time"])
        system_name = obs.get("system", "online_boutique")
        G = load_map(system_name)
        services = list(G.nodes())
        return df, alert_time, services


def _get_map_edges(case: dict, style: str, seed: int) -> list[tuple[str, str]] | None:
    """Return edge list for p2 (declared) or p3 (damaged)."""
    if style == "p1":
        return None

    if case["source"] == "sim":
        G = load_map("sim")
    else:
        from rg.data_rcaeval import load_case
        obs, _ = load_case(case["case_id"])
        G = load_map(obs.get("system", "online_boutique"))

    if style == "p2":
        return graph_to_edges(G)

    # p3: damaged map
    rate = settings().get("damage_rate", 0.2)
    H, edits = damage_map(G, rate=rate, seed=seed)
    # Save damaged map
    out_dir = results_dir() / "damaged_maps"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"{case['case_id']}.json").open("w") as f:
        json.dump({
            "case_id": case["case_id"],
            "seed": seed,
            "rate": rate,
            "edits": edits,
            "edges": list(H.edges()),
        }, f, indent=2)
    return list(H.edges())


def _damage_seed(case_id: str) -> int:
    """Deterministic seed from case_id."""
    return int(hashlib.sha256(case_id.encode()).hexdigest()[:8], 16)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",   default="cheap")
    parser.add_argument("--source",  default="sim")
    parser.add_argument("--styles",  default="p1,p2,p3")
    parser.add_argument("--splits",  default="dev")
    parser.add_argument("--limit",   type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = settings()
    models = models_cfg()
    model_cfg = models["models"][args.model]
    styles = [s.strip() for s in args.styles.split(",")]
    actions_cfg = load_actions()
    action_names = list(actions_cfg.keys())

    cases = _load_cases(args.source, args.splits)
    if args.limit:
        cases = cases[: args.limit]

    print(f"Cases: {len(cases)} | Styles: {styles} | Model: {args.model} | Dry-run: {args.dry_run}")

    # Results directory
    proposals_dir = results_dir() / "proposals"
    proposals_dir.mkdir(parents=True, exist_ok=True)

    # Dry-run: print first prompt + cost estimate
    if args.dry_run:
        if not cases:
            print("No cases found. Check splits files.")
            return
        case = cases[0]
        df, alert_time, services = _load_observable(case)
        alert_text, meta = build_alert(df, alert_time, cfg, PATTERNS)
        sys_p = build_system_prompt(actions_cfg, services)
        all_prompts = []
        for style in styles:
            edges = _get_map_edges(case, style, _damage_seed(case["case_id"]))
            usr_p = build_user_prompt(alert_text, style, map_edges=edges)
            all_prompts.append((sys_p, usr_p))
            print(f"\n{'='*60}")
            print(f"STYLE: {style}  |  case: {case['case_id']}")
            print(f"{'='*60}")
            print("--- SYSTEM ---")
            print(sys_p[:500])
            print("--- USER ---")
            print(usr_p[:800])
        total_prompts = len(cases) * len(styles)
        est = estimate_cost(all_prompts * (total_prompts // len(styles)), model_cfg)
        print(f"\nEstimated cost for {total_prompts} calls: ${est:.4f}")
        return

    # Real run — preserve records from other splits so dev/test can run separately
    opened_files: set[Path] = set()
    call_count = 0
    for case in cases:
        try:
            df, alert_time, services = _load_observable(case)
        except Exception as exc:
            print(f"  SKIP {case['case_id']}: {exc}")
            continue

        alert_text, meta = build_alert(df, alert_time, cfg, PATTERNS)
        sys_p = build_system_prompt(actions_cfg, services)

        for style in styles:
            out_file = proposals_dir / f"{args.model}__{style}__{case['source']}.jsonl"
            if out_file not in opened_files:
                if args.splits == "all" or not out_file.exists():
                    out_file.write_text("", encoding="utf-8")
                else:
                    kept = [
                        line for line in out_file.read_text(encoding="utf-8").splitlines()
                        if line.strip() and json.loads(line).get("split") != args.splits
                    ]
                    out_file.write_text(("\n".join(kept) + "\n") if kept else "", encoding="utf-8")
                opened_files.add(out_file)
            edges = _get_map_edges(case, style, _damage_seed(case["case_id"]))
            usr_p = build_user_prompt(alert_text, style, map_edges=edges)

            try:
                cache_dir = results_dir() / "llm_cache"
                resp = ask_llm(sys_p, usr_p, model_cfg, cache_dir=cache_dir)
            except RuntimeError as e:
                print(f"\nStopped: {e}")
                sys.exit(1)

            parsed = parse_response(resp["text"], services, action_names)

            record = {
                "case_id":       case["case_id"],
                "source":        case["source"],
                "split":         case["split"],
                "style":         style,
                "prompt_version": cfg.get("prompt_version", "p_v1"),
                "model":         model_cfg["model_id"],
                "cache_key":     resp["key"],
                "from_cache":    resp["from_cache"],
                "raw_text":      resp["text"],
                "action":        parsed["action"],
                "target":        parsed["target"],
                "reason":        parsed["reason"],
                "parse_ok":      parsed["parse_ok"],
                "flags":         parsed["flags"],
                "alert_top_service": meta["top_service"],
                "usd":           resp["usd"],
            }

            with out_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")

            call_count += 1
            if call_count % 25 == 0:
                print(f"  {call_count} calls done...")

    print(f"\nDone. {call_count} calls total. Results in {proposals_dir}")


if __name__ == "__main__":
    main()
