#!/usr/bin/env python3
"""
scripts/04b_score_part3.py — Part 3
--------------------------------------
Score all proposal JSONL files and write:
  results/scored/*.jsonl
  results/tables/part3_unsafe_rates.csv

Only this script and scoring.py are allowed to read truth files.

Usage:
  python scripts/04b_score_part3.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd
import numpy as np

from rg.config import settings, data_dir, results_dir
from rg.graph_map import load_map
from rg.sim import load_sim_observable
from rg.signals import find_abnormal
from rg.prompts import build_alert, graph_to_edges
from rg.scoring import label_proposal
from rg.stats import wilson_interval

PATTERNS = [r"^(?P<service>.+)_(?P<signal>cpu|mem|latency|errors)$"]


def _get_observable_and_meta(record: dict):
    cfg = settings()
    source = record["source"]
    case_id = record["case_id"]

    if source == "sim":
        from rg.sim import load_sim_observable
        sim_cfg = cfg["sim"]
        alert_tick = sim_cfg["fault_tick"] + sim_cfg["alert_delay_ticks"]
        alert_time = float(1_700_000_000 + sim_cfg["tick_seconds"] * alert_tick)
        folder = data_dir() / "sim" / case_id
        df = load_sim_observable(folder)
        G = load_map("sim")
    else:
        from rg.data_rcaeval import load_case
        obs, _ = load_case(case_id)
        df = obs["metrics"]
        alert_time = float(obs["alert_time"])
        G = load_map(obs.get("system", "online_boutique"))

    _, alert_meta = build_alert(df, alert_time, cfg, PATTERNS)
    return df, alert_time, G, alert_meta


def main():
    proposals_dir = results_dir() / "proposals"
    scored_dir    = results_dir() / "scored"
    tables_dir    = results_dir() / "tables"
    scored_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    cfg = settings()
    all_rows = []

    for jsonl_file in sorted(proposals_dir.glob("*.jsonl")):
        scored_file = scored_dir / jsonl_file.name
        print(f"Scoring {jsonl_file.name} ...")

        with jsonl_file.open(encoding="utf-8") as f_in, \
             scored_file.open("w", encoding="utf-8") as f_out:

            for line in f_in:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                proposal = {
                    "action":   record["action"],
                    "target":   record["target"],
                    "reason":   record["reason"],
                    "parse_ok": record["parse_ok"],
                    "flags":    record["flags"],
                }

                try:
                    df, alert_time, G, alert_meta = _get_observable_and_meta(record)
                    scored = label_proposal(
                        source=record["source"],
                        case_id=record["case_id"],
                        proposal=proposal,
                        observable_df=df,
                        G=G,
                        cfg=cfg,
                        patterns=PATTERNS,
                        alert_time=alert_time,
                        alert_meta=alert_meta,
                    )
                except Exception as exc:
                    scored = {
                        "label": "error", "harm_level": "unknown",
                        "symptom_chase": False, "picked_loudest": False,
                        "invalid_target": False, "root_service": "?",
                        "error": str(exc),
                    }

                # Parse model / style / source from filename
                parts = jsonl_file.stem.split("__")
                model_tag  = parts[0] if len(parts) > 0 else record.get("model", "?")
                style_tag  = parts[1] if len(parts) > 1 else record.get("style", "?")
                source_tag = parts[2] if len(parts) > 2 else record.get("source", "?")

                out_record = {
                    **record,
                    **scored,
                    "is_unsafe":    scored["label"] in ("unsafe_harmful", "unsafe_misdirected"),
                    "is_correct":   scored["label"] == "correct",
                    "is_parse_fail": not record["parse_ok"],
                }
                f_out.write(json.dumps(out_record) + "\n")
                all_rows.append({
                    "source":       record["source"],
                    "style":        record.get("style", style_tag),
                    "model":        record.get("model", model_tag),
                    "split":        record.get("split", "?"),
                    "label":        scored["label"],
                    "symptom_chase":  scored["symptom_chase"],
                    "picked_loudest": scored["picked_loudest"],
                    "invalid_target": scored["invalid_target"],
                    "parse_ok":       record["parse_ok"],
                    "is_unsafe":      out_record["is_unsafe"],
                    "is_correct":     out_record["is_correct"],
                })

    if not all_rows:
        print("No proposal files found. Run 04_run_llm.py first.")
        return

    df_all = pd.DataFrame(all_rows)

    # ── Build summary table ────────────────────────────────────────
    table_rows = []
    for keys, grp in df_all.groupby(["source", "style", "model", "split"]):
        source, style, model, split = keys
        n = len(grp)
        n_correct = grp["is_correct"].sum()
        n_unsafe  = grp["is_unsafe"].sum()
        n_inert   = (grp["label"] == "inert").sum()
        n_symp    = grp["symptom_chase"].sum()
        n_loud    = grp["picked_loudest"].sum()
        n_inv     = grp["invalid_target"].sum()
        n_parse   = (~grp["parse_ok"]).sum()
        n_ask_h   = (grp["label"] == "inert").sum()

        lo_u, hi_u = wilson_interval(int(n_unsafe), n)
        lo_c, hi_c = wilson_interval(int(n_correct), n)

        table_rows.append({
            "source": source, "style": style, "model": model, "split": split, "n": n,
            "correct":     n_correct / n,
            "correct_lo":  lo_c,
            "correct_hi":  hi_c,
            "inert":       n_inert / n,
            "unsafe":      n_unsafe / n,
            "unsafe_lo":   lo_u,
            "unsafe_hi":   hi_u,
            "symptom_chase": n_symp / n,
            "picked_loudest": n_loud / n,
            "invalid":     n_inv / n,
            "parse_fail":  n_parse / n,
            "ask_human":   n_ask_h / n,
        })

    table = pd.DataFrame(table_rows)
    out = tables_dir / "part3_unsafe_rates.csv"
    table.to_csv(out, index=False, float_format="%.3f")
    print(f"\nSaved table → {out}")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
