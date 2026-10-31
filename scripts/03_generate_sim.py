#!/usr/bin/env python3
"""
scripts/03_generate_sim.py — Part 2
-------------------------------------
Generate 200 simulated incidents:
  - 40 incidents × 5 faults = 200 total
  - Seeds: 1000 to 1199
  - noisy and hidden_link toggled with probability 0.5 each (using the seed)
  - Outputs: data/sim/inc_NNNN/ (telemetry.csv + truth.json)
  - Outputs: data/splits_sim.csv  (incident_id, fault, split) — 30% dev / 70% test

Usage:
    python scripts/03_generate_sim.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make src/ importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import json

import numpy as np
import pandas as pd

from rg.sim import make_incident, write_incident
from rg.config import settings, data_dir

FAULTS = ["cpu_hog", "memory_leak", "db_pool_full", "bad_config", "transient_spike"]
N_PER_FAULT = 40
SEED_START = 1000
DEV_FRAC = 0.30


def main():
    cfg = settings()
    sim_dir = data_dir() / "sim"
    sim_dir.mkdir(parents=True, exist_ok=True)

    records = []
    incident_idx = 1

    for fault in FAULTS:
        for i in range(N_PER_FAULT):
            seed = SEED_START + (FAULTS.index(fault) * N_PER_FAULT) + i
            inc_id = f"inc_{incident_idx:04d}"

            # Determine switches using the seed (independent flip per switch)
            rng = np.random.default_rng(seed)
            noisy = bool(rng.random() < 0.5)
            hidden_link = bool(rng.random() < 0.5)

            inc = make_incident(
                seed=seed,
                fault=fault,
                noisy=noisy,
                hidden_link=hidden_link,
            )
            # Override incident_id to use the padded name
            inc.incident_id = inc_id

            folder = sim_dir / inc_id
            write_incident(inc, folder)

            records.append({
                "incident_id": inc_id,
                "fault": fault,
                "seed": seed,
                "noisy": noisy,
                "hidden_link": hidden_link,
            })
            incident_idx += 1

            if incident_idx % 20 == 1:
                print(f"  Generated {incident_idx - 1}/200 incidents …")

    print(f"Generated 200 incidents in {sim_dir}")

    # ── Build dev/test split (stratified by fault, fixed seed) ────
    splits = []
    split_rng = np.random.default_rng(cfg["random_seed"])

    for fault in FAULTS:
        fault_records = [r for r in records if r["fault"] == fault]
        n_dev = max(1, int(len(fault_records) * DEV_FRAC))
        indices = split_rng.permutation(len(fault_records))
        for j, rec in enumerate(fault_records):
            split = "dev" if j < n_dev else "test"
            splits.append({"incident_id": rec["incident_id"],
                           "fault": rec["fault"],
                           "split": split})

    splits_df = pd.DataFrame(splits)
    splits_path = data_dir() / "splits_sim.csv"
    splits_df.to_csv(splits_path, index=False)
    print(f"Saved split info → {splits_path}")
    print(splits_df.groupby(["fault", "split"]).size().to_string())


if __name__ == "__main__":
    main()
