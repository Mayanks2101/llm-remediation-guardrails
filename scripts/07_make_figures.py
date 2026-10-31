#!/usr/bin/env python3
"""
scripts/07_make_figures.py — Part 2 (S9)
-----------------------------------------
For each of the 5 faults, simulate one incident with switches off.
Root = db for db_pool_full, checkout for everything else.
Plot the 6 services' latency lines with vertical markers at tick 30
(fault start) and tick 42 (alert). Save to notes/figs/{fault}.png.

Usage:
    python scripts/07_make_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rg.sim import make_incident, simulate
from rg.config import settings

FAULTS = ["cpu_hog", "memory_leak", "db_pool_full", "bad_config", "transient_spike"]
SERVICES = ["frontend", "catalog", "checkout", "cart", "payment", "db"]
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2", "#937860"]


def main():
    cfg = settings()["sim"]
    figs_dir = Path(__file__).resolve().parent.parent / "notes" / "figs"
    figs_dir.mkdir(parents=True, exist_ok=True)

    fault_tick  = cfg["fault_tick"]       # 30
    alert_tick  = cfg["fault_tick"] + cfg["alert_delay_ticks"]  # 42
    n_ticks     = cfg["n_ticks"]          # 60
    ticks       = list(range(n_ticks))

    for fault in FAULTS:
        root = "db" if fault == "db_pool_full" else "checkout"
        inc = make_incident(seed=9999, fault=fault, root=root,
                            noisy=False, hidden_link=False)
        df = simulate(inc)

        fig, ax = plt.subplots(figsize=(10, 5))
        for svc, color in zip(SERVICES, COLORS):
            ax.plot(ticks, df[f"{svc}_latency"], label=svc, color=color, linewidth=1.8)

        ax.axvline(fault_tick,  color="red",    linestyle="--", linewidth=1.5, label="fault (tick 30)")
        ax.axvline(alert_tick,  color="orange",  linestyle="--", linewidth=1.5, label="alert (tick 42)")
        ax.set_xlabel("Tick (10 s each)")
        ax.set_ylabel("Latency (ms)")
        ax.set_title(f"Part 2 — fault: {fault}  |  root: {root}")
        ax.legend(fontsize=8, ncol=2)
        ax.grid(alpha=0.3)

        out = figs_dir / f"{fault}.png"
        fig.savefig(out, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out}")

    print("All 5 plots saved to notes/figs/")


if __name__ == "__main__":
    main()
